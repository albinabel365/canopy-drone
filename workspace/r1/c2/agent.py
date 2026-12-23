"""Round1/c2 agent: action-centric weight-shared n-step double DQN with learned self-supervised features
and learned-odometry count memory. Variants: 'main', 'A' (unshared heads on raw obs), 'B' (no memory)."""
import json, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

HERE = os.path.dirname(os.path.abspath(__file__))
NA = 6
NSTEP, GAMMA = 10, 0.98
CAP = 100_000
BATCH, TAU, LR = 512, 0.005, 5e-4
BETA = 0.05
S1_CAP, S1_BATCH, S1_LR, S1_L1 = 60_000, 1024, 3e-3, 1e-4
S1_K = int(os.environ.get("C2_S1K", "1"))           # stage-1 grad steps per batched step before snapshot
KAPPAS = (20.0, 6.0, 2.0)
CHECK_EVERY, CHECK_FROM, SNAP_CAP = 2000, 8000, 40_000


class Stage1:
    def __init__(self, seed):
        self.w1 = torch.zeros(NA, 150, requires_grad=True)
        self.w2 = torch.zeros(NA, 150, requires_grad=True)
        self.b = torch.zeros(NA, requires_grad=True)
        self.opt = torch.optim.Adam([self.w1, self.w2, self.b], lr=S1_LR)
        self.Z = np.zeros((S1_CAP, 150), np.float16)
        self.A = np.zeros(S1_CAP, np.int64)
        self.Y = np.zeros(S1_CAP, np.float32)
        self.ptr = 0
        self.size = 0
        self.n = np.zeros(NA)
        self.s = np.zeros((NA, 3))
        self.ss = np.zeros((NA, 3))
        self.rng = np.random.default_rng(seed + 7)

    def add(self, z, a, y):
        k = len(z)
        if k == 0:
            return
        idx = (self.ptr + np.arange(k)) % S1_CAP
        self.Z[idx] = z
        self.A[idx] = a
        self.Y[idx] = y
        self.ptr = (self.ptr + k) % S1_CAP
        self.size = min(S1_CAP, self.size + k)

    def add_delta(self, a, dc):
        np.add.at(self.n, a, 1.0)
        np.add.at(self.s, a, dc)
        np.add.at(self.ss, a, dc.astype(np.float64) ** 2)

    def delta(self):
        n = np.maximum(self.n, 1)
        mean = self.s / n[:, None]
        var = np.maximum(self.ss / n[:, None] - mean ** 2, 0).sum(1)
        return mean, np.sqrt(var)

    def _logits(self, z):
        return z @ self.w1.T + (z ** 8) @ self.w2.T + self.b

    def _held(self):
        return min(5000, max(200, self.size // 10))

    def step(self):
        m = self._held()
        if self.size < m + 500:
            return
        u = self.rng.integers(0, self.size - m, S1_BATCH)
        idx = (self.ptr - self.size + u) % S1_CAP
        z = torch.from_numpy(self.Z[idx].astype(np.float32))
        lg = self._logits(z).gather(1, torch.from_numpy(self.A[idx])[:, None])[:, 0]
        loss = Fn.binary_cross_entropy_with_logits(lg, torch.from_numpy(self.Y[idx])) + \
            S1_L1 * (self.w1.abs().sum() + self.w2.abs().sum())
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

    def brier_skill(self):
        m = self._held()
        if self.size < m + 500:
            return -9.0
        idx = (self.ptr - m + np.arange(m)) % S1_CAP
        z = torch.from_numpy(self.Z[idx].astype(np.float32))
        with torch.no_grad():
            p = torch.sigmoid(self._logits(z).gather(1, torch.from_numpy(self.A[idx])[:, None])[:, 0]).numpy()
        y = self.Y[idx]
        base = y.mean()
        if base <= 1e-6 or base >= 1 - 1e-6:
            return -9.0
        return float(1 - np.mean((p - y) ** 2) / (base * (1 - base)))

    def relevance(self):
        w2 = self.w2.detach().numpy().copy()
        s = np.maximum(w2, 0)
        return s / (s.max(1, keepdims=True) + 1e-6)


def build_attention(rel):
    A = np.zeros((300, 36), np.float32)
    for a in range(NA):
        for k, kap in enumerate(KAPPAS):
            x = kap * rel[a]
            e = np.exp(x - x.max())
            e /= e.sum()
            A[:150, a * 6 + k * 2] = e
            A[150:, a * 6 + k * 2 + 1] = e
    return A


class QNet(nn.Module):
    def __init__(self, fin, fout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(fin, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, fout))

    def forward(self, x):          # x (B,K,F) -> (B,6)
        B, K, F = x.shape
        return self.net(x.reshape(B * K, F)).reshape(B, NA)


class Agent:
    def __init__(self, obs_dim, n_actions, seed, variant="main"):
        torch.manual_seed(seed)
        self.seed, self.variant = seed, variant
        self.rng = np.random.default_rng(seed)
        self.use_mem = variant != "B"
        self.beta = BETA if self.use_mem else 0.0
        self.shared = variant != "A"
        self.K = NA if self.shared else 1
        self.F = (41 if self.use_mem else 31) if self.shared else 179
        self.q = QNet(self.F, 1 if self.shared else NA)
        self.qt = QNet(self.F, 1 if self.shared else NA)
        self.qt.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=LR)
        self.s1 = Stage1(seed)
        self.phase = "train"
        self.steps = 0
        self.next_check = CHECK_FROM
        self.snap = None
        self.snap_step = None
        self.snap_info = None
        self.prev_rel = None
        self.log = []
        self.cap_hit = False
        self.Fs = np.zeros((CAP, self.K, self.F), np.float16)
        self.Fn = np.zeros((CAP, self.K, self.F), np.float16)
        self.Ra = np.zeros(CAP, np.int64)
        self.Rr = np.zeros(CAP, np.float32)
        self.Rg = np.zeros(CAP, np.float32)
        self.Rt = np.zeros(CAP, np.float32)
        self.rp = 0
        self.rn = 0
        self.N = None
        self.pending = None
        self.gam = GAMMA ** np.arange(NSTEP + 1)
        self.tm = dict(act=0.0, obs=0.0, upd=0.0, s1=0.0)
        self.ngrad = 0
        self.revisit = [0, 0]
        self.eval_calls = 0
        self.acts_snap = False

    # ---------------------------------------------------------------- per-slot state
    def _init_slots(self, N):
        if self.pending is not None and len(self.pending[0]):
            self.Rt[self.pending[0]] = 1.0       # drop bootstrap of orphaned pending transitions
        self.N = N
        self.P = np.zeros((N, 3))
        self.att = np.zeros(N, np.int64)
        self.tin = np.zeros(N)
        self.Nf = [dict() for _ in range(N)]
        self.Natt = [dict() for _ in range(N)]
        self.TB = [dict() for _ in range(N)]
        self.Fh = np.zeros((NSTEP, N, self.K, self.F), np.float16)
        self.ah = np.zeros((NSTEP, N), np.int64)
        self.rh = np.zeros((NSTEP, N), np.float32)
        self.seg = np.zeros(N, np.int64)
        self.novel = np.zeros(N, bool)
        self.pending = (np.zeros(0, np.int64), np.zeros(0, np.int64))
        self.t = 0
        self.need_reset = np.ones(N, bool)

    def _reset_rows(self, new_flight, new_attempt):
        for i in np.nonzero(new_flight | new_attempt)[0]:
            self.P[i] = 0
            self.tin[i] = 0
            if new_flight[i]:
                self.att[i] = 0
                self.Nf[i] = {}
                self.TB[i] = {}
            else:
                self.att[i] = min(self.att[i] + 1, 2)
            self.Natt[i] = {}
            k = (0, 0, 0)
            self.Nf[i][k] = self.Nf[i].get(k, 0) + 1
            self.Natt[i][k] = 1

    # ---------------------------------------------------------------- features
    def _mem(self, N):
        D = self.snap["Delta"]
        K0 = np.rint(self.P).astype(np.int64).tolist()
        KN = np.rint(self.P[:, None, :] + D[None]).astype(np.int64).tolist()
        lnf = np.zeros((N, NA), np.float32)
        lna = np.zeros((N, NA), np.float32)
        tr = np.zeros((N, NA), np.float32)
        bm = np.zeros((N, NA), np.float32)
        f0 = np.zeros(N, np.float32)
        fb = np.zeros(N, np.float32)
        for i in range(N):
            nf, na = self.Nf[i], self.Natt[i]
            for a in range(NA):
                k = tuple(KN[i][a])
                c = nf.get(k, 0)
                lnf[i, a] = c
                lna[i, a] = na.get(k, 0)
                if c == 0:
                    f0[i] += 1
            tb = self.TB[i].get(tuple(K0[i]))
            if tb is not None:
                tr[i] = tb[:NA]
                bm[i] = tb[NA:]
                fb[i] = (bm[i] > 0).sum()
        return np.log1p(lnf), np.log1p(lna), np.log1p(tr), np.log1p(bm), f0 / NA, fb / NA

    def _features(self, obs):
        N = len(obs)
        S = self.snap
        z = 1.0 - obs[:, :150]
        if self.use_mem:
            lnf, lna, ltr, lbm, f0, fb = self._mem(N)
        att1 = np.eye(3, dtype=np.float32)[np.minimum(self.att, 2)]
        tin = (self.tin / 600.0).astype(np.float32)[:, None]
        if not self.shared:
            return np.concatenate([obs, att1, tin, lnf, lna, lbm, f0[:, None], fb[:, None]], 1)[:, None, :].astype(np.float32)
        opp, lat = S["opp"], S["lat"]
        C = (np.concatenate([z, z ** 8], 1) @ S["A"]).reshape(N, NA, 6)
        Cl = C[:, lat]                                         # (N,6,4,6)
        logit = z @ S["W1"].T + (z ** 8) @ S["W2"].T + S["b"]
        P = 1.0 / (1.0 + np.exp(-logit))
        prog = -(obs[:, 150:153] @ S["Delta"].T)               # (N,6)
        pl = prog[:, lat]
        cd = np.broadcast_to(obs[:, 153:154], (N, NA))
        parts = [C, C[:, opp], Cl.mean(2), Cl.max(2),
                 np.stack([P, P[:, opp], P[:, lat].max(2)], 2),
                 np.stack([prog, pl.max(2), pl.min(2), cd], 2)]
        if self.use_mem:
            parts += [np.stack([lnf, lna, ltr, lbm], 2).astype(np.float32),
                      np.stack([np.broadcast_to(f0[:, None], (N, NA)), np.broadcast_to(fb[:, None], (N, NA))], 2),
                      np.broadcast_to(np.concatenate([att1, tin], 1)[:, None, :], (N, NA, 4))]
        return np.concatenate(parts, 2).astype(np.float32)

    # ---------------------------------------------------------------- epsilon
    def _eps(self):
        if self.phase == "eval":
            return 0.02
        if self.snap is None:
            return 1.0
        s0, s = self.snap_step, self.steps
        if s <= s0:
            return 1.0
        if s <= 100_000:
            return 1.0 + (0.1 - 1.0) * (s - s0) / max(1, 100_000 - s0)
        if s <= 250_000:
            return 0.1 + (0.03 - 0.1) * (s - 100_000) / 150_000
        return 0.03

    # ---------------------------------------------------------------- act
    def act(self, obs, info):
        t0 = time.time()
        N = len(obs)
        if self.N != N:
            self._init_slots(N)
        nf = info["new_flight"].copy()
        na = info["new_attempt"].copy()
        if self.need_reset.any():
            nf |= self.need_reset
            self.need_reset[:] = False
        if self.snap is None:
            self.acts_snap = False
            self.tm["act"] += time.time() - t0
            return self.rng.integers(0, NA, N)
        self._reset_rows(nf, na & ~nf)
        F = self._features(obs)
        pos, rows = self.pending
        if len(pos):
            self.Fn[pos] = F[rows].astype(np.float16)
        self.pending = (np.zeros(0, np.int64), np.zeros(0, np.int64))
        tu = time.time()
        self._updates()
        self.tm["upd"] += time.time() - tu
        with torch.no_grad():
            q = self.q(torch.from_numpy(F)).numpy()
        a = q.argmax(1)
        rnd = self.rng.random(N) < self._eps()
        a = np.where(rnd, self.rng.integers(0, NA, N), a)
        self.Fh[self.t % NSTEP] = F.astype(np.float16)
        self.ah[self.t % NSTEP] = a
        self.acts_snap = True
        self.tin += 1
        self.tm["act"] += time.time() - t0
        return a

    # ---------------------------------------------------------------- learning
    def _updates(self):
        if self.rn < 5000:
            return
        if self.phase == "train":
            k = 2   # METHOD sec.7 fallback: halved from 4 (projected >13 min)
        else:
            self.eval_calls += 1
            k = 1 if self.eval_calls % 4 == 0 else 0
        for _ in range(k):
            idx = self.rng.integers(0, self.rn, BATCH)
            Fs = torch.from_numpy(self.Fs[idx].astype(np.float32))
            Fn_ = torch.from_numpy(self.Fn[idx].astype(np.float32))
            a = torch.from_numpy(self.Ra[idx])
            R = torch.from_numpy(self.Rr[idx])
            G = torch.from_numpy(self.Rg[idx])
            T = torch.from_numpy(self.Rt[idx])
            with torch.no_grad():
                astar = self.q(Fn_).argmax(1, keepdim=True)
                qn = self.qt(Fn_).gather(1, astar)[:, 0]
                y = R + G * (1 - T) * qn
            qs = self.q(Fs).gather(1, a[:, None])[:, 0]
            loss = Fn.smooth_l1_loss(qs, y)
            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
            self.opt.step()
            with torch.no_grad():
                torch._foreach_mul_(list(self.qt.parameters()), 1 - TAU)
                torch._foreach_add_(list(self.qt.parameters()), list(self.q.parameters()), alpha=TAU)
            self.ngrad += 1

    def _snapshot_check(self):
        mean, res = self.s1.delta()
        ready = (self.s1.n >= 30) & (res < 0.15)
        bs = self.s1.brier_skill()
        rel = self.s1.relevance()
        if self.prev_rel is None:
            cos = 0.0
        else:
            cs = (rel * self.prev_rel).sum(1) / (np.linalg.norm(rel, axis=1) * np.linalg.norm(self.prev_rel, axis=1) + 1e-9)
            cos = float(cs.mean())
        self.prev_rel = rel
        self.log.append(dict(step=int(self.steps), ready=ready.tolist(), n=self.s1.n.tolist(),
                             resid=[round(float(x), 4) for x in res], brier_skill=round(bs, 4), attn_cos=round(cos, 4)))
        ok = bool(ready.all() and bs >= 0.5 and cos >= 0.95)
        capped = self.steps >= SNAP_CAP
        if ok or capped:
            self._take_snapshot(mean, res, rel, capped and not ok)

    def _take_snapshot(self, mean, res, rel, capped):
        D = mean.copy()
        u = D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-9)
        cosm = u @ u.T
        opp = cosm.argmin(1)
        lat = np.array([[b for b in range(NA) if b != a and b != opp[a]] for a in range(NA)])
        A = build_attention(rel)
        self.snap = dict(A=A, W1=self.s1.w1.detach().numpy().copy(), W2=self.s1.w2.detach().numpy().copy(),
                         b=self.s1.b.detach().numpy().copy(), Delta=D, opp=opp, lat=lat)
        self.snap_step = int(self.steps)
        self.cap_hit = bool(capped)
        self.need_reset[:] = True
        self.seg[:] = 0
        W2 = self.snap["W2"]
        self.snap_info = dict(step=self.snap_step, capped=self.cap_hit, Delta=D.tolist(), resid=res.tolist(), opp=opp.tolist(),
                              top_face=(W2.argmax(1) // 25).tolist(), top_ray=W2.argmax(1).tolist(),
                              cos_delta_opp=[float(cosm[a, opp[a]]) for a in range(NA)],
                              opp_is_involution=bool(all(opp[opp[a]] == a for a in range(NA))))

    # ---------------------------------------------------------------- observe
    def observe(self, obs, actions, rewards, next_obs, info):
        t0 = time.time()
        act_b = info["active_before"]
        term = (info["flight_done"] | info["attempt_failed"]) & act_b
        valid = act_b & ~term
        self.steps += int(act_b.sum())
        was_snap = self.acts_snap and self.snap is not None
        ts = time.time()
        vi = np.nonzero(valid)[0]
        z = 1.0 - obs[vi, :150]
        self.s1.add(z.astype(np.float16), actions[vi], next_obs[vi, 154])
        c0 = obs[vi, 150:153] * obs[vi, 153:154] * 32
        c1 = next_obs[vi, 150:153] * next_obs[vi, 153:154] * 32
        m = (next_obs[vi, 154] == 0) & (obs[vi, 153] < 1) & (next_obs[vi, 153] < 1)
        self.s1.add_delta(actions[vi][m], (c1 - c0)[m])
        if self.snap is None:
            for _ in range(S1_K):
                self.s1.step()
            if self.steps >= self.next_check:
                self.next_check += CHECK_EVERY
                self._snapshot_check()
        elif self.t % 4 == 0:
            self.s1.step()
        self.tm["s1"] += time.time() - ts
        if not was_snap:
            self.tm["obs"] += time.time() - t0
            return
        # memory update
        self.novel[:] = False
        D = self.snap["Delta"]
        bump = next_obs[:, 154] > 0.5
        if self.use_mem:
            for i in vi:
                k = tuple(np.rint(self.P[i]).astype(np.int64).tolist())
                tb = self.TB[i].get(k)
                if tb is None:
                    tb = self.TB[i][k] = np.zeros(2 * NA)
                a = actions[i]
                tb[a] += 1
                if bump[i]:
                    tb[NA + a] += 1
                else:
                    self.P[i] += D[a]
                    k2 = tuple(np.rint(self.P[i]).astype(np.int64).tolist())
                    c = self.Nf[i].get(k2, 0)
                    self.revisit[0] += int(c > 0)
                    self.revisit[1] += 1
                    self.novel[i] = c == 0
                    self.Nf[i][k2] = c + 1
                    self.Natt[i][k2] = self.Natt[i].get(k2, 0) + 1
        else:
            for i in vi:
                if not bump[i]:
                    self.P[i] += D[actions[i]]
        # n-step windows
        rl = rewards + self.beta * self.novel
        self.rh[self.t % NSTEP] = rl
        self.seg = np.where(act_b, self.seg + 1, 0)
        n = NSTEP
        rows = np.nonzero(valid & (self.seg >= n))[0]
        if len(rows):
            order = [(self.t + 1 + k) % n for k in range(n)]
            Rr = (self.rh[order][:, rows] * self.gam[:n, None]).sum(0)
            s0 = (self.t + 1) % n
            pos = self._emit(self.Fh[s0][rows], self.ah[s0][rows], Rr, self.gam[n], 0.0)
            self.pending = (pos, rows)
        trows = np.nonzero(term & (self.seg >= 1))[0]
        for jn in range(1, n + 1):
            rr = trows[self.seg[trows] >= jn]
            if len(rr) == 0:
                continue
            st = [(self.t - jn + 1 + k) % n for k in range(jn)]
            Rr = (self.rh[st][:, rr] * self.gam[:jn, None]).sum(0)
            s0 = (self.t - jn + 1) % n
            self._emit(self.Fh[s0][rr], self.ah[s0][rr], Rr, self.gam[jn], 1.0)
        self.seg[term] = 0
        self.t += 1
        self.tm["obs"] += time.time() - t0

    def _emit(self, Fs, a, R, G, T):
        k = len(a)
        pos = (self.rp + np.arange(k)) % CAP
        self.Fs[pos] = Fs
        self.Ra[pos] = a
        self.Rr[pos] = R
        self.Rg[pos] = G
        self.Rt[pos] = T
        self.rp = (self.rp + k) % CAP
        self.rn = min(CAP, self.rn + k)
        return pos

    # ---------------------------------------------------------------- curriculum
    def curriculum(self, stats):
        if self.snap is None:
            return None
        w = np.zeros(10)
        for l in range(1, 11):
            n, s = stats[l]
            if l <= 3:
                gate = 1.0
            else:
                n0, s0 = stats[l - 1]
                gate = 1.0 if (s0 >= 0.3 and n0 >= 10) else 0.15
            w[l - 1] = gate * (0.3 + (1 - (s if n > 0 else 0.0)))
        return w.tolist()

    def end_training(self):
        d = dict(variant=self.variant, seed=self.seed, steps=int(self.steps), snapshot=self.snap_info,
                 checks=self.log, timings=self.tm, ngrad=self.ngrad,
                 revisit_rate=(self.revisit[0] / max(1, self.revisit[1])),
                 brier_final=self.s1.brier_skill(), replay=int(self.rn))
        with open(os.path.join(HERE, f"diag_{self.variant}_s{self.seed}.json"), "w") as f:
            json.dump(d, f)


def make_agent(obs_dim, n_actions, seed, variant="main"):
    return Agent(obs_dim, n_actions, seed, variant)

"""R1/C3 EGF: experience graph + frontier planning across attempts (see METHOD.md).
Modes via env: RESET_ON_ATTEMPT=1 (Run B), NO_PROGRESS=1 (Run C); AGENT_TAG names the log."""
import json
import math
import os
import numpy as np
import torch
import torch.nn as nn

BLOCKED = -1
TAU_B, BETA, LAM = 0.35, 1.0, 0.05
REPLAY = 120_000
UPD_EVERY, N_MB, MB = 16, 4, 2048
WARM_ROWSTEPS = 3000
HERE = os.path.dirname(os.path.abspath(__file__))


class Net(nn.Module):
    def __init__(self, d, na):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU())
        self.bump = nn.Linear(128, na)
        self.prog = nn.Linear(128, na)

    def forward(self, x):
        h = self.body(x)
        return self.bump(h), self.prog(h)


class Node:
    __slots__ = ("prog", "pb", "pp", "tried")

    def __init__(self, prog, pb, pp):
        self.prog, self.pb, self.pp = prog, pb, pp
        self.tried = [None] * 6


class EGF:
    def __init__(self, obs_dim, na, seed):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.seed, self.na, self.od = seed, na, obs_dim
        self.net = Net(obs_dim, na)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        self.phase = "train"
        self.reset_on_attempt = os.environ.get("RESET_ON_ATTEMPT") == "1"
        self.no_prog = os.environ.get("NO_PROGRESS") == "1"
        self.tag = os.environ.get("AGENT_TAG", "A")
        # replay
        self.R_obs = np.zeros((REPLAY, obs_dim), np.float16)
        self.R_a = np.zeros(REPLAY, np.int64)
        self.R_b = np.zeros(REPLAY, np.float32)
        self.R_r = np.zeros(REPLAY, np.float32)
        self.R_reach = np.zeros(REPLAY, np.float32)
        self.R_held = np.zeros(REPLAY, bool)
        self.R_n = 0
        self.R_ptr = 0
        self.n_pushed = 0
        # odometry
        self.D_cnt = np.zeros(na)
        self.D_sum = np.zeros((na, 3))
        self.D_sq = np.zeros((na, 3))
        self.K = None
        self.D_valid_step = None
        self.K_changes = 0
        self.mis_n = 0
        self.mis_bad = 0
        # progress LSQ sums over [1, b]: n, sb, sr, sbr  (b in {0,1} so sbb = sb)
        self.ls = np.zeros(4)
        self.c0, self.c1 = -0.02, -1.0
        self.row_steps = 0
        self.train_steps = 0
        self.batch_steps = 0
        self.n_upd = 0
        self.N = None
        self.trav = {"train": 0, "eval": 0}
        self.expl = {"train": 0, "eval": 0}
        self.gsize = {"train": [], "eval": []}
        self.auc_hist = []
        self.flight_log = []
        self.last_loss = None

    # ------------------------------------------------------------ per-row state
    def _init_rows(self, N):
        self.N = N
        self.graph = [dict() for _ in range(N)]
        self.key = [(0, 0, 0)] * N
        self.node = [None] * N
        self.pend = [0.0] * N
        self.plan = [[] for _ in range(N)]
        self.clean = [False] * N
        self.exh = [False] * N
        self.last_trav = [False] * N

    @property
    def ready(self):
        return self.K is not None and self.row_steps >= WARM_ROWSTEPS

    # ------------------------------------------------------------ act
    def act(self, obs, info):
        N = len(obs)
        if self.N != N:
            self._init_rows(N)
        act_m = info["active"]
        nf, na_ = info["new_flight"], info["new_attempt"]
        out = self.rng.integers(0, self.na, N)
        idx = np.nonzero(act_m)[0]
        if len(idx) == 0:
            return out
        with torch.no_grad():
            lb, lp = self.net(torch.from_numpy(obs[idx]))
        PB = torch.sigmoid(lb).numpy()
        PP = lp.numpy()
        ready = self.ready
        for j, i in enumerate(idx):
            if nf[i] or na_[i]:
                self.key[i] = (0, 0, 0)
                self.pend[i] = 0.0
                self.plan[i] = []
                self.node[i] = None
                self.clean[i] = ready
                if nf[i]:
                    self.graph[i] = {}
                    self.exh[i] = False
                elif self.reset_on_attempt:
                    self.graph[i] = {}
            if not self.clean[i]:
                self.last_trav[i] = False
                continue  # warm-up / unclean row: random action
            g = self.graph[i]
            k = self.key[i]
            node = g.get(k)
            if node is None:
                node = Node(self.pend[i], PB[j].copy(), PP[j].copy())
                g[k] = node
            self.node[i] = node
            plan = self.plan[i]
            if plan:
                out[i] = plan.pop(0)
                self.last_trav[i] = True
                continue
            self.last_trav[i] = False
            out[i] = self._choose(i, g, k, node)
        return out

    def _choose(self, i, g, k, node):
        un = [a for a in range(6) if node.tried[a] is None]
        U = [a for a in un if node.pb[a] < TAU_B]
        if U:
            if self.no_prog:
                s = np.array([-node.pb[a] for a in U]) + self.rng.random(len(U)) * 1e-4
                return U[int(np.argmax(s))]
            s = np.array([node.pp[a] - BETA * node.pb[a] for a in U])
            c = np.nonzero(s >= s.max() - 0.05)[0]
            return U[int(self.rng.choice(c))]
        # frontier selection: BFS over flown edges
        par = {k: None}
        dist = {k: 0}
        q = [k]
        best, bf = None, -1e18
        h = 0
        while h < len(q):
            kk = q[h]
            h += 1
            nd = g.get(kk)
            if nd is None:
                continue
            L = dist[kk]
            for a in range(6):
                t = nd.tried[a]
                if t is None:
                    if self.no_prog:
                        F = -LAM * L - BETA * nd.pb[a]
                    else:
                        F = nd.prog + nd.pp[a] - BETA * nd.pb[a] - LAM * L
                    F += self.rng.random() * 1e-6
                    if F > bf:
                        bf, best = F, (kk, a)
                elif t != BLOCKED and t not in dist:
                    dist[t] = L + 1
                    par[t] = (kk, a)
                    q.append(t)
        if best is None:
            self.exh[i] = True
            return int(self.rng.integers(0, 6))
        kk, a = best
        path = []
        while par[kk] is not None:
            pk, pa = par[kk]
            path.append(pa)
            kk = pk
        path.reverse()
        if path:
            self.plan[i] = path[1:] + [a]
            self.last_trav[i] = True
            return path[0]
        return a

    # ------------------------------------------------------------ observe
    def observe(self, obs, actions, rewards, next_obs, info):
        act_b = info["active_before"]
        col = info["collided"]
        reached = info["reached"]
        term = info["flight_done"] | info["attempt_failed"]
        idx = np.nonzero(act_b)[0]
        n = len(idx)
        self.batch_steps += 1
        if n == 0:
            return
        self.row_steps += n
        if self.phase == "train":
            self.train_steps += n
        a = np.asarray(actions)[idx]
        # replay
        pos = (self.R_ptr + np.arange(n)) % REPLAY
        self.R_obs[pos] = obs[idx]
        self.R_a[pos] = a
        self.R_b[pos] = col[idx]
        self.R_r[pos] = rewards[idx]
        self.R_reach[pos] = reached[idx]
        self.R_held[pos] = ((self.n_pushed + np.arange(n)) % 20) == 0
        self.R_ptr = (self.R_ptr + n) % REPLAY
        self.R_n = min(REPLAY, self.R_n + n)
        self.n_pushed += n
        # progress LSQ
        m = ~reached[idx]
        b = col[idx][m].astype(np.float64)
        r = rewards[idx][m].astype(np.float64)
        self.ls += np.array([m.sum(), b.sum(), r.sum(), (b * r).sum()])
        nn_, sb, sr, sbr = self.ls
        det = nn_ * sb - sb * sb
        if nn_ > 200 and sb > 5 and det > 1e-9:
            self.c0 = (sb * sr - sb * sbr) / det
            self.c1 = (nn_ * sbr - sb * sr) / det
        # odometry
        d0, d1 = obs[:, 153], next_obs[:, 153]
        om = act_b & ~col & ~term & (d0 < 1) & (d1 < 1)
        oi = np.nonzero(om)[0]
        if len(oi):
            g0 = obs[oi, 150:153].astype(np.float64) * 32 * d0[oi, None]
            g1 = next_obs[oi, 150:153].astype(np.float64) * 32 * d1[oi, None]
            dg = g1 - g0
            ao = np.asarray(actions)[oi]
            if self.K is not None:
                self.mis_n += len(oi)
                self.mis_bad += int((np.abs(dg - self.K[ao]).max(1) > 0.5).sum())
            np.add.at(self.D_cnt, ao, 1)
            np.add.at(self.D_sum, ao, dg)
            np.add.at(self.D_sq, ao, dg * dg)
        # graph bookkeeping
        K = self.K
        for i in idx:
            nd = self.node[i]
            if not self.clean[i] or nd is None:
                continue
            ai = int(actions[i])
            if col[i]:
                nd.tried[ai] = BLOCKED
                self.plan[i] = []
            else:
                kn = (self.key[i][0] + int(K[ai][0]), self.key[i][1] + int(K[ai][1]),
                      self.key[i][2] + int(K[ai][2]))
                nd.tried[ai] = kn
                self.key[i] = kn
                self.pend[i] = nd.prog + float(rewards[i]) - self.c0
            self.node[i] = None
            if self.last_trav[i]:
                self.trav[self.phase] += 1
            else:
                self.expl[self.phase] += 1
        # flight bookkeeping
        fd = info["flight_done"]
        for i in np.nonzero(fd)[0]:
            if self.phase == "eval":
                if reached[i]:
                    cls = "success"
                elif self.exh[i]:
                    cls = "exhausted"
                elif not self.clean[i]:
                    cls = "unclean"
                elif self.last_trav[i]:
                    cls = "travelling_timeout"
                else:
                    cls = "exploring_timeout"
                self.flight_log.append(cls)
            if self.clean[i]:
                self.gsize[self.phase].append(len(self.graph[i]))
        # updates
        if self.batch_steps % UPD_EVERY == 0:
            self._update_D()
            self._update_net()
        if self.phase == "eval" and self.batch_steps % 50 == 0:
            self._dump()

    # ------------------------------------------------------------ learning
    def _update_D(self):
        if (self.D_cnt < 25).any():
            return
        mean = self.D_sum / self.D_cnt[:, None]
        var = self.D_sq / self.D_cnt[:, None] - mean ** 2
        std = np.sqrt(np.maximum(var, 0)).max(1)
        if (std >= 0.2).any():
            return
        Kn = np.round(mean).astype(np.int64)
        if self.K is None:
            self.K = Kn
            self.D_valid_step = int(self.row_steps)
        elif (Kn != self.K).any():
            self.K = Kn
            self.K_changes += 1
            self.clean = [False] * self.N

    def _update_net(self):
        if self.R_n < 4096:
            return
        cand = np.nonzero(~self.R_held[:self.R_n])[0]
        prog = min(1.0, self.train_steps / 300_000)
        lr = 3e-4 + (1e-3 - 3e-4) * 0.5 * (1 + math.cos(math.pi * prog))
        for gp in self.opt.param_groups:
            gp["lr"] = lr
        for _ in range(N_MB):
            ii = self.rng.choice(cand, MB)
            x = torch.from_numpy(self.R_obs[ii].astype(np.float32))
            aa = torch.from_numpy(self.R_a[ii])
            bb = torch.from_numpy(self.R_b[ii])
            rp = torch.from_numpy((self.R_r[ii] - self.c0 - self.c1 * self.R_b[ii]
                                   - 5.0 * self.R_reach[ii]).astype(np.float32))
            lb, lp = self.net(x)
            lb = lb.gather(1, aa[:, None])[:, 0]
            lp = lp.gather(1, aa[:, None])[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(lb, bb) + nn.functional.huber_loss(lp, rp)
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            self.last_loss = float(loss)
        self.n_upd += 1
        if self.n_upd % 10 == 0:
            self.auc_hist.append((int(self.row_steps), self._auc()))

    def _auc(self):
        from scipy.stats import rankdata
        ii = np.nonzero(self.R_held[:self.R_n])[0][-20000:]
        if len(ii) < 200:
            return None
        y = self.R_b[ii]
        if y.sum() < 5 or y.sum() > len(y) - 5:
            return None
        with torch.no_grad():
            lb, _ = self.net(torch.from_numpy(self.R_obs[ii].astype(np.float32)))
        s = lb.gather(1, torch.from_numpy(self.R_a[ii])[:, None])[:, 0].numpy()
        rk = rankdata(s)
        npos = y.sum()
        nneg = len(y) - npos
        return float((rk[y > 0].sum() - npos * (npos + 1) / 2) / (npos * nneg))

    def curriculum(self, stats):
        if self.train_steps < 60_000:
            return [3, 3, 2, 1, 1, 1, 1, 1, 1, 1]
        return None

    def end_training(self):
        self._dump()

    def _dump(self):
        d = dict(tag=self.tag, seed=self.seed, phase=self.phase, row_steps=int(self.row_steps),
                 train_steps=int(self.train_steps), D_valid_step=self.D_valid_step,
                 K=None if self.K is None else self.K.tolist(), K_changes=self.K_changes,
                 c0=self.c0, c1=self.c1,
                 odo_mismatch_rate=(self.mis_bad / self.mis_n if self.mis_n else None),
                 odo_checked=self.mis_n, auc_hist=self.auc_hist, auc_final=self._auc(),
                 mean_graph_size={k: (float(np.mean(v)) if v else None) for k, v in self.gsize.items()},
                 travel_steps=self.trav, explore_steps=self.expl,
                 travel_frac={k: (self.trav[k] / max(1, self.trav[k] + self.expl[k])) for k in self.trav},
                 flight_log=self.flight_log)
        p = os.environ.get("LOGDIR", os.path.join(HERE, "logs"))
        os.makedirs(p, exist_ok=True)
        with open(os.path.join(p, f"{self.tag}_s{self.seed}.json"), "w") as f:
            json.dump(d, f)


def make_agent(obs_dim, n_actions, seed):
    return EGF(obs_dim, n_actions, seed)

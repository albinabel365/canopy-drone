"""R2/C2 agent: LWM-DFS (B0) + collision pricing fix + multi-scale region counts + learned escape value E.

Derived from workspace/r1/c1/lwm_dfs.py (B0 part kept: M_bump 150-128-128-6, M_prog 4-32-6, learned D, lam_c, dead
reckoning p with compass re-anchoring, Bsa/Nsa episodic memory, Gumbel-argmax with T 1.0 -> 0.1 over 60k steps, curriculum).
Defaults: beta=2, log form, beta2=0.3*beta (c1 needed env vars; here none needed for MAIN).
Score: S(a) = (1-pb')pg - lam*pb'*(1+Pmax) - 0.02 - P(a) - beta2*log1p(Nsa) + (1-pb')*eta_eff*E(a)
        P(a) = beta*sum_s w_s*log1p(Nreg_s[region_s(next cell)]),  Pmax = max_a P(a),  w=(1,.5,.25), s in {1,2,3}
E: MLP 12-32-32-1 over 12 memory features (no action id, no direction), hindsight target over H=32 steps,
   eta_eff = eta*clip(R2_heldout/0.2,0,1).
Env flags: C2_SCALES (123|1), C2_E (1|0), C2_SHUF (0|1: permute the (N,6,12) block across rows at inference only, fixed seed),
C2_ETA (1.5), C2_LOG (log path prefix).

MAJOR-RULE COMPLIANCE (see METHOD.md sec. 10 and RESULTS.md): all action-deciding parameters are fitted from own experience
(M_bump, M_prog, D, lam_c, E). Declared lattice priors: rint quantiser and floor(r/s) regions s in {1,2,3}, fixed weights.
No rule inspects a ray index, action index or compass direction; the compass MAGNITUDE (scalar) is used in E's features.
FLAG FOR AUDITOR: Bsa override (pb'=1 when this (cell, action) bumped earlier in this flight) is episodic memory (as c1).
"""
import json
import os
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import rankdata

CAP = 200_000
HOLD = 5000
BATCH = 2048
CHECK = [10_000, 25_000, 50_000, 100_000, 200_000, 300_000]
H = 32
ECAP = 100_000
EHOLD = 3000
NF = 12
LN100 = float(np.log(100.0)); LN64 = float(np.log(64.0))


def _key(p):
    r = np.clip(np.rint(p), -500, 500).astype(np.int64) + 512
    return (r[..., 0] << 20) | (r[..., 1] << 10) | r[..., 2]


class LWM:
    def __init__(self, obs_dim, na, seed):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.shuf_rng = np.random.default_rng(12345 + seed)
        self.seed, self.na = seed, na
        self.beta = float(os.environ.get("LWM_BETA", "2.0"))
        self.beta2 = 0.3 * self.beta
        self.reset_att = False
        self.upd = 2; self.every = 8
        self.logp = os.environ.get("C2_LOG")
        sc = os.environ.get("C2_SCALES", "123")
        self.scales = [int(c) for c in sc]
        self.w = np.array([1.0, 0.5, 0.25][:len(self.scales)])
        self.useE = os.environ.get("C2_E", "1") == "1"
        self.shuf = os.environ.get("C2_SHUF", "0") == "1"
        self.eta = float(os.environ.get("C2_ETA", "1.5"))
        self.bump = nn.Sequential(nn.Linear(150, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, na))
        self.prog = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, na))
        self.ob = torch.optim.Adam(self.bump.parameters(), lr=1e-3)
        self.op = torch.optim.Adam(self.prog.parameters(), lr=3e-3)
        self.netE = nn.Sequential(nn.Linear(NF, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))
        self.oE = torch.optim.Adam(self.netE.parameters(), lr=1e-3)
        self.rd = np.zeros((CAP, 150), np.float16); self.ruc = np.zeros((CAP, 4), np.float32)
        self.ra = np.zeros(CAP, np.int64); self.rr = np.zeros(CAP, np.float32); self.rb = np.zeros(CAP, np.float32)
        self.ptr = 0; self.size = 0
        self.EX = np.zeros((ECAP, NF), np.float32); self.EY = np.zeros(ECAP, np.float32)
        self.eptr = 0; self.esize = 0; self.eupd = 0
        self.r2E = 0.0
        self.Dsum = np.zeros((na, 3)); self.Dn = np.zeros(na)
        self.lam_sum = 1.0; self.lam_n = 1
        self.steps = 0; self.calls = 0; self.N = None
        self.phase = "train"
        self.nextck = 0
        self.eta_pos = {"train": 0, "eval": 0}; self.eta_tot = {"train": 0, "eval": 0}
        self.log = dict(checkpoints=[], bumps_by_phase=[0] * 6, steps_by_phase=[0] * 6, flights=[], reanch=0, moves=0,
                        eval_bumps=0, eval_steps=0, beta=self.beta, scales=sc, useE=self.useE, shuf=self.shuf,
                        eta=self.eta)

    @property
    def D(self):
        return self.Dsum / np.maximum(self.Dn, 1)[:, None]

    def _init_rows(self, N):
        self.N = N
        self.p = np.zeros((N, 3)); self.offs = np.zeros((N, 3)); self.cs = np.ones(N)
        self.Nreg = [dict() for _ in range(N)]; self.Nsa = [dict() for _ in range(N)]; self.Bsa = [dict() for _ in range(N)]
        self.lastkey = np.zeros(N, np.int64); self.lasta = np.zeros(N, np.int64)
        self.since = np.zeros(N); self.att = np.zeros(N); self.best = np.zeros(N)
        self.fa = np.zeros((N, NF), np.float32); self.fvalid = False
        self.Rf = np.zeros((N, H, NF), np.float32); self.Rn = np.zeros((N, H), np.float32)
        self.Rd = np.zeros((N, H), np.float32); self.Rb = np.zeros((N, H), np.float32); self.rcnt = np.zeros(N, np.int64)
        self.ncell = np.zeros(N, np.int64); self.fsteps = np.zeros(N, np.int64)
        self.regd = np.zeros(N); self.rega = np.zeros(N)
        self.start_d = np.zeros(N); self.min_d = np.zeros(N); self.max_ap = np.zeros(N)
        self.best_att = np.zeros(N); self.ap_best = np.zeros(N); self.u0 = np.zeros((N, 3))

    def rkeys(self, p):
        r = np.clip(np.rint(p), -500, 500).astype(np.int64) + 512
        out = []
        for s in self.scales:
            q = r // s
            out.append((((q[..., 0] << 20) | (q[..., 1] << 10) | q[..., 2]) * 4 + s))
        return np.stack(out, -1)

    def _reset(self, rows, obs, flight):
        k = self.rkeys(np.zeros(3)).tolist()
        for i in rows:
            self.p[i] = 0
            c = obs[i, 153]
            self.offs[i] = obs[i, 150:153] * c * 32; self.cs[i] = c
            d0 = min(c, 1.0) * 32
            nrm = np.linalg.norm(self.offs[i])
            self.u0[i] = self.offs[i] / nrm if nrm > 1e-6 else 0
            self.since[i] = 0; self.rcnt[i] = 0
            self.best_att[i] = d0; self.ap_best[i] = 0
            if flight:
                self.Nreg[i] = {}; self.Nsa[i] = {}; self.Bsa[i] = {}
                self.att[i] = 0; self.best[i] = d0
                self.fsteps[i] = 0; self.regd[i] = 0; self.rega[i] = 0
                self.start_d[i] = d0; self.min_d[i] = d0; self.max_ap[i] = 0
            else:
                self.att[i] = min(self.att[i] + 1, 2)
            d = self.Nreg[i]
            for kk in k:
                d[kk] = d.get(kk, 0) + 1
            if flight:
                self.ncell[i] = 1

    def act(self, obs, info):
        N = len(obs)
        if self.N != N:
            self._init_rows(N)
            self._reset(range(N), obs, True)
        else:
            nf = np.where(info["new_flight"] & info["active"])[0]
            na_ = np.where(info["new_attempt"] & info["active"] & ~info["new_flight"])[0]
            self._reset(nf, obs, True)
            self._reset(na_, obs, False)
        key = _key(self.p)
        if self.steps < 3000 and self.phase == "train":
            a = self.rng.integers(0, self.na, N)
            self.lasta = a; self.lastkey = key; self.fvalid = False
            return a
        self.fvalid = True
        D = self.D
        with torch.no_grad():
            pb = torch.sigmoid(self.bump(torch.from_numpy(obs[:, :150]))).numpy()
            pg = self.prog(torch.from_numpy(obs[:, 150:154])).numpy()
        act_rows = np.where(info["active"])[0]
        B = np.zeros((N, self.na)); NS = np.zeros((N, self.na))
        rngA = range(self.na)
        for i in act_rows:
            k = int(key[i]) * 8; bd = self.Bsa[i]; nd = self.Nsa[i]
            B[i] = [bd.get(k + a, 0) for a in rngA]
            NS[i] = [nd.get(k + a, 0) for a in rngA]
        pb2 = np.where(B > 0, 1.0, pb)
        nxt = self.p[:, None, :] + D[None]
        Kn = self.rkeys(nxt)                                   # (N,6,S)
        Kc = self.rkeys(self.p)                                # (N,S)
        Kn = np.where((pb2 < 0.5)[:, :, None], Kn, Kc[:, None, :])
        S_ = len(self.scales)
        CNT = np.zeros((N, self.na, S_)); CUR = np.zeros((N, S_))
        for i in act_rows:
            d = self.Nreg[i]
            CNT[i] = [[d.get(k, 0) for k in row] for row in Kn[i].tolist()]
            CUR[i] = [d.get(k, 0) for k in Kc[i].tolist()]
        P = self.beta * (np.log1p(CNT) * self.w).sum(-1)       # (N,6)
        Pmax = P.max(1)
        lam = self.lam_sum / self.lam_n
        T = max(0.1, 1.0 - 0.9 * self.steps / 60_000) if self.phase == "train" else 0.1
        S = (1 - pb2) * pg - lam * pb2 * (1 + Pmax[:, None]) - 0.02 - P - self.beta2 * np.log1p(NS)
        if self.useE:
            f = np.zeros((N, self.na, NF), np.float32)
            for j in range(S_):
                f[:, :, j] = np.log1p(CNT[:, :, j]) / LN100
                f[:, :, 3 + j] = (np.log1p(CUR[:, j]) / LN100)[:, None]
            dist = np.minimum(obs[:, 153], 1.0) * 32
            f[:, :, 6] = (np.log1p(self.since) / LN64)[:, None]
            f[:, :, 7] = ((dist - self.best) / 8)[:, None]
            f[:, :, 8] = (self.att / 2)[:, None]
            f[:, :, 9] = pb2; f[:, :, 10] = pg
            f[:, :, 11] = (1 - pb2) * (CNT[:, :, 0] == 0)
            fE = f
            if self.shuf:
                fE = f[self.shuf_rng.permutation(N)]
            with torch.no_grad():
                E = self.netE(torch.from_numpy(np.ascontiguousarray(fE).reshape(-1, NF))).numpy().reshape(N, self.na)
            eta_eff = self.eta * float(np.clip(self.r2E / 0.2, 0, 1))
            S = S + (1 - pb2) * eta_eff * E
            ph = "train" if self.phase == "train" else "eval"
            self.eta_tot[ph] += len(act_rows)
            if eta_eff > 0:
                self.eta_pos[ph] += len(act_rows)
        g = -np.log(-np.log(self.rng.random(S.shape) + 1e-12) + 1e-12)
        a = np.argmax(S / T + g, 1)
        if self.useE:
            self.fa = f[np.arange(N), a]
        for i in act_rows:
            k = int(key[i]) * 8 + int(a[i]); self.Nsa[i][k] = self.Nsa[i].get(k, 0) + 1
        self.lasta = a; self.lastkey = key
        return a

    def observe(self, obs, actions, rewards, next_obs, info):
        act = info["active_before"]
        term = info["flight_done"] | info["attempt_failed"]
        ok = act & ~term
        nact = int(act.sum())
        bump = next_obs[:, 154] > 0.5
        if self.phase == "train":
            ph = min(int(np.searchsorted(CHECK, self.steps, side="right")), 5)
            self.log["bumps_by_phase"][ph] += int((info["collided"] & act).sum()); self.log["steps_by_phase"][ph] += nact
        else:
            self.log["eval_bumps"] += int((info["collided"] & act).sum()); self.log["eval_steps"] += nact
        self.fsteps[act] += 1
        newcell = np.zeros(self.N)
        idx = np.where(ok)[0]
        if len(idx):
            c0 = obs[idx, 153]; c1 = next_obs[idx, 153]
            b = bump[idx]; a = actions[idx]
            n = len(idx); w = (self.ptr + np.arange(n)) % CAP
            self.rd[w] = obs[idx, :150]; self.ruc[w] = obs[idx, 150:154]; self.ra[w] = a
            self.rr[w] = rewards[idx]; self.rb[w] = b
            self.ptr = (self.ptr + n) % CAP; self.size = min(CAP, self.size + n)
            if b.any():
                self.lam_sum += float(-rewards[idx][b].sum()); self.lam_n += int(b.sum())
            off0 = obs[idx, 150:153] * c0[:, None] * 32; off1 = next_obs[idx, 150:153] * c1[:, None] * 32
            m = (~b) & (c0 < 0.9) & (c1 < 0.9)
            if m.any():
                np.add.at(self.Dsum, a[m], (off1 - off0)[m]); np.add.at(self.Dn, a[m], 1)
            D = self.D
            for j, i in enumerate(idx):
                k = int(self.lastkey[i]); aa = int(a[j])
                if b[j]:
                    d = self.Bsa[i]; kk = k * 8 + aa; d[kk] = d.get(kk, 0) + 1
                else:
                    self.p[i] += D[aa]; self.log["moves"] += 1
                    if self.cs[i] < 0.9 and c1[j] < 0.9:
                        self.p[i] = off1[j] - self.offs[i]; self.log["reanch"] += 1
                    ks = self.rkeys(self.p[i]).tolist(); d = self.Nreg[i]
                    if d.get(ks[0], 0) == 0:
                        newcell[i] = 1; self.ncell[i] += 1
                    for kk in ks:
                        d[kk] = d.get(kk, 0) + 1
            # measurement-only per-flight statistics
            dist1 = np.minimum(c1, 1.0) * 32
            self.min_d[idx] = np.minimum(self.min_d[idx], dist1)
            ba = np.minimum(self.best_att[idx], dist1)
            self.regd[idx] = np.maximum(self.regd[idx], dist1 - ba); self.best_att[idx] = ba
            ap = -(self.p[idx] * self.u0[idx]).sum(1)
            self.ap_best[idx] = np.maximum(self.ap_best[idx], ap)
            self.rega[idx] = np.maximum(self.rega[idx], self.ap_best[idx] - ap)
            self.max_ap[idx] = np.maximum(self.max_ap[idx], ap)
            self.since[idx] += 1; self.since[idx[newcell[idx] > 0]] = 0
            bb = self.best[idx].copy()
            self.best[idx] = np.minimum(self.best[idx], dist1)
            if self.useE and self.fvalid:
                pos = self.rcnt[idx] % H
                self.Rf[idx, pos] = self.fa[idx]; self.Rn[idx, pos] = newcell[idx]
                self.Rd[idx, pos] = dist1; self.Rb[idx, pos] = bb
                self.rcnt[idx] += 1
                full = idx[self.rcnt[idx] >= H]
                if len(full):
                    op = self.rcnt[full] % H
                    y = (self.Rn[full].sum(1) + np.maximum(0, self.Rb[full, op] - self.Rd[full].min(1))) / H
                    nf = len(full); w2 = (self.eptr + np.arange(nf)) % ECAP
                    self.EX[w2] = self.Rf[full, op]; self.EY[w2] = y
                    self.eptr = (self.eptr + nf) % ECAP; self.esize = min(ECAP, self.esize + nf)
            elif self.useE:
                self.rcnt[idx] = 0
        tr = np.where(term & act)[0]
        if len(tr):
            self.rcnt[tr] = 0
        for i in np.where(info["flight_done"] & act)[0]:
            self.log["flights"].append((self.phase, int(self.ncell[i]), int(self.fsteps[i]), bool(info["reached"][i]),
                                        float(self.regd[i]), float(self.rega[i]), float(self.start_d[i]),
                                        float(self.min_d[i]), float(self.max_ap[i])))
        if self.phase == "train":
            self.steps += nact
            if self.nextck < len(CHECK) and self.steps >= CHECK[self.nextck]:
                self._checkpoint(CHECK[self.nextck]); self.nextck += 1
        self.calls += 1
        if self.calls % self.every == 0 and self.size > 2500:
            self._update()
        if self.phase != "train" and (self.calls % 50 == 0 or (info["flight_done"].any() and nact <= 24)):
            self._write()

    def _phys(self, off):
        start = 0 if self.size < CAP else self.ptr
        return (start + off) % CAP

    def _ephys(self, off):
        start = 0 if self.esize < ECAP else self.eptr
        return (start + off) % ECAP

    def _update(self):
        hold = min(HOLD, self.size // 3); ntr = self.size - hold
        for _ in range(self.upd):
            ph = self._phys(self.rng.integers(0, ntr, BATCH))
            x = torch.from_numpy(self.rd[ph].astype(np.float32)); a = torch.from_numpy(self.ra[ph])
            y = torch.from_numpy(self.rb[ph])
            lg = self.bump(x).gather(1, a[:, None])[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(lg, y)
            self.ob.zero_grad(); loss.backward(); self.ob.step()
            nb = 1 - y
            if nb.sum() > 0:
                pr = self.prog(torch.from_numpy(self.ruc[ph])).gather(1, a[:, None])[:, 0]
                t = torch.from_numpy(self.rr[ph] + 0.02)
                l2 = (nb * (pr - t) ** 2).sum() / nb.sum()
                self.op.zero_grad(); l2.backward(); self.op.step()
        if self.useE and self.esize > 5000:
            ntr = self.esize - EHOLD
            for _ in range(2):
                ph = self._ephys(self.rng.integers(0, ntr, 1024))
                x = torch.from_numpy(self.EX[ph]); y = torch.from_numpy(self.EY[ph])
                loss = ((self.netE(x)[:, 0] - y) ** 2).mean()
                self.oE.zero_grad(); loss.backward(); self.oE.step()
            self.eupd += 1
            if self.eupd % 50 == 0:
                self.r2E = self._e_r2()

    def _e_r2(self):
        if self.esize <= EHOLD + 100:
            return 0.0
        ph = self._ephys(np.arange(self.esize - EHOLD, self.esize))
        with torch.no_grad():
            pr = self.netE(torch.from_numpy(self.EX[ph]))[:, 0].numpy()
        y = self.EY[ph]
        return float(1 - ((pr - y) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-9))

    def _heldout(self):
        hold = min(HOLD, self.size // 3)
        ph = self._phys(np.arange(self.size - hold, self.size))
        ar = np.arange(len(ph))
        with torch.no_grad():
            lg = self.bump(torch.from_numpy(self.rd[ph].astype(np.float32))).numpy()[ar, self.ra[ph]]
            pr = self.prog(torch.from_numpy(self.ruc[ph])).numpy()[ar, self.ra[ph]]
        y = self.rb[ph]; npos = y.sum(); nneg = len(y) - npos
        auc = float((rankdata(lg)[y > 0].sum() - npos * (npos + 1) / 2) / (npos * nneg)) if npos > 0 and nneg > 0 else None
        nb = y < 0.5; t = self.rr[ph][nb] + 0.02
        r2 = float(1 - ((pr[nb] - t) ** 2).sum() / max(((t - t.mean()) ** 2).sum(), 1e-9)) if nb.sum() > 10 else None
        return auc, r2, float(y.mean())

    def _checkpoint(self, s):
        auc, r2, br = self._heldout()
        e = self._e_r2() if self.useE else None
        if self.useE:
            self.r2E = e
        self.log["checkpoints"].append(dict(step=s, bump_auc=auc, prog_r2=r2, bump_rate=br, e_r2=e,
                                            eta_gate=float(np.clip(self.r2E / 0.2, 0, 1)), esize=self.esize))
        self._write()

    def _write(self):
        if not self.logp:
            return
        out = dict(self.log)
        out["D"] = self.D.round(3).tolist(); out["Dn"] = self.Dn.tolist()
        out["lam_c"] = self.lam_sum / self.lam_n
        out["r2E_final"] = self._e_r2() if self.useE else None
        out["eta_frac_train"] = self.eta_pos["train"] / max(1, self.eta_tot["train"])
        out["eta_frac_eval"] = self.eta_pos["eval"] / max(1, self.eta_tot["eval"])
        out["reanchor_frac"] = self.log["reanch"] / max(1, self.log["moves"])
        with open(f"{self.logp}_s{self.seed}.json", "w") as f:
            json.dump(out, f)

    def end_training(self):
        self._write()

    def curriculum(self, stats):
        if self.steps < 50_000:
            return [1, 1, 1, 1, .3, .3, .2, .2, .2, .2]
        return [0.3 + (1 - stats[l][1]) if stats[l][0] >= 8 else 1.0 for l in range(1, 11)]


def make_agent(obs_dim, n_actions, seed):
    return LWM(obs_dim, n_actions, seed)

"""LWM-DFS: learned one-step world models + episodic visit counts (R1/C1).

MAJOR-RULE COMPLIANCE TABLE (RULES.md)
| component                | what it is                                             | learned from own experience?            | hand-coded direction / geometry? |
| M_bump  (150-128-128-6)  | P(bump | depth, action), BCE on taken head              | yes, SGD on replay                      | no                               |
| M_prog  (4-32-6)         | E[reward+0.02 | compass, action] on non-bump steps     | yes, SGD on replay                      | no                               |
| D (6x3)                  | running mean of compass-offset change per action       | yes, running mean                       | no (signed-perm structure NOT assumed) |
| lam_c                    | running mean of -reward on bump steps                  | yes                                     | no                               |
| position p, key=round(p) | dead reckoning with learned D; re-anchor on compass    | uses learned D only; round = quantiser  | no axes known; no ray geometry   |
| N_cell, N_sa, B_sa       | counts of own visits / tries / bumps (episodic memory) | yes, experienced outcomes               | no                               |
| score S, softmax         | sum of learned predictions and direction-free penalties| -                                       | no if-then on depth/compass; no map/A*/BFS |
| curriculum               | level weights from own recent success                  | -                                       | no                               |
FLAG FOR AUDITOR: B_sa override (p_b'=1 if B_sa[(key,a)]>0) is a read-out of the experienced outcome of that exact
action in that exact (dead-reckoned) cell, i.e. episodic memory; it is not a rule on observations. Ablation A keeps it.
CLARIFICATION vs METHOD.md: D is the change of compass offset (off=u*c*32) per action, so p accumulates D and is
re-anchored by p = off_now - off_start (METHOD wrote off_start - off_now; sign made consistent with D).
Env vars: LWM_BETA (1.0), LWM_FORM (log|sqrt), LWM_RESET_ATTEMPT (0|1, ablation B), LWM_UPD (grad steps per update,2),
LWM_EVERY (8), LWM_LOG (log path prefix).
"""
import json
import os
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import rankdata

QH_ON = os.environ.get("LWM_QH", "0") == "1"
QH_NODEPTH = os.environ.get("LWM_QH_NODEPTH", "0") == "1"
QH_UPD = int(os.environ.get("QH_UPD", "4"))
QH_W = int(os.environ.get("QH_W", "128"))
QH_H = 24
BUMP_K = float(os.environ.get("LWM_BUMPK", "1.3"))  # 1.0 = B0 price lam*(1+beta*L); fallback 1.3
CAP = 200_000
HOLD = 5000
BATCH = 2048
CHECK = [10_000, 25_000, 50_000, 100_000, 200_000, 300_000]


def _key(p):
    r = np.clip(np.rint(p), -500, 500).astype(np.int64) + 512
    return (r[..., 0] << 20) | (r[..., 1] << 10) | r[..., 2]


class LWM:
    def __init__(self, obs_dim, na, seed):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.seed, self.na = seed, na
        self.beta = float(os.environ.get("LWM_BETA", "2.0"))
        self.beta2 = 0.3 * self.beta
        self.form = os.environ.get("LWM_FORM", "log")
        self.reset_att = os.environ.get("LWM_RESET_ATTEMPT", "0") == "1"
        self.upd = int(os.environ.get("LWM_UPD", "2"))
        self.every = int(os.environ.get("LWM_EVERY", "8"))
        self.logp = os.environ.get("LWM_LOG")
        self.bump = nn.Sequential(nn.Linear(150, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, na))
        self.prog = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, na))
        self.ob = torch.optim.Adam(self.bump.parameters(), lr=1e-3)
        self.op = torch.optim.Adam(self.prog.parameters(), lr=3e-3)
        if QH_ON:
            W = QH_W
            self.qh = nn.Sequential(nn.Linear(154, W), nn.ReLU(), nn.Linear(W, W), nn.ReLU(), nn.Linear(W, na))
            self.oq = torch.optim.Adam(self.qh.parameters(), lr=1e-3)
            self.qd = np.zeros((CAP, 150), np.float16); self.qc = np.zeros((CAP, 4), np.float32)
            self.qa = np.zeros(CAP, np.int64); self.qy = np.zeros(CAP, np.float32)
            self.qptr = 0; self.qsize = 0
            self.qstd = 0.3; self.qupd = 0; self.gate_step = None; self.alpha_eff = 0.0; self.qr2_last = None
            self.dmask = torch.zeros(154); self.dmask[150:] = 1.0 if False else 1.0
            self.dmask[:150] = 0.0 if QH_NODEPTH else 1.0
        self.rd = np.zeros((CAP, 150), np.float16); self.ruc = np.zeros((CAP, 4), np.float32)
        self.ra = np.zeros(CAP, np.int64); self.rr = np.zeros(CAP, np.float32); self.rb = np.zeros(CAP, np.float32)
        self.ptr = 0; self.size = 0
        self.Dsum = np.zeros((na, 3)); self.Dn = np.zeros(na)
        self.lam_sum = 1.0; self.lam_n = 1
        self.steps = 0; self.calls = 0; self.N = None
        self.phase = "train"
        self.nextck = 0
        self.log = dict(checkpoints=[], bumps_by_phase=[0] * 6, steps_by_phase=[0] * 6, flights=[], reanch=0, moves=0,
                        eval_bumps=0, eval_steps=0, cause=dict(A=0, A_notD=0, B=0, C=0, D=0), beta=self.beta, form=self.form, reset_attempt=self.reset_att)

    @property
    def D(self):
        return self.Dsum / np.maximum(self.Dn, 1)[:, None]

    def _init_rows(self, N):
        self.N = N
        self.p = np.zeros((N, 3)); self.offs = np.zeros((N, 3)); self.cs = np.ones(N)
        self.Ncell = [dict() for _ in range(N)]; self.Nsa = [dict() for _ in range(N)]; self.Bsa = [dict() for _ in range(N)]
        self.lastkey = np.zeros(N, np.int64); self.lasta = np.zeros(N, np.int64)
        self.lpb = np.zeros(N); self.lB = np.zeros(N, bool)
        H = QH_H
        self.bd = np.zeros((N, H, 150), np.float16); self.bc = np.zeros((N, H, 4), np.float32)
        self.ba = np.zeros((N, H), np.int64); self.bv = np.zeros((N, H), np.float32); self.bf = np.zeros((N, H), bool)
        self.bhead = np.zeros(N, np.int64); self.bcnt = np.zeros(N, np.int64)

    def _reset(self, rows, obs, flight):
        k = int(_key(np.zeros(3)))
        for i in rows:
            self.p[i] = 0
            c = obs[i, 153]
            self.offs[i] = obs[i, 150:153] * c * 32; self.cs[i] = c
            if flight:
                self.Ncell[i] = {}; self.Nsa[i] = {}; self.Bsa[i] = {}
            self.Ncell[i][k] = self.Ncell[i].get(k, 0) + 1

    def act(self, obs, info):
        N = len(obs)
        if self.N != N:
            self._init_rows(N)
            self._reset(range(N), obs, True)
        else:
            nf = np.where(info["new_flight"] & info["active"])[0]
            na_ = np.where(info["new_attempt"] & info["active"] & ~info["new_flight"])[0]
            self._reset(nf, obs, True)
            self._reset(na_, obs, self.reset_att)
        key = _key(self.p)
        if self.steps < 3000 and self.phase == "train":
            a = self.rng.integers(0, self.na, N)
            self.lasta = a; self.lastkey = key; self.lpb[:] = 0; self.lB[:] = False
            return a
        D = self.D
        with torch.no_grad():
            pb = torch.sigmoid(self.bump(torch.from_numpy(obs[:, :150]))).numpy()
            pg = self.prog(torch.from_numpy(obs[:, 150:154])).numpy()
            if QH_ON:
                xq = torch.from_numpy(obs[:, :154].copy()) * self.dmask
                qhat = self.qh(xq).numpy() * self.qstd
                self.last_q = float(np.abs(qhat / QH_H).mean()); self.last_pg = float(np.abs(pg).mean())
                pg = self.alpha_eff * qhat / QH_H + (1 - self.alpha_eff) * pg
        act_rows = np.where(info["active"])[0]
        B = np.zeros((N, self.na)); NS = np.zeros((N, self.na))
        rngA = range(self.na)
        for i in act_rows:
            k = int(key[i]) * 8; bd = self.Bsa[i]; nd = self.Nsa[i]
            B[i] = [bd.get(k + a, 0) for a in rngA]
            NS[i] = [nd.get(k + a, 0) for a in rngA]
        pb2 = np.where(B > 0, 1.0, pb)
        nk = _key(np.rint(self.p[:, None, :] + D[None]))
        nk = np.where(pb2 < 0.5, nk, key[:, None])
        NC = np.zeros((N, self.na)); NCUR = np.zeros(N)
        for i in act_rows:
            d = self.Ncell[i]
            NC[i] = [d.get(int(k), 0) for k in nk[i]]
            NCUR[i] = d.get(int(key[i]), 0)
        NMAX = np.maximum(NCUR, NC.max(1))
        lam = self.lam_sum / self.lam_n
        if self.form == "sqrt":
            pen_c = 1 - 1 / np.sqrt(1 + NC); pen_s = 1 - 1 / np.sqrt(1 + NS)
        else:
            pen_c = np.log1p(NC); pen_s = np.log1p(NS)
        S = (1 - pb2) * pg - lam * pb2 * (1 + BUMP_K * self.beta * np.log1p(NMAX))[:, None] - 0.02 - self.beta * pen_c - self.beta2 * pen_s
        T = max(0.1, 1.0 - 0.9 * self.steps / 60_000) if self.phase == "train" else 0.1
        g = -np.log(-np.log(self.rng.random(S.shape) + 1e-12) + 1e-12)
        a = np.argmax(S / T + g, 1)
        self.lpb = pb2[np.arange(N), a]; self.lB = B[np.arange(N), a] > 0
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
            cb = info["collided"] & act
            if cb.any():
                c = self.log["cause"]; pbb = self.lpb[cb]; dd = self.lB[cb]
                c["A"] += int((pbb >= 0.5).sum()); c["A_notD"] += int(((pbb >= 0.5) & ~dd).sum())
                c["B"] += int((pbb < 0.2).sum()); c["C"] += int(((pbb >= 0.2) & (pbb < 0.5)).sum()); c["D"] += int(dd.sum())
        idx = np.where(ok)[0]
        for i in np.where(info["flight_done"] & act)[0]:
            self.log["flights"].append((self.phase, len(self.Ncell[i]), bool(info["reached"][i])))
        if QH_ON:
            self._qh_observe(obs, actions, rewards, info, act, term)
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
                    nk = int(_key(self.p[i])); d = self.Ncell[i]; d[nk] = d.get(nk, 0) + 1
        if self.phase == "train":
            self.steps += nact
            if self.nextck < len(CHECK) and self.steps >= CHECK[self.nextck]:
                self._checkpoint(CHECK[self.nextck]); self.nextck += 1
        self.calls += 1
        if self.calls % self.every == 0 and self.size > 2500:
            self._update()
        if self.phase != "train" and self.calls % 2000 == 0:
            self._write()

    # ---------------- Q_H hindsight labels
    @staticmethod
    def _label_window(v):
        """v: (..., n) per-step values; label_0 = max_{k=1..n} sum_{s<k} v_s (truncated window)."""
        return np.cumsum(v, -1).max(-1)

    def _qh_push(self, rows, d, c, a, v, f):
        pos = (self.bhead[rows] + self.bcnt[rows]) % QH_H
        self.bd[rows, pos] = d; self.bc[rows, pos] = c; self.ba[rows, pos] = a; self.bv[rows, pos] = v; self.bf[rows, pos] = f
        self.bcnt[rows] += 1

    def _qh_store(self, d, c, a, y):
        n = len(y)
        if n == 0:
            return
        w = (self.qptr + np.arange(n)) % CAP
        self.qd[w] = d; self.qc[w] = c; self.qa[w] = a; self.qy[w] = y
        self.qptr = (self.qptr + n) % CAP; self.qsize = min(CAP, self.qsize + n)

    def _qh_observe(self, obs, actions, rewards, info, act, term):
        col = info["collided"]; reached = info["reached"]
        q = np.where(col, 0.0, rewards + 0.02 - 5.0 * reached)
        v = q - 1.0 * col
        rows = np.where(act)[0]
        if len(rows):
            self._qh_push(rows, obs[rows, :150], obs[rows, 150:154], actions[rows], v[rows], col[rows])
        full = np.where(self.bcnt >= QH_H)[0]
        if len(full):
            idx = (self.bhead[full][:, None] + np.arange(QH_H)[None]) % QH_H
            vv = self.bv[full[:, None], idx]
            y = self._label_window(vv)
            h = self.bhead[full]
            keep = ~self.bf[full, h]
            self._qh_store(self.bd[full, h][keep], self.bc[full, h][keep], self.ba[full, h][keep], y[keep])
            self.bhead[full] = (h + 1) % QH_H; self.bcnt[full] -= 1
        for i in np.where(term & act)[0]:
            n = int(self.bcnt[i])
            if n == 0:
                continue
            idx = (self.bhead[i] + np.arange(n)) % QH_H
            vv = self.bv[i, idx]
            ys = np.array([self._label_window(vv[j:]) for j in range(n)])
            keep = ~self.bf[i, idx]
            self._qh_store(self.bd[i, idx][keep], self.bc[i, idx][keep], self.ba[i, idx][keep], ys[keep])
            self.bcnt[i] = 0; self.bhead[i] = 0

    def _qh_update(self):
        hold = min(HOLD, self.qsize // 3); ntr = self.qsize - hold
        if ntr < 1000:
            return
        for _ in range(QH_UPD):
            off = self.rng.integers(0, ntr, BATCH)
            ph = ((0 if self.qsize < CAP else self.qptr) + off) % CAP
            x = torch.cat([torch.from_numpy(self.qd[ph].astype(np.float32)), torch.from_numpy(self.qc[ph])], 1) * self.dmask
            a = torch.from_numpy(self.qa[ph]); y = torch.from_numpy(self.qy[ph])
            sb = float(y.std())
            self.qstd = max(0.05, 0.99 * self.qstd + 0.01 * sb)
            pr = self.qh(x).gather(1, a[:, None])[:, 0]
            loss = ((pr - y / self.qstd) ** 2).mean()
            self.oq.zero_grad(); loss.backward(); self.oq.step()
        self.qupd += 1
        if self.qupd % 32 == 0:
            r2 = self._qh_r2()[0]
            self.qr2_last = r2
            if self.gate_step is None and r2 is not None and r2 > 0.10:
                self.gate_step = self.steps; self.alpha_eff = 0.7

    def _qh_r2(self):
        hold = min(HOLD, self.qsize // 3)
        if hold < 200:
            return None, None, None, None
        ph = ((0 if self.qsize < CAP else self.qptr) + np.arange(self.qsize - hold, self.qsize)) % CAP
        ar = np.arange(len(ph))
        x = torch.cat([torch.from_numpy(self.qd[ph].astype(np.float32)), torch.from_numpy(self.qc[ph])], 1)
        with torch.no_grad():
            qall = self.qh(x * self.dmask).numpy() * self.qstd
            pall = self.prog(torch.from_numpy(self.qc[ph])).numpy()
        q = qall[ar, self.qa[ph]]; pg = pall[ar, self.qa[ph]]
        y = self.qy[ph]; den = max(((y - y.mean()) ** 2).sum(), 1e-9)
        r2 = float(1 - ((q - y) ** 2).sum() / den)
        r2p = float(1 - ((pg * QH_H - y) ** 2).sum() / den)   # M_prog per-step prediction scaled by H vs same y
        return r2, r2p, float(np.abs(qall / QH_H).mean()), float(np.abs(pall).mean())

    def _phys(self, off):
        start = 0 if self.size < CAP else self.ptr
        return (start + off) % CAP

    def _update(self):
        hold = min(HOLD, self.size // 3); ntr = self.size - hold
        if QH_ON and self.qsize > 2500:
            self._qh_update()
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
        ck = dict(step=s, bump_auc=auc, prog_r2=r2, bump_rate=br)
        if QH_ON:
            a_, b_, c_, d_ = self._qh_r2()
            ck.update(qh_r2=a_, prog_as_predictor_r2=b_, mean_abs_qhat_over_H=c_, mean_abs_prog_hat=d_, gate_step=self.gate_step)
        self.log["checkpoints"].append(ck)
        self._write()

    def _write(self):
        if not self.logp:
            return
        out = dict(self.log); out["D"] = self.D.round(3).tolist(); out["Dn"] = self.Dn.tolist()
        out["lam_c"] = self.lam_sum / self.lam_n
        fl = self.log["flights"]
        out["flights"] = [[f[0], f[1], f[2]] for f in fl]
        out["gate_step"] = getattr(self, "gate_step", None)
        for ph in ("train", "eval"):
            v = [f[1] for f in fl if f[0] == ph]
            out["visited_%s" % ph] = float(np.mean(v)) if v else None
            out["n_flights_%s" % ph] = len(v)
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

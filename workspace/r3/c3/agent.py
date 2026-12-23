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
R3/C3 additions (flags read once in __init__; all unset => identical to r2/c3): ABL_MEMORY, ABL_PRICING, CURR_MAXLEVEL,
EVAL_DEPTH_NOISE, per-flight JSONL logging (LWM_LOG + _s{seed}.jsonl). Logging/noise use separate RNG and never touch the training stream.
Env vars: LWM_BETA (1.0), LWM_FORM (log|sqrt), LWM_RESET_ATTEMPT (0|1, ablation B), LWM_UPD (grad steps per update,2),
LWM_EVERY (8), LWM_LOG (log path prefix).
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


def _key(p):
    r = np.clip(np.rint(p), -500, 500).astype(np.int64) + 512
    return (r[..., 0] << 20) | (r[..., 1] << 10) | r[..., 2]


class LWM:
    def __init__(self, obs_dim, na, seed):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.seed, self.na = seed, na
        self.beta = 2.0  # hard-coded (R2/C3)
        self.beta2 = 0.3 * self.beta
        self.form = "log"  # hard-coded (R2/C3)
        self.mode = os.environ.get("C3_MODE", "main")  # main | randtarget | off
        self.w_n = 1.0; self.w_l = 1.0
        self.abl_mem = os.environ.get("ABL_MEMORY", "0") == "1"
        self.abl_price = os.environ.get("ABL_PRICING", "0") == "1"
        self.curr_max = int(os.environ.get("CURR_MAXLEVEL", "0"))
        self.eval_noise = os.environ.get("EVAL_DEPTH_NOISE", "0") == "1"
        if self.abl_mem:
            self.beta = 0.0; self.beta2 = 0.0
        self.nrng = np.random.default_rng(seed + 777)
        self._cur = None; self._pend = None
        self._keys_printed = False; self._keys_printed2 = False
        self.coll_split = {"train": [0, 0, 0, 0], "eval": [0, 0, 0, 0]}  # attempt-1 bumps: (a),(b),(c), total
        self.reset_att = os.environ.get("LWM_RESET_ATTEMPT", "0") == "1"
        self.upd = int(os.environ.get("LWM_UPD", "2"))
        self.every = int(os.environ.get("LWM_EVERY", "8"))
        self.logp = os.environ.get("LWM_LOG")
        self.bump = nn.Sequential(nn.Linear(150, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, na))
        self.prog = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, na))
        self.ob = torch.optim.Adam(self.bump.parameters(), lr=1e-3)
        self.op = torch.optim.Adam(self.prog.parameters(), lr=3e-3)
        self.rd = np.zeros((CAP, 150), np.float16); self.ruc = np.zeros((CAP, 4), np.float32)
        self.ra = np.zeros(CAP, np.int64); self.rr = np.zeros(CAP, np.float32); self.rb = np.zeros(CAP, np.float32)
        self.ptr = 0; self.size = 0
        self.Dsum = np.zeros((na, 3)); self.Dn = np.zeros(na)
        self.lam_sum = 1.0; self.lam_n = 1
        self.steps = 0; self.calls = 0; self.N = None
        self.phase = "train"
        self._nj = 0; self._jf = None
        self.nextck = 0
        self.log = dict(checkpoints=[], bumps_by_phase=[0] * 6, steps_by_phase=[0] * 6, flights=[], reanch=0, moves=0,
                        eval_bumps=0, eval_steps=0, beta=self.beta, form=self.form, reset_attempt=self.reset_att)

    @property
    def D(self):
        return self.Dsum / np.maximum(self.Dn, 1)[:, None]

    def _init_rows(self, N):
        self.N = N
        self.p = np.zeros((N, 3)); self.offs = np.zeros((N, 3)); self.cs = np.ones(N)
        self.Ncell = [dict() for _ in range(N)]; self.Nsa = [dict() for _ in range(N)]; self.Bsa = [dict() for _ in range(N)]
        self.lastkey = np.zeros(N, np.int64); self.lasta = np.zeros(N, np.int64)
        self.lastcls = np.zeros(N, np.int64)
        self.seqs = [[[]] for _ in range(N)]; self.kseqs = [[[]] for _ in range(N)]
        self.stk = [[] for _ in range(N)]; self.pos = [dict() for _ in range(N)]
        self.cells = [dict() for _ in range(N)]
        self.G = np.zeros(N); self.steps_att = np.zeros(N, np.int64); self.Lprev = np.ones(N)
        self.rmode = np.zeros(N, np.int64)  # 1 = replaying
        self.route = [None] * N; self.rj = np.zeros(N, np.int64)
        self.rrec = [None] * N; self.reps = [[] for _ in range(N)]
        self.coll1 = np.zeros(N, np.int64); self.collT = np.zeros(N, np.int64)
        self.k0 = int(_key(np.zeros(3)))
        self.d0 = np.zeros(N)
        self.fsteps = np.zeros(N, np.int64); self.nabort = np.zeros(N, np.int64)
        self.disc = [[] for _ in range(N)]

    def _reset(self, rows, obs, flight):
        k = int(_key(np.zeros(3)))
        for i in rows:
            self.p[i] = 0
            self.stk[i] = [(k, -1)]; self.pos[i] = {k: 0}
            self.G[i] = 0.0; self.steps_att[i] = 0; self.rmode[i] = 0; self.route[i] = None; self.rrec[i] = None
            if flight:
                self.seqs[i] = [[]]; self.kseqs[i] = [[]]; self.reps[i] = []
                self.cells[i] = {k: [0, 0, 0, 0.0, obs[i, :150].astype(np.float16)]}
                self.coll1[i] = 0; self.collT[i] = 0; self.Lprev[i] = 1.0
                self.fsteps[i] = 0; self.nabort[i] = 0
                self.d0[i] = obs[i, 153] * 32  # start goal distance: logging-only proxy for level (never used for decisions)
            else:
                self.seqs[i].append([]); self.kseqs[i].append([])
            self.disc[i] = []
            c = obs[i, 153]
            self.offs[i] = obs[i, 150:153] * c * 32; self.cs[i] = c
            if flight:
                self.Ncell[i] = {}; self.Nsa[i] = {}; self.Bsa[i] = {}
            self.Ncell[i][k] = self.Ncell[i].get(k, 0) + 1

    def _perturb(self, obs):
        o = np.array(obs, np.float32, copy=True)
        d = o[:, :150]
        d = np.clip(d * (1.0 + self.nrng.normal(0.0, 0.15, d.shape)), 0, 1)
        d = np.where(self.nrng.random(d.shape) < 0.10, 1.0, d)
        o[:, :150] = d.astype(np.float32)
        return o

    def act(self, obs, info):
        if self.eval_noise and self.phase == "eval":
            fresh = self._perturb(obs)
            if self._pend is not None and self._pend[0].shape == fresh.shape:
                pn, tm = self._pend
                obs = np.where(tm[:, None], fresh, pn).astype(np.float32)
            else:
                obs = fresh
            self._cur = obs; self._pend = None
        N = len(obs)
        if self.N != N:
            self._init_rows(N)
            self._reset(range(N), obs, True)
        else:
            nf = np.where(info["new_flight"] & info["active"])[0]
            na_ = np.where(info["new_attempt"] & info["active"] & ~info["new_flight"])[0]
            self._reset(nf, obs, True)
            self._reset(na_, obs, self.reset_att)
        if not self._keys_printed:
            self._keys_printed = True
            print("INFO KEYS (act):", sorted(info.keys()), flush=True)
        key = _key(self.p)
        if self.mode != "off" and N == self.N and not (self.steps < 3000 and self.phase == "train"):
            rows_na = np.where(info["new_attempt"] & info["active"] & ~info["new_flight"])[0]
            if len(rows_na):
                self._select(rows_na)
        if self.steps < 3000 and self.phase == "train":
            a = self.rng.integers(0, self.na, N)
            self.lastcls[:] = 0
            self.lasta = a; self.lastkey = key
            return a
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
        nk = _key(np.rint(self.p[:, None, :] + D[None]))
        nk = np.where(pb2 < 0.5, nk, key[:, None])
        NC = np.zeros((N, self.na))
        for i in act_rows:
            d = self.Ncell[i]
            NC[i] = [d.get(int(k), 0) for k in nk[i]]
        lam = self.lam_sum / self.lam_n
        if self.form == "sqrt":
            pen_c = 1 - 1 / np.sqrt(1 + NC); pen_s = 1 - 1 / np.sqrt(1 + NS)
        else:
            pen_c = np.log1p(NC); pen_s = np.log1p(NS)
        Nmax = NC.max(1, keepdims=True)
        bump_term = lam * pb2 if self.abl_price else lam * pb2 * (1 + self.beta * np.log1p(Nmax))
        S = (1 - pb2) * pg - bump_term - 0.02 - self.beta * pen_c - self.beta2 * pen_s
        T = max(0.1, 1.0 - 0.9 * self.steps / 60_000) if self.phase == "train" else 0.1
        g = -np.log(-np.log(self.rng.random(S.shape) + 1e-12) + 1e-12)
        a = np.argmax(S / T + g, 1)
        a = a.copy()
        for i in act_rows:
            if self.rmode[i] == 1:
                a[i] = self.route[i][self.rj[i]][0]
                self.lastcls[i] = 0
                continue
            ai = int(a[i])
            k = int(key[i]) * 8 + ai; self.Nsa[i][k] = self.Nsa[i].get(k, 0) + 1
            self.lastcls[i] = 1 if B[i, ai] > 0 else (2 if pb[i, ai] >= 0.5 else 3)
        self.lasta = a; self.lastkey = key
        return a

    def observe(self, obs, actions, rewards, next_obs, info):
        act = info["active_before"]
        term = info["flight_done"] | info["attempt_failed"]
        if self.eval_noise and self.phase == "eval":
            if self._cur is not None and self._cur.shape == obs.shape:
                obs = self._cur
            next_obs = self._perturb(next_obs)
            self._pend = (next_obs, term | ~info["active"])
        ok = act & ~term
        nact = int(act.sum())
        bump = next_obs[:, 154] > 0.5
        if self.phase == "train":
            ph = min(int(np.searchsorted(CHECK, self.steps, side="right")), 5)
            self.log["bumps_by_phase"][ph] += int((info["collided"] & act).sum()); self.log["steps_by_phase"][ph] += nact
        else:
            self.log["eval_bumps"] += int((info["collided"] & act).sum()); self.log["eval_steps"] += nact
        idx = np.where(ok)[0]
        if not self._keys_printed2:
            self._keys_printed2 = True
            print("INFO KEYS (observe):", sorted(info.keys()), flush=True)
        self.steps_att[act] += 1
        self.fsteps[act] += 1
        for i in np.where(info["collided"] & act)[0]:
            self.collT[i] += 1
            if len(self.seqs[i]) == 1:
                self.coll1[i] += 1
                c = int(self.lastcls[i]); sp = self.coll_split[self.phase]
                sp[3] += 1
                if c:
                    sp[c - 1] += 1
        for i in np.where(term & act)[0]:
            r = self.rrec[i]
            if r is not None:
                if r["out"] is None:
                    r["out"] = "unfinished"
                r["att_steps"] = int(self.steps_att[i])
            self.Lprev[i] = max(1, int(self.steps_att[i]))
        for i in np.where(info["flight_done"] & act)[0]:
            lv = int(info["level"][i]) if "level" in info else -1
            self.log["flights"].append((self.phase, len(self.Ncell[i]), bool(info["reached"][i]), lv,
                                        len(self.seqs[i]), int(self.coll1[i]), int(self.collT[i]), float(self.d0[i])))
            self._jlog(i, info)
            if self.reps[i]:
                self.log.setdefault("replays", []).append((self.phase, float(self.d0[i]), bool(info["reached"][i]), len(self.seqs[i]), self.reps[i]))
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
                rep_on = self.rmode[i] == 1
                if b[j]:
                    d = self.Bsa[i]; kk = k * 8 + aa; d[kk] = d.get(kk, 0) + 1
                    if rep_on:
                        self.rmode[i] = 0; r = self.rrec[i]; r["out"] = "abort_bump"; r["abort"] = int(self.rj[i]); self.nabort[i] += 1
                else:
                    self.p[i] += D[aa]; self.log["moves"] += 1
                    if self.cs[i] < 0.9 and c1[j] < 0.9:
                        self.p[i] = off1[j] - self.offs[i]; self.log["reanch"] += 1
                    nk = int(_key(self.p[i]))
                    # episodic record (C3)
                    sq = self.seqs[i][-1]; ks = self.kseqs[i][-1]
                    sq.append(aa); ks.append(nk)
                    stk = self.stk[i]; pos = self.pos[i]
                    if nk in pos:
                        q = pos[nk]
                        for kx, _a in stk[q + 1:]:
                            pos.pop(kx, None)
                        del stk[q + 1:]
                    else:
                        pos[nk] = len(stk); stk.append((nk, aa))
                    self.G[i] += float(rewards[i]) + 0.02
                    le = len(stk) - 1; cd = self.cells[i]; ce = cd.get(nk)
                    if ce is None:
                        self.disc[i].append(int(self.steps_att[i]))
                        cd[nk] = [le, len(self.seqs[i]) - 1, len(sq), self.G[i], next_obs[i, :150].astype(np.float16)]
                    elif le < ce[0]:
                        ce[0] = le; ce[1] = len(self.seqs[i]) - 1; ce[2] = len(sq)
                    if rep_on:
                        route = self.route[i]; jj = int(self.rj[i]); r = self.rrec[i]
                        if nk != route[jj][1]:
                            self.rmode[i] = 0; r["out"] = "abort_key"; r["abort"] = jj; self.nabort[i] += 1
                            d = self.Ncell[i]; d[nk] = d.get(nk, 0) + 1
                        else:
                            self.rj[i] = jj + 1
                            if jj + 1 == len(route):
                                self.rmode[i] = 0; r["out"] = "arrived"
                    else:
                        d = self.Ncell[i]; d[nk] = d.get(nk, 0) + 1
        if self.phase == "train":
            self.steps += nact
            if self.nextck < len(CHECK) and self.steps >= CHECK[self.nextck]:
                self._checkpoint(CHECK[self.nextck]); self.nextck += 1
        self.calls += 1
        if self.calls % self.every == 0 and self.size > 2500:
            self._update()
        if self.phase != "train" and self.calls % 2000 == 0:
            self._write()

    def _jlog(self, i, info):
        if not self.logp:
            return
        reached = bool(info["reached"][i]); sa = int(self.steps_att[i])
        rec = dict(phase=self.phase, idx=self._nj, cells_visited=len(self.Ncell[i]), steps=int(self.fsteps[i]), reached=reached,
                   attempts=len(self.seqs[i]), coll1=int(self.coll1[i]), collT=int(self.collT[i]), replays=len(self.reps[i]),
                   replay_aborts=int(self.nabort[i]), disc_last100=int(sum(1 for t in self.disc[i] if t > sa - 100)))
        self._nj += 1
        if not reached:
            rec["n_open_final"] = self._n_open(i)
        if self._jf is None:
            self._jf = open(f"{self.logp}_s{self.seed}.jsonl", "a")
        self._jf.write(json.dumps(rec) + "\n"); self._jf.flush()

    def _n_open(self, i):
        """Visited cells with an open action (same test as _select); logging only, no RNG, no state change."""
        D = self.D
        ks = list(self.cells[i].keys())
        deps = np.stack([self.cells[i][k][4] for k in ks]).astype(np.float32)
        with torch.no_grad():
            pb = torch.sigmoid(self.bump(torch.from_numpy(deps))).numpy()
        ks_arr = np.array(ks, np.int64)
        P = np.stack([((ks_arr >> 20) & 1023) - 512, ((ks_arr >> 10) & 1023) - 512, (ks_arr & 1023) - 512], 1).astype(float)
        dest = _key(np.rint(P[:, None, :] + D[None]))
        Bd = self.Bsa[i]; Nd = self.Nsa[i]; Nc = self.Ncell[i]
        cnt = 0
        for c in range(len(ks)):
            kc = ks[c] * 8
            for a in range(self.na):
                if pb[c, a] < 0.5 and Nd.get(kc + a, 0) == 0 and Bd.get(kc + a, 0) == 0 and Nc.get(int(dest[c, a]), 0) == 0:
                    cnt += 1
                    break
        return cnt

    def _select(self, rows):
        """Choose a resumption target for rows starting attempt 2/3 (batched M_bump pass)."""
        D = self.D
        info_rows = []; deps = []
        for i in rows:
            ks = list(self.cells[i].keys())
            info_rows.append((i, ks)); deps.extend(self.cells[i][k][4] for k in ks)
        if not deps:
            return
        with torch.no_grad():
            pbs = torch.sigmoid(self.bump(torch.from_numpy(np.stack(deps).astype(np.float32)))).numpy()
        o = 0
        for i, ks in info_rows:
            n = len(ks); pb = pbs[o:o + n]; o += n
            ks_arr = np.array(ks, np.int64)
            P = np.stack([((ks_arr >> 20) & 1023) - 512, ((ks_arr >> 10) & 1023) - 512, (ks_arr & 1023) - 512], 1).astype(float)
            dest = _key(np.rint(P[:, None, :] + D[None]))
            Bd = self.Bsa[i]; Nd = self.Nsa[i]; Nc = self.Ncell[i]
            nopen = np.zeros(n)
            for c in range(n):
                kc = ks[c] * 8; cnt = 0
                for a in range(self.na):
                    if pb[c, a] < 0.5 and Nd.get(kc + a, 0) == 0 and Bd.get(kc + a, 0) == 0 and Nc.get(int(dest[c, a]), 0) == 0:
                        cnt += 1
                nopen[c] = cnt
            cand = np.where(nopen >= 1)[0]
            if len(cand) == 0:
                continue
            cells = self.cells[i]
            G = np.array([cells[ks[c]][3] for c in cand]); bl = np.array([cells[ks[c]][0] for c in cand], float)
            if len(cand) > 1 and G.std() > 1e-9:
                z = (G - G.mean()) / G.std()
            else:
                z = np.zeros(len(cand))
            Lp = max(1.0, float(self.Lprev[i]))
            tn = self.w_n * np.minimum(nopen[cand] / 3.0, 1.0); tl = -self.w_l * bl / Lp
            U = z + tn + tl
            if self.mode == "randtarget":
                m = int(self.rng.integers(0, len(cand)))
            else:
                m = int(np.argmax(U))
            c = ks[cand[m]]; ce = cells[c]
            sq = self.seqs[i][ce[1]][:ce[2]]; kq = self.kseqs[i][ce[1]][:ce[2]]
            stack = [(self.k0, -1)]; pos = {self.k0: 0}
            for a_, k_ in zip(sq, kq):
                if k_ in pos:
                    q = pos[k_]
                    for kx, _a in stack[q + 1:]:
                        pos.pop(kx, None)
                    del stack[q + 1:]
                else:
                    pos[k_] = len(stack); stack.append((k_, a_))
            route = [(a_, k_) for k_, a_ in stack[1:]]
            rec = dict(att=len(self.seqs[i]), len=len(route), out=None, abort=None, U=(float(z[m]), float(tn[m]), float(tl[m])),
                       Lprev=float(Lp), pool=float(len(cand) / n), ncand=int(len(cand)), ncells=int(n), att_steps=None)
            self.reps[i].append(rec); self.rrec[i] = rec
            if len(route) == 0:
                rec["out"] = "arrived"  # target is the start cell
            else:
                self.route[i] = route; self.rj[i] = 0; self.rmode[i] = 1

    def _phys(self, off):
        start = 0 if self.size < CAP else self.ptr
        return (start + off) % CAP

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
        self.log["checkpoints"].append(dict(step=s, bump_auc=auc, prog_r2=r2, bump_rate=br))
        self._write()

    def _write(self):
        if not self.logp:
            return
        out = dict(self.log); out["D"] = self.D.round(3).tolist(); out["Dn"] = self.Dn.tolist()
        out["lam_c"] = self.lam_sum / self.lam_n
        fl = self.log["flights"]
        out["flights"] = None
        for ph in ("train", "eval"):
            v = [f[1] for f in fl if f[0] == ph]
            out["visited_%s" % ph] = float(np.mean(v)) if v else None
            out["n_flights_%s" % ph] = len(v)
        out["reanchor_frac"] = self.log["reanch"] / max(1, self.log["moves"])
        out["coll_split_att1"] = self.coll_split; out["c3_mode"] = self.mode
        with open(f"{self.logp}_s{self.seed}.json", "w") as f:
            json.dump(out, f)

    def end_training(self):
        self._write()
        if self._jf is not None:
            self._jf.flush()

    def curriculum(self, stats):
        if self.steps < 50_000:
            w = [1, 1, 1, 1, .3, .3, .2, .2, .2, .2]
        else:
            w = [0.3 + (1 - stats[l][1]) if stats[l][0] >= 8 else 1.0 for l in range(1, 11)]
        if self.curr_max > 0:
            w = list(w)
            for l in range(self.curr_max, 10):
                w[l] = 0
        return w


def make_agent(obs_dim, n_actions, seed):
    return LWM(obs_dim, n_actions, seed)

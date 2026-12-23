# FINAL CANDIDATE (copied unchanged from workspace/r3/c1/agent.py). The only addition is the next block, which pins
# the final configuration (OCC_ON=1 OCC_MARK=0 OCC_BONUS=1, OCC_SHUF=0, C3_MODE=main) so no shell env is needed.
import os as _os
for _k, _v in (("OCC_ON", "1"), ("OCC_MARK", "0"), ("OCC_BONUS", "1"), ("OCC_SHUF", "0"), ("C3_MODE", "main")):
    _os.environ[_k] = _v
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

CAP = 200_000
OCAP = 200_000   # R3/C1: occupancy-model train buffer
OHOLD = 8_000    # held-out ring (whole flights, flight counter % 10 == 9)
KS = np.arange(1, 9)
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
        self.nextck = 0
        # ---- R3/C1 occupancy model O (all behind OCC_ON; built AFTER the existing nets, numpy RNG only)
        self.occ = os.environ.get("OCC_ON", "0") == "1"
        if self.occ:
            self.o_mark = os.environ.get("OCC_MARK", "1") == "1"
            self.o_bonus = os.environ.get("OCC_BONUS", "1") == "1"
            self.o_shuf = os.environ.get("OCC_SHUF", "0") == "1"
            self.w_seen = float(os.environ.get("OCC_WSEEN", "0.5")); self.beta_v = float(os.environ.get("OCC_BETAV", "1.0"))
            self.w_u = float(os.environ.get("OCC_WU", "1.0")); self.tau = float(os.environ.get("OCC_TAU", "0.8"))
            self.olog_p = os.environ.get("OCC_LOG")
            self.O = nn.Sequential(nn.Linear(150, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 96))
            self.oopt = torch.optim.Adam(self.O.parameters(), lr=1e-3)
            self.orng = np.random.default_rng(seed + 777)
            self.od = np.zeros((OCAP, 150), np.float16); self.oy = np.zeros((OCAP, 96), np.int8)
            self.optr = 0; self.osize = 0
            self.hd = np.zeros((OHOLD, 150), np.float16); self.hy = np.zeros((OHOLD, 96), np.int8)
            self.hptr = 0; self.hsize = 0
            self.gate_open = False; self.valve_ok = True; self.gval = None; self.fctr = 0
            self.win = []  # last resolved marks (1 = contradicted)
            self.ohe = None
            self.nesteps = 0; self.next_ecp = 25_000; self.n_eflights = 0
            self.olog = dict(ckpts=[], gate_steps={"train": [0, 0], "eval": [0, 0]}, marks={"train": [0, 0], "eval": [0, 0]},
                             mflights={"train": 0, "eval": 0}, incons=0, flights_emitted=0, rows_train=0, rows_held=0,
                             gate_trace=[], resolved=[0, 0])
            self.conf = np.zeros((2, 2, 8), np.int64)  # [phase(train,eval)][conf,contra][k]
            self.conf_gate = np.zeros((2, 2), np.int64)  # [gate][conf,contra]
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
        if self.occ:
            self.VIS = [set() for _ in range(N)]; self.BLK = [set() for _ in range(N)]
            self.SEEN = [dict() for _ in range(N)]; self.PROC = [set() for _ in range(N)]; self.RES = [set() for _ in range(N)]
            self.attc = [[] for _ in range(N)]; self.oldc = [[] for _ in range(N)]
            self.fid = np.zeros(N, np.int64); self.fsteps = np.zeros(N, np.int64); self.nmarks = np.zeros(N, np.int64)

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
                self.d0[i] = obs[i, 153] * 32  # start goal distance: logging-only proxy for level (never used for decisions)
                if self.occ:
                    self.VIS[i] = {k}; self.BLK[i] = set(); self.SEEN[i] = {}; self.PROC[i] = set(); self.RES[i] = set()
                    self.attc[i] = [k]; self.oldc[i] = []; self.fid[i] = self.fctr; self.fctr += 1
                    self.fsteps[i] = 0; self.nmarks[i] = 0
            else:
                self.seqs[i].append([]); self.kseqs[i].append([])
                if self.occ:
                    self.attc[i] = []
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
        K = None
        if self.occ:
            K = self._occ_K(obs, act_rows)
            gs = self.olog["gate_steps"][self.phase]; gs[int(self.gate_open)] += len(act_rows)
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
        NCp = NC
        seen_ok = False
        if self.occ:
            seen_ok = self.gate_open and self.valve_ok and self.o_mark
            if seen_ok:
                ind = np.zeros((N, self.na))
                for i in act_rows:
                    sd = self.SEEN[i]
                    ind[i] = [1.0 if int(k) in sd else 0.0 for k in nk[i]]
                NCp = NC + self.w_seen * ind
        if self.form == "sqrt":
            pen_c = 1 - 1 / np.sqrt(1 + NCp); pen_s = 1 - 1 / np.sqrt(1 + NS)
        else:
            pen_c = np.log1p(NCp); pen_s = np.log1p(NS)
        Nmax = NC.max(1, keepdims=True)
        S = (1 - pb2) * pg - lam * pb2 * (1 + self.beta * np.log1p(Nmax)) - 0.02 - self.beta * pen_c - self.beta2 * pen_s
        if self.occ and self.gate_open and self.o_bonus:
            S = S + self.beta_v * self._occ_V(K, act_rows, D, seen_ok)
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
        if self.occ:
            self._occ_mark(K, act_rows, key, D)   # after scoring: marks from THIS cell never price this cell's own lines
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
        idx = np.where(ok)[0]
        if not self._keys_printed2:
            self._keys_printed2 = True
            print("INFO KEYS (observe):", sorted(info.keys()), flush=True)
        self.steps_att[act] += 1
        if self.occ:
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
        if self.occ:
            for i in np.where(term & act)[0]:
                self._occ_emit(i, bool(info["flight_done"][i]))
            for i in np.where(info["flight_done"] & act)[0]:
                self.log["flights"].append((self.phase, len(self.Ncell[i]), int(self.fsteps[i]), bool(info["reached"][i]),
                                            len(self.seqs[i]), int(self.coll1[i]), int(self.collT[i]), float(self.d0[i]), len(self.VIS[i])))
                self.olog["marks"][self.phase][0] += int(self.nmarks[i]); self.olog["mflights"][self.phase] += 1
                if self.phase == "eval":
                    self.n_eflights += 1
                    if self.n_eflights % 200 == 0:
                        self._occ_ckpt(); self._write()
        for i in ([] if self.occ else np.where(info["flight_done"] & act)[0]):
            lv = int(info["level"][i]) if "level" in info else -1
            self.log["flights"].append((self.phase, len(self.Ncell[i]), bool(info["reached"][i]), lv,
                                        len(self.seqs[i]), int(self.coll1[i]), int(self.collT[i]), float(self.d0[i])))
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
                    if self.occ:
                        bk = int(_key(np.rint(self.p[i] + D[aa])))
                        self.BLK[i].add(bk)
                        if bk in self.SEEN[i] and bk not in self.RES[i] and bk not in self.VIS[i]:
                            self._occ_resolve(i, bk, 1)
                    if rep_on:
                        self.rmode[i] = 0; r = self.rrec[i]; r["out"] = "abort_bump"; r["abort"] = int(self.rj[i])
                else:
                    self.p[i] += D[aa]; self.log["moves"] += 1
                    if self.cs[i] < 0.9 and c1[j] < 0.9:
                        self.p[i] = off1[j] - self.offs[i]; self.log["reanch"] += 1
                    nk = int(_key(self.p[i]))
                    if self.occ and nk not in self.VIS[i]:
                        self.VIS[i].add(nk)
                        if nk in self.SEEN[i] and nk not in self.RES[i]:
                            self._occ_resolve(i, nk, 0)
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
                        cd[nk] = [le, len(self.seqs[i]) - 1, len(sq), self.G[i], next_obs[i, :150].astype(np.float16)]
                        if self.occ:
                            self.attc[i].append(nk)
                    elif le < ce[0]:
                        ce[0] = le; ce[1] = len(self.seqs[i]) - 1; ce[2] = len(sq)
                    if rep_on:
                        route = self.route[i]; jj = int(self.rj[i]); r = self.rrec[i]
                        if nk != route[jj][1]:
                            self.rmode[i] = 0; r["out"] = "abort_key"; r["abort"] = jj
                            d = self.Ncell[i]; d[nk] = d.get(nk, 0) + 1
                        else:
                            self.rj[i] = jj + 1
                            if jj + 1 == len(route):
                                self.rmode[i] = 0; r["out"] = "arrived"
                    else:
                        d = self.Ncell[i]; d[nk] = d.get(nk, 0) + 1
        if self.occ and self.phase == "eval":
            self.nesteps += nact
        if self.phase == "train":
            self.steps += nact
            if self.nextck < len(CHECK) and self.steps >= CHECK[self.nextck]:
                self._checkpoint(CHECK[self.nextck]); self.nextck += 1
        self.calls += 1
        if self.calls % self.every == 0 and self.size > 2500:
            self._update()
        if self.occ:
            if self.calls % 8 == 0 and self.osize >= 5000:
                self._occ_train()
            if self.calls % 400 == 0:
                self._occ_gate()
            if self.phase == "eval" and self.nesteps >= self.next_ecp:
                self.next_ecp += 25_000; self._occ_ckpt()
        if self.phase != "train" and self.calls % 2000 == 0:
            self._write()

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
            xd = torch.from_numpy(np.stack(deps).astype(np.float32))
            pbs = torch.sigmoid(self.bump(xd)).numpy()
            cds = torch.sigmoid(self.O(xd)).numpy().reshape(-1, 2, 6, 8)[:, 1] if (self.occ and self.gate_open and self.o_bonus) else None
        o = 0
        for i, ks in info_rows:
            n = len(ks); pb = pbs[o:o + n]; cdi = None if cds is None else cds[o:o + n]; o += n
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
            if cdi is not None:
                U = U + self.w_u * np.minimum(self._occ_u(i, P[cand], cdi[cand], D) / 16.0, 1.0)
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

    # ------------------------------------------------------------------ R3/C1 occupancy model
    def _occ_K(self, obs, act_rows):
        """Longest prefix k with C[a,1..k] >= tau, per row and motor (0 for inactive rows)."""
        N = len(obs); K = np.zeros((N, self.na), np.int64)
        if len(act_rows) == 0:
            return K
        x = obs[:, :150].astype(np.float32)
        if self.o_shuf and len(act_rows) >= 2:
            q = self.orng.permutation(len(act_rows)); x = x.copy()
            x[act_rows[q]] = obs[act_rows[np.roll(q, -1)], :150]   # derangement: one cycle over the active rows
        with torch.no_grad():
            C = torch.sigmoid(self.O(torch.from_numpy(x))).numpy().reshape(N, 2, 6, 8)[:, 1]
        cm = np.minimum.accumulate(C, axis=2)
        K = (cm >= self.tau).sum(2).astype(np.int64)
        m = np.zeros(N, bool); m[act_rows] = True
        K[~m] = 0
        return K

    def _occ_V(self, K, act_rows, D, seen_ok):
        N = len(K); V = np.zeros((N, self.na))
        X = _key(np.rint(self.p[:, None, None, :] + KS[None, None, :, None] * D[None, :, None, :]))
        M = KS[None, None, :] <= K[:, :, None]
        for i in act_rows:
            m = M[i]
            if not m.any():
                continue
            vis = self.VIS[i]; sd = self.SEEN[i] if seen_ok else None
            ai, ki = np.nonzero(m)
            cnt = np.zeros(self.na)
            for a_, x in zip(ai.tolist(), X[i][ai, ki].tolist()):
                if x not in vis and (sd is None or x not in sd):
                    cnt[a_] += 1
            V[i] = cnt / 8.0
        return V

    def _occ_mark(self, K, act_rows, key, D):
        todo = [i for i in act_rows if self.rmode[i] != 1 and int(key[i]) not in self.PROC[i]]
        if not todo:
            return
        t = np.array(todo)
        X = _key(np.rint(self.p[t][:, None, None, :] + KS[None, None, :, None] * D[None, :, None, :]))
        M = KS[None, None, :] <= K[t][:, :, None]
        g = int(self.gate_open); kk = np.broadcast_to(KS, (6, 8))
        mk = self.olog["marks"][self.phase]
        for j, i in enumerate(todo):
            self.PROC[i].add(int(key[i]))
            sd = self.SEEN[i]; n0 = len(sd)
            for x, kx in zip(X[j][M[j]].tolist(), kk[M[j]].tolist()):
                if x not in sd:
                    sd[x] = kx * 2 + g
            nm = len(sd) - n0
            self.nmarks[i] += nm

    def _occ_resolve(self, i, x, contra):
        v = self.SEEN[i][x]; k = v >> 1; g = v & 1
        self.RES[i].add(x)
        ph = 0 if self.phase == "train" else 1
        self.conf[ph, contra, k - 1] += 1; self.conf_gate[g, contra] += 1
        self.win.append(contra)
        if len(self.win) > 2000:
            del self.win[:len(self.win) - 2000]

    def _occ_labels(self, i, keys):
        D = self.D
        ka = np.array(keys, np.int64)
        P = np.stack([((ka >> 20) & 1023) - 512, ((ka >> 10) & 1023) - 512, (ka & 1023) - 512], 1).astype(float)
        X = _key(np.rint(P[:, None, None, :] + KS[None, None, :, None] * D[None, :, None, :]))  # (m,6,8)
        vis = np.fromiter(self.VIS[i], np.int64, len(self.VIS[i])); blk = np.fromiter(self.BLK[i], np.int64, len(self.BLK[i]))
        iv = np.isin(X, vis); ib = np.isin(X, blk) if len(blk) else np.zeros_like(iv)
        both = iv & ib
        self.olog["incons"] += int(both.sum())
        yP = np.where(both, -1, np.where(iv, 1, np.where(ib, 0, -1))).astype(np.int8)
        kb = np.where(ib.any(2), ib.argmax(2), 99)                      # 0-based index of first blocked k
        pre = np.arange(8)[None, None, :]
        allv = np.logical_and.accumulate(iv, axis=2)
        yC = np.where(pre >= kb[:, :, None], 0, np.where(allv, 1, -1)).astype(np.int8)
        return np.concatenate([yP.reshape(len(ka), 48), yC.reshape(len(ka), 48)], 1)

    def _occ_emit(self, i, final):
        new = self.attc[i]; sel = []
        if len(new):
            sel = list(new) if len(new) <= 400 else [new[j] for j in self.orng.choice(len(new), 400, replace=False)]
        old_sel = []
        if final:
            old = self.oldc[i]
            if len(old):
                old_sel = list(old) if len(old) <= 300 else [old[j] for j in self.orng.choice(len(old), 300, replace=False)]
        else:
            self.oldc[i] = self.oldc[i] + list(new)
        self.attc[i] = []
        keys = sel + old_sel
        if not keys:
            return
        y = self._occ_labels(i, keys)
        keep = (y >= 0).any(1)
        if not keep.any():
            return
        cd = self.cells[i]
        dep = np.stack([cd[k][4] for k, kp in zip(keys, keep) if kp])
        y = y[keep]
        held = (self.fid[i] % 10 == 9)
        if held:
            self._ring_add(self.hd, self.hy, "hptr", "hsize", OHOLD, dep, y); self.olog["rows_held"] += len(y)
        else:
            self._ring_add(self.od, self.oy, "optr", "osize", OCAP, dep, y); self.olog["rows_train"] += len(y)
        if final:
            self.olog["flights_emitted"] += 1

    def _ring_add(self, bd, by, pn, sn, cap, dep, y):
        n = len(y); ptr = getattr(self, pn)
        w = (ptr + np.arange(n)) % cap
        bd[w] = dep; by[w] = y
        setattr(self, pn, (ptr + n) % cap); setattr(self, sn, min(cap, getattr(self, sn) + n))

    def _occ_train(self):
        for _ in range(2):
            ix = self.orng.integers(0, self.osize, 1024)
            x = torch.from_numpy(self.od[ix].astype(np.float32)); y = torch.from_numpy(self.oy[ix].astype(np.int64))
            m = (y >= 0).float()
            lg = self.O(x)
            bce = nn.functional.binary_cross_entropy_with_logits(lg, y.clamp(min=0).float(), reduction="none")
            loss = (m * bce).sum() / max(1.0, float(m.sum()))
            self.oopt.zero_grad(); loss.backward(); self.oopt.step()

    @staticmethod
    def _auc(sc, yb):
        npos = int(yb.sum()); nneg = len(yb) - npos
        if npos < 50 or nneg < 50:
            return None
        return float((rankdata(sc)[yb].sum() - npos * (npos + 1) / 2) / (npos * nneg))

    def _occ_quality(self):
        """held-out AUC/BCE/counts per head per k: res[h][k-1] = (auc, bce, npos, nneg)."""
        if self.hsize < 200:
            return None
        with torch.no_grad():
            lg = self.O(torch.from_numpy(self.hd[:self.hsize].astype(np.float32))).numpy()
        y = self.hy[:self.hsize]; res = []
        for h in range(2):
            row = []
            for k in range(8):
                cols = [h * 48 + a * 8 + k for a in range(6)]
                Y = y[:, cols].ravel(); L = lg[:, cols].ravel(); m = Y >= 0
                Yb = Y[m] == 1; Lm = L[m]
                npos = int(Yb.sum()); nneg = int(m.sum()) - npos
                bce = float(np.mean(np.maximum(Lm, 0) - Lm * Yb + np.log1p(np.exp(-np.abs(Lm))))) if m.any() else None
                row.append((self._auc(Lm, Yb) if m.any() else None, bce, npos, nneg))
            res.append(row)
        return res

    def _occ_gate(self):
        q = self._occ_quality()
        if q is None:
            return
        a = [q[1][k - 1][0] for k in (1, 2, 4, 8) if q[1][k - 1][0] is not None]
        if len(a) >= 2:
            g = float(np.mean(a)); self.gval = g
            if self.gate_open and g < 0.80:
                self.gate_open = False
            elif (not self.gate_open) and g >= 0.85:
                self.gate_open = True
        if len(self.win) >= 500:
            self.valve_ok = (sum(self.win) / len(self.win)) <= 0.15
        if self.calls % 4000 == 0:
            self.olog["gate_trace"].append((self.phase, self.steps, self.gval, self.gate_open, self.valve_ok))

    def _occ_ckpt(self, s=None):
        q = self._occ_quality()
        ytr = self.oy[:self.osize]
        cnt = [[(int((ytr[:, h * 48 + np.arange(6) * 8 + k] == 1).sum()), int((ytr[:, h * 48 + np.arange(6) * 8 + k] == 0).sum()))
                for k in range(8)] for h in range(2)] if self.osize else None
        self.olog["ckpts"].append(dict(phase=self.phase, step=(s if s is not None else self.nesteps), q=q, train_label_counts=cnt,
                                       gate=self.gval, gate_open=self.gate_open, valve_ok=self.valve_ok,
                                       contra_frac=(sum(self.win) / len(self.win) if self.win else None), nwin=len(self.win),
                                       osize=self.osize, hsize=self.hsize))
        self._write()

    def _occ_u(self, i, Pc, Cc, D):
        """u(c) = number of (a,k<=K_a) cells not visited (and not SEEN if marking) for candidate cells (m,3)/(m,6,8)."""
        cm = np.minimum.accumulate(Cc, axis=2); Kc = (cm >= self.tau).sum(2)
        X = _key(np.rint(Pc[:, None, None, :] + KS[None, None, :, None] * D[None, :, None, :]))
        M = KS[None, None, :] <= Kc[:, :, None]
        vis = np.fromiter(self.VIS[i], np.int64, len(self.VIS[i]))
        bad = np.isin(X, vis)
        if self.o_mark and self.valve_ok:
            sd = self.SEEN[i]
            sk = np.fromiter(sd.keys(), np.int64, len(sd))
            bad |= np.isin(X, sk)
        return (M & ~bad).sum((1, 2)).astype(float)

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
        if self.occ:
            self._occ_ckpt(s)
        self._write()

    def _write(self):
        if not (self.logp or (self.occ and self.olog_p)):
            return
        out = dict(self.log); out["D"] = self.D.round(3).tolist(); out["Dn"] = self.Dn.tolist()
        out["lam_c"] = self.lam_sum / self.lam_n
        fl = self.log["flights"]
        out["flights"] = None if not self.occ else fl
        if self.occ:
            ol = dict(self.olog); ol["conf"] = self.conf.tolist(); ol["conf_gate"] = self.conf_gate.tolist()
            ol["gate_open"] = self.gate_open; ol["valve_ok"] = self.valve_ok; ol["fctr"] = self.fctr
            ol["osize"] = self.osize; ol["hsize"] = self.hsize
            out["occ"] = ol
        for ph in ("train", "eval"):
            v = [f[1] for f in fl if f[0] == ph]
            out["visited_%s" % ph] = float(np.mean(v)) if v else None
            out["n_flights_%s" % ph] = len(v)
        out["reanchor_frac"] = self.log["reanch"] / max(1, self.log["moves"])
        out["coll_split_att1"] = self.coll_split; out["c3_mode"] = self.mode
        lp = self.olog_p if self.occ and self.olog_p else self.logp
        with open(f"{lp}_s{self.seed}.json", "w") as f:
            json.dump(out, f)

    def end_training(self):
        self._write()

    def curriculum(self, stats):
        if self.steps < 50_000:
            return [1, 1, 1, 1, .3, .3, .2, .2, .2, .2]
        return [0.3 + (1 - stats[l][1]) if stats[l][0] >= 8 else 1.0 for l in range(1, 11)]


def make_agent(obs_dim, n_actions, seed):
    return LWM(obs_dim, n_actions, seed)

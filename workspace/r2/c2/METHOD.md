# R2 / C2 METHOD: B0 + multi-scale region counts + outcome-trained escape value E

Track: learned novelty and escape value. Base B0 = r1/c1 `lwm_dfs.py` + collision-pricing fix.
Worker implements `workspace/r2/c2/agent.py` (copy `r1/c1/lwm_dfs.py`, then modify). If C1's B0 file exists at
`workspace/r2/c1/` when the worker starts, diff against it and keep the B0 part identical; otherwise implement B0 as in sec. 1.
Env flags: `C2_SCALES` (`1` = cell only, `123` = three scales), `C2_E` (0/1), `C2_SHUF` (0/1, ablation), `C2_ETA`, `C2_LOG`.
Defaults must reproduce the run settings in sec. 8 (no env var needed for MAIN), as c1's beta/form flags did not.

## 0. Hypothesis and logic

c1 solves L1-L6 and most of L7 but its search is a cell-level depth-first search. Cell counts treat each voxel of an
open pocket as new, so the drone sweeps a whole pocket (volume grows as r^3) before the penalty pushes it out. Time
runs out first (L10 flights use 1659 steps against an oracle 128; 212-316 cells per flight). Two learned changes:

(i) **Multi-scale novelty.** The penalty also counts visits to the coarse region (key//2, key//3). Once a 2x2x2 or 3x3x3
block has been visited a few times, every action that stays inside it is penalised more than one that crosses its edge.
This is a count-based novelty signal on the drone's own dead-reckoned trail. No new learned parameters.

(ii) **Learned escape value E.** A tiny MLP learns, from the drone's own hindsight outcomes, how many new cells and how
much goal-distance improvement follow a move whose next cell has given memory features. When a region is exhausted,
E has learned that moves into high-count, long-stagnant situations pay little, and that moves to fresh cells pay more,
even when they are away from the goal. Nothing says which way "away" is. Both parts need no value function over the
full state: E sees 12 memory scalars, none of them tied to a wiring.

Predicted effect on B0 (to be compared with C1's B0 where available): L8 >= 0.70, L9 >= 0.30, cells per flight
-30% at L8-L9, collisions not higher than B0.

## 1. B0 (the base, identical to C1's) and the pricing fix

c1 `lwm_dfs.py` unchanged in everything else: M_bump 150-128-128-6 (BCE on the taken head, Adam 1e-3), M_prog 4-32-6
(MSE on non-bump steps, Adam 3e-3), learned D (running mean of compass-offset change per action), learned lam_c,
dead-reckoned position p with re-anchoring on the compass, persistent B_sa/N_sa/N_cell memory (reset per flight, kept
across the 3 attempts), Gumbel-softmax action sampling with T from 1.0 to 0.1 over 60k steps, 3000 random warm-up steps,
batch 2048, 2 Adam steps every 8 batched steps, curriculum identical to c1. Defaults `beta = 2`, `form = log`,
`beta2 = 0.3*beta`. Make these the defaults (c1 needed env vars).

Score in c1: `S(a) = (1-pb')*pg - lam*pb' - 0.02 - beta*log1p(Ncell(next)) - beta2*log1p(Nsa)`.

**Fix** (cause: the bump cost was fixed while the visit penalty is unbounded, so in saturated regions blocked actions won):

```
P(a)   = beta * sum_s w_s * log1p(N_s[region_s(next_cell(a))])          # P(a) is the whole novelty penalty
Pmax   = max_a P(a)                                                      # over all 6 candidates, per row
S(a)   = (1-pb')*pg - lam*pb'*(1 + Pmax) - 0.02 - P(a) - beta2*log1p(Nsa(a)) + (1-pb')*eta_eff*E(a)
```
With only scale 1 (w=(1,)) `Pmax = beta*log1p(Nmax)`, which is the directive's B0 formula. For a blocked action, `next_cell` is the
current cell (the drone does not move), exactly as c1 does it (`nk = where(pb' < .5, next, current)`). Since a blocked
action then pays `lam*(1+Pmax) > Pmax`, it can never out-score a free action whose penalty is at most Pmax.
The B_sa override (`pb' = 1` when this (cell, action) bumped before in this flight) stays (episodic memory).
The new term `(1-pb')*eta_eff*E(a)` is gated by (1-pb') so that E cannot reward moves the bump model says are blocked.

## 2. Multi-scale counts (component i)

- Dead-reckoned integer cell `r = rint(p) + 512` (c1's lattice quantiser, kept).
- Region at scale s in {1,2,3}: `r_s = floor(r / s)` per axis (integer floor division on each coordinate; do NOT divide
  the packed integer key). Pack `(r_s, s)` into one int64 and keep ONE per-row dict `Nreg` holding all three scales.
- On each successful move into cell r, increment `Nreg` for the three region keys. Bumps do not move, so they do not
  count (as c1). On a new flight, reset; on a new attempt, keep (as c1). The start cell is counted at reset.
- Weights `w = (1, 0.5, 0.25)`, fixed a priori, not tuned. Scale-1 term is exactly c1's, so R1 with `C2_SCALES=1` is B0.
- For the candidate next cell of each of 6 actions, look up 3 counts: 18 dict gets per active row per step.

## 3. Learned escape value E (component ii)

**Per-candidate input (12 floats), all memory scalars, none wiring- or direction-dependent:**

| # | feature | source | scaling |
|---|---|---|---|
| 1-3 | log1p count of next cell's region at scales 1,2,3 | `Nreg` | /ln(100) |
| 4-6 | same three counts for the CURRENT cell's regions (context) | `Nreg` | /ln(100) |
| 7 | steps since the last first-visited cell in this attempt | own counter | log1p(x)/ln(64) |
| 8 | (current goal distance) - (best goal distance so far in this FLIGHT) | compass magnitude obs[153], `min(c,1)*32` | /8 |
| 9 | attempt index (0,1,2) | own bookkeeping from `new_attempt` | /2 |
| 10 | p_b' (predicted bump of this action) | M_bump | as is |
| 11 | prog_hat of this action | M_prog | as is |
| 12 | 1 - p_b' times (next cell is first-visit: Ncell==0) | counts | 0/1 |

(Feature 12 is derived from features already present, kept so the net does not need to learn the zero threshold.)
Directive had 9 features; items 4-6 and 12 are additions. The unscaled baseline distance feature uses only the compass
MAGNITUDE (a scalar), never its direction.

**Model:** `E(f) = MLP 12-32-32-1`, ReLU, shared across the 6 actions (action identity is NOT an input; the features
already describe the candidate). Output = predicted hindsight outcome / H.

**Hindsight target** for the action `a_t` actually taken at step t, with H = 32:
```
y_t = (1/H) * [ sum_{u=t}^{t+H-1} newcell_u  +  kappa * max(0, best_dist_before_t - min_{u in t..t+H-1} dist_u) ]
```
`newcell_u` = 1 if the move at u entered a cell with `Ncell == 0` (first visit in this flight), `kappa = 1`
(one voxel of distance improvement counts as one new cell). Both terms are in cells, then divided by H.
Window cut at attempt end or flight end: discard windows that are not full (never pad), so there is no
end-of-flight bias.
**Implementation:** per-row ring buffers (N, H) of `feat_taken(12)`, `newcell`, `dist`, plus a per-row step counter reset
on new attempt. After each batched step, for every row whose counter >= H, emit one sample (features at the OLDEST buffer
entry, target from the buffer) into a replay (capacity 100k, float32). Fully vectorised; no per-row python.

**Training:** every 8 batched steps, 2 Adam steps (lr 1e-3, batch 1024, MSE, no weight decay) once replay > 5000.
Newest 3000 samples held out (not trained on); every 50 updates compute held-out R^2 of E.

**Use in the score.** `eta_eff = eta * clip(R2_heldout / 0.20, 0, 1)` with `eta = 1.5` (in units of y/H, i.e. 0.047 per cell).
The gate is data-driven (E contributes only as far as it has predictive skill). `E(a)` is computed for all six candidates
by one batched forward on `(N*6, 12)` per step.

**Off-policy caveat to disclose.** E is trained on features of the action actually taken, evaluated for all six at
act time. The outcome is on-policy (depends on the DFS itself), so E is a value of states under the current policy, not
a causal effect. It is fitted continually (also in eval, since `observe()` runs in eval), so it tracks policy changes.

## 4. How retries and continual learning are used

- Counts, B_sa and N_sa persist across the 3 attempts of a flight (c1 behaviour). The attempt index and steps-since-new-cell
  features let E learn that after a time-out the best move is different (e.g. "leave the exhausted region") without a rule.
- Every learned part trains online in train AND eval (`observe()` is called in both): M_bump, M_prog, D, lam_c, E.
- No test-time lookup of any kind beyond obs/reward/info.
- Curriculum: c1's, unchanged (`agent.curriculum`), so effects are attributable to novelty/E, not to curriculum.

## 5. Pseudocode

```
act(obs, info):                                   # N rows
  reset rows on new_flight (Nreg,Ncell,Nsa,Bsa,best_dist,since_new) / new_attempt (p, since_new, ring counter)
  if warm-up: return random
  pb, pg = M_bump(depth), M_prog(compass)
  nxt = rint(p + D) where pb' < .5 else current cell          # c1 line, kept
  cnt[N,6,3]  = lookups Nreg[(floor(nxt/s), s)] ; cur[N,3] = lookups at current cell
  P = beta * sum_s w_s log1p(cnt)           ; Pmax = P.max(1)
  f = assemble12(cnt, cur, since_new, dist-best, attempt, pb', pg, firstvisit)   # (N,6,12)
  fE = shuffle_rows(f) if C2_SHUF else f                       # ablation only
  E = net_E(fE)                                               # (N,6)
  S = (1-pb')*pg - lam*pb'*(1+Pmax) - .02 - P - beta2*log1p(Nsa) + (1-pb')*eta_eff*E
  a = argmax(S/T + Gumbel)
  remember f[a] for the ring buffer; Nsa[(key,a)] += 1

observe(...):                                       # as c1, plus
  update Nreg and newcell flag on a successful move; bump -> Bsa
  push (f_taken, newcell, dist) into ring; emit hindsight samples for rows with a full window
  every 8 calls: 2 steps M_bump/M_prog (c1), 2 steps E; every 50th update: held-out R^2 of E
  log per flight: cells visited, steps, success, max_regress_dist, max_regress_axis (sec. 7)
```

## 6. Hyper-parameters (all fixed before any run unless marked "smoke")

| name | value | note |
|---|---|---|
| beta, beta2, form | 2, 0.6, log | c1 |
| scales, w | 1,2,3; 1, .5, .25 | a priori, not tuned |
| H, kappa | 32, 1 | directive; not tuned |
| E net / lr / batch / steps | 12-32-32-1 / 1e-3 / 1024 / 2 every 8 calls | |
| replay E | 100k, held-out newest 3000 | |
| eta | 1.5 | smoke-tuned over {0.75, 1.5, 3} (sec. 8, smokes S2-S3) |
| R^2 gate | 0.20 | |
| warm-up random steps | 3000 | c1 |

## 7. Measurements the worker must produce (same table for all runs)

Per run: overall and per-level Success@3, collisions per flight, attempts, first-attempt success, clean-flight rate
(from the harness table); cells visited per flight (agent-side, eval only; also split successful vs failed flights);
train and eval wall-clock seconds; held-out R^2 of E (per checkpoint 10k, 25k, 50k, 100k, 200k, 300k); fraction of steps
where `eta_eff > 0`.

L10 excursion metrics, computed by the agent from its own dead-reckoned data, per flight:
- `max_regress_dist`: max over time of (compass distance - best compass distance so far in this attempt).
- `max_regress_axis`: max over time of (running minimum of `-p . u0` ... i.e. the retreat from the best point) along the
  learned goal axis `u0 = offs_start / |offs_start|` (in the compass offset space that p lives in; sign check: `-p . u0`
  must increase as the compass distance falls on L1 flights, else flip the sign; report the check).
- "Away or down excursion" = a flight with `max_regress_dist >= 3` or `max_regress_axis >= 3`.
- `descent-needed` is NOT visible to the agent: join agent per-flight logs (eval phase, order of `flight_done`) with
  `records` in the result JSON, which contain `level`, `needs_descent`, `steps`, `success`. Verify the join by matching
  `steps` and `success` of every pair and report the match fraction (must be 100%; if not, report only pooled L10).
- L10: fraction with excursion, success rate with/without excursion, and success/cells split by needs_descent.

Baselines: B0 per-level numbers and cells/flight from `workspace/r2/c1/` if C1 has run B0 by then (read-only); else
use r1 c1 MAIN (`workspace/r1/c1/log_main_s*.json`, `results_main.json`) and state clearly that it is without the pricing fix.

## 8. Experiment plan (at most 3 harness runs, <= 15 min each, plus <= 4 disclosed smokes)

Command (all runs): `python -m harness.run --agent workspace/r2/c2/agent.py --seeds 0 1 2 --budget 300000 --split val --procs 3 --threads 1 --out <json>` with env flags.

**Smokes** (seed 0, <= 60k, `--levels 3 6 9 --n_per_level 4`, never L10; each disclosed with its settings and result):
- S1: C2_SCALES=123 C2_E=1, eta 1.5: plumbing check (no crash, E replay filling, R^2 gate opens, collisions/flight at L6 and L9 not above c1's).
- S2: same, eta 0.75. S3: same, eta 3. Choose eta by L6+L9 mean success at 60k, ties to 1.5. (Margins below 0.02 are noise; keep 1.5.)
- S4: reserved for a bug fix. Do not use any smoke for anything but eta and bug checks.

**Runs** (R2 first, then R1 and R3 in parallel with each other if the machine is idle: 6 procs on 12 cores; otherwise sequential).

| run | flags | what it isolates |
|---|---|---|
| R1 | C2_SCALES=123 C2_E=0 | multi-scale counts on B0 |
| R2 = MAIN | C2_SCALES=123 C2_E=1 | counts + learned escape value |
| R3 | C2_SCALES=123 C2_E=1 C2_SHUF=1 | E's inputs shuffled across rows at inference (same net, same marginals, same trained weights, no alignment between row and prediction): control for "learned vs noise" |

R3 trains E on real (aligned) data, so its held-out R^2 gate is valid and E carries the same gain and variance as in MAIN;
only the row-to-prediction link is broken. (Shuffle: random permutation of rows applied to the (N,6,12) block
independently each step, with a fixed generator seed.)

Expected compute: c1 took 77 s train + 210 s eval per seed. Three scales plus E should be about 1.4-1.6x of that in
python-loop cost (dict gets triple; E forward on 1536x12 is negligible), so about 4-7 min per run. Memory is modest
(per-row dicts; counts of three scales).

### Pre-declared thresholds (val, 3 seeds pooled; n = 160 flights/level/seed)

B0 reference = C1's B0 if available (else r1 c1 MAIN: L8 .498, L9 .102, overall .745, 16.2 coll/flight).
- **SUPPORTED** (full): MAIN L8 >= 0.70 AND L9 >= 0.30 AND cells/flight at L8-L9 reduced >= 30% vs B0 AND
  (R2 - R3) >= 0.05 mean over L8-L9 AND collisions/flight <= B0's.
- **Multi-scale part supported:** R1 L8 >= B0 + 0.08 or R1 cells at L8-L9 reduced >= 15%.
- **E part supported:** (R2 - R1) >= 0.05 mean over L8-L9 AND (R2 - R3) >= 0.05.
- **REFUTED** (any): MAIN L8 < 0.55 and L9 < 0.15 (no usable improvement from this lever); or (R2 - R1) < 0.02 and
  (R2 - R3) < 0.02 on L8-L9 (E adds nothing beyond counts; the "learned" content is not used); or MAIN collisions per
  flight > 1.2x B0's (pricing fix broken by E); or MAIN overall < B0 - 0.03.
- **L10 hypothesis (secondary):** the fraction of L10 flights with a >= 3 cell away/down excursion is higher in MAIN than in R1
  by >= 0.10; success at L10 with excursion > without. Not decisive for the bar (bar: L10 >= 0.65; I expect MAIN L10 < 0.15, prob. that MAIN alone meets the bar < 5%).
- All differences with seed-level spread (3 seeds, sd ~0.004 overall in r1, larger at L8-L9, report per-seed values).
  Report 2-sample effects with a bootstrap over (seed, canopy) at L8 and L9, not asserting significance below 0.03.

## 9. Which component is most likely canopy-species-specific (OOD: tilted fronds, diagonal twigs, irregular gaps)

1. **The fixed region scales (2, 3) and weights** are axis-aligned lattice priors tuned by a-priori assumption to the
   standard canopy's pocket size. Diagonal twigs and tilted fronds make gaps non-axis-aligned, so cubic regions can straddle
   a wall and mislead (a visited block on one side of a frond counts against the other side). Highest OOD risk of this track.
2. **E's learned outcome** (what a high-count state pays) is fitted on the standard species' statistics (square holes, flat
   layers). It adapts online in eval, so the risk is damped. If the shuffle control (R3) shows E helps, an OOD test of E
   would be informative; a bump model retrained online also helps.
3. M_bump on depth rays may be species-specific (not from this track; shared with all B0 agents).
Everything in E's features is count-based, not geometric, so it should transfer better than a depth-based value.

## 10. MAJOR-RULE compliance table

| component | what it does | learned from own experience? | hand-coded direction / geometry? |
|---|---|---|---|
| M_bump, M_prog, D, lam_c | unchanged c1 (sec. 1) | yes | no |
| dead-reckoned p, `rint` key | position from learned D | learned D; `rint` quantiser = lattice prior (declared) | no axes named |
| `floor(r/s)` regions, s in {1,2,3}, w fixed | coarser count keys | counts are own visits | **declared prior**: axis-aligned grid on the learned-D lattice, scales chosen a priori. Not a direction, not a map of obstacles |
| Nreg / Ncell / Nsa / Bsa | episodic counts | yes | no |
| Pmax pricing | blocked-action cost scales with penalty | lam_c learned, formula is a sum of learned/memory terms | no |
| E (12-32-32-1) | hindsight outcome regression | yes: SGD on own replay | no; inputs are memory scalars, compass MAGNITUDE only |
| E-gate (R^2/0.2), eta=1.5 | scales E by its own skill | data-driven gate, eta is a hyper-parameter | no |
| argmax of S + Gumbel | action choice | learned and memory terms only | no if-then on depth/compass; no map/A*/BFS |
| excursion metric | measurement only, never feeds the policy | - | - |
| curriculum | c1's, from own success rates | yes | no |
Flags for the auditor, highest risk first: (1) `floor(r/s)` regions and `rint` are lattice priors; (2) B_sa -> p_b'=1 override
(episodic, unchanged from c1); (3) constants H, kappa, w, eta, gate, warm-up. None of them inspects a ray index, an action
index, or a compass direction, and none looks anything up outside obs/reward/info.

## 11. Worker brief (short)

1. Copy `workspace/r1/c1/lwm_dfs.py` to `workspace/r2/c2/agent.py`; make beta=2, log form default; add the pricing fix, `Nreg` (3 scales), E, ring-buffer hindsight, flags, per-flight logs (cells, steps, success, max_regress_dist, max_regress_axis) and E R^2 checkpoints. Keep action code vectorised except the dict lookups.
2. Do NOT touch harness/, caches, `canopy_secret`; val only; budget 300k; `--procs 3 --threads 1`; no L10 in smokes.
3. Run S1-S3 (and S4 only for a bug), pick eta, then run R2, R1, R3. Save json/logs under `workspace/r2/c2/`.
4. Write `RESULTS.md`: the table of sec. 7 for each run, B0 reference, threshold verdicts (sec. 8), deviations, disclosed smokes, timings, and the compliance table (sec. 10) updated to what was actually implemented.
5. Report honestly if a threshold fails. Never tune on L10 or on any result of R1-R3.

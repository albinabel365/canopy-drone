# R2 / C1 METHOD: B0 collision-priced LWM-DFS + vision-deep hindsight progress model Q_H

Base file: workspace/r1/c1/lwm_dfs.py (242 lines). New file: workspace/r2/c1/lwm_b0.py (+ agent.py that re-exports make_agent).
Variants are selected by env vars only (one code path, no forks):
`LWM_QH=0|1` (Q_H off/on), `LWM_QH_NODEPTH=1` (Q_H sees compass only; depth input zeroed), `LWM_LOG=<prefix>`.
Everything else is inherited from r1 MAIN: beta=2, form=log, 3k random warm-up, T 1.0->0.1 over 60k steps, M_bump 150-128-128-6,
M_prog 4-32-6, learned displacement table D, dead reckoning + re-anchor, counts reset per flight and kept across the 3 attempts,
replay 200k, batch 2048, 2 Adam steps per update, update every 8 act-calls, learning continues in eval, the same curriculum.

## 0. Hypotheses
- (a) B0: the L7-L10 collisions are a SCORING-RULE defect (bump cost fixed ~1, search penalty unbounded). Pricing a predicted bump
  at lam_c*(1+beta*log1p(Nmax)) cuts collisions/flight 16.2 -> <=4 with Success@3 not lower.
- (b) QH: the search-volume wall exists because vision is used 1 voxel deep. A multi-step hindsight progress model fitted to the
  drone's own flights, with the depth image as input, steers toward visible openings, cuts cells visited per flight, and lifts L8 0.50 -> >=0.65 and L9 0.10 -> >=0.25 (directive targets 0.70/0.30 are the stretch; the pre-declared test uses 0.65/0.25).

## 1. Step 1: B0 score (shared with C2/C3; path of lwm_b0.py goes into RESULTS.md as soon as smoke S1 passes)
For each row and each of 6 actions a (everything as in r1 except the items marked NEW):
```
pb'(a)    = 1 if B_sa[(cell,a)]>0 else sigmoid(M_bump(depth))[a]          # unchanged B_sa override (flagged for auditor, kept)
next(a)   = cell if pb'(a)>=0.5 else round(p + D[a])                      # unchanged
Nmax      = max( N_cell[cell], max_a N_cell[next(a)] )                    # NEW (includes the current cell, see below)
S(a) = (1-pb')*P(a) - lam_c*pb'*(1 + beta*log1p(Nmax)) - 0.02            # NEW bump price
       - beta*log1p(N_cell[next(a)]) - 0.3*beta*log1p(N_sa(cell,a))       # unchanged
P(a) = prog_hat(a)                                          (B0, run R1)
P(a) = alpha_eff*QH_hat(a)/H + (1-alpha_eff)*prog_hat(a)    (B0+QH, runs R2/R3)
```
Why Nmax includes the current cell (a disclosed deviation from "max over the 6 candidate next cells"): a predicted-blocked action maps to N_cell[cell], and the try-count
term is bounded by 0.3*beta*log1p(N_cell[cell]). Including the current cell makes the guarantee exact: a predicted-blocked move pays at least
lam_c*(1+beta*log1p(Nmax)) while no free move pays more than (beta + 0.3*beta)*log1p(Nmax) + 0.02 in penalties, so with lam_c ~ 1 and beta = 2 the free move wins whenever
its progress term is not hugely worse. (Strictly: blocked costs ~1+2L, most-visited free move costs 2L + 0.6L' with L' <= L; the margin 1 - 0.6L' can go
negative for large counts. Therefore the worker also unit-checks, on random count vectors, the fraction of cases where a pb'=1 action out-scores a free action; report it. If it is >0 for N>50 the
fallback, declared now, is to price the bump at lam_c*(1+1.3*beta*log1p(Nmax)); this is a one-line change and is NOT a tuning knob, it is the algebraic bound.)
Nmax is a direction-free count, not geometry.
Residual collision sources B0 cannot remove: (i) true false negatives of M_bump (pb'<0.5 yet blocked), (ii) first visit to an unexplored (cell,a) with pb' between 0.2 and 0.5,
(iii) dead-reckoning key mismatch so the B_sa lookup misses. The agent LOGS this split (section 6) so the claim is measured, not assumed.

## 2. Step 2: hindsight multi-step progress model Q_H
Input x = [depth150, compass4] (obs[0:154]: 150 depth + 3 unit vector + distance; the directive wrote 155, but the 155th obs dim is the bump flag and is NOT an input here).
Net 154 -> 128 -> 128 -> 6 (ReLU); head a = standardized hindsight value of taking motor a now. Plain MLP: no ray grouping, no face structure, no named directions.
Everything the net needs (which depth cell lines up with which compass component and which motor) must be discovered by SGD.

Per-step bookkeeping from signals the agent already receives (reward, info["collided"], info["reached"]):
```
q_s = (r_s + 0.02) - 5*reached_s     if not collided_s     # = metres of goal progress in step s
q_s = 0                              if collided_s
v_s = q_s - c*collided_s,   c = 1.0                         # c = the env collision price, declared a priori, not tuned
```
Target for the transition (obs_t, a_t), H = 24:
`y_t = max_{k=1..H}  sum_{s=t}^{t+k-1} v_s`, truncated at the attempt end (flight_done or attempt_failed), so k <= remaining steps.
This is the directive's max_k(dist_t - dist_{t+k}) - c*bumps, built from the reward's progress component (which telescopes to the same distance difference), so the compass
distance clip at 32 never corrupts the label. If smoke S1/S2 shows r_s+0.02 on non-bump steps is not a clean progress signal (e.g. extra reward terms), fall back to the compass:
dist = obs[153]*32 only where obs[153] < 0.9, otherwise drop the label.
Masking: train only on rows whose FIRST step was not a bump. This matches the score, which multiplies P by (1-pb'), and matches how M_prog is fitted.
Terminal step (flight_done / attempt_failed / reached): its (obs, a, r, collided) are valid; its next_obs belongs to a new episode and is never used as a successor.
Truncation caveat (disclosed): labels near a timeout see a shorter window and are biased low.

Ring buffer (vectorised, per row, length H): entry = (depth fp16[150], compass[4], a, v, first_step_bump). On every observe() append the step of each active row; when a row's buffer holds
H entries emit the label of its OLDEST entry (steps t..t+H-1 all available) and pop it; on a terminal event flush every remaining entry with its truncated window and clear the buffer.
Emitted (x, a, y, mask) go into a separate 200k replay (fp16 depth) with a 5k newest-labelled hold-out, exactly like r1's bump/prog replay.
The one-step M_bump/M_prog data path is unchanged, so R1 reproduces r1 plus the B0 fix and nothing else.

Loss and update: standardise y with a running std s (EMA, floor 0.05); loss = MSE on the taken head over masked rows of a 2048 batch; Adam lr 1e-3.
Every 8 act-calls do 4 Adam steps for Q_H (r1 used 2 for the other nets; r1 totalled only ~600 Adam steps per net in 300k steps, and its RESULTS state compute is not a bottleneck).
Inference: QH_hat(a)/H = out*s/H. Q_H keeps training during eval (continual learning).

Blend: alpha_eff = 0.7 once Q_H's own held-out R^2 (5k hold-out, masked rows, evaluated every 32 updates) first exceeds 0.10, else 0. alpha = 0.7 is fixed a priori and never tuned.
The gate only stops an untrained net from steering early; it reads the model's own prediction error, not the observations. The opening step is logged. R2 and R3 use the identical gate and blend.

What is expected to be learned and what is NOT assumed: depth (6x5x5 rays to 8 voxels) shows openings several voxels away; the compass gives goal bearing in an unknown frame; motors are unknown.
A net predicting best-prefix 24-step progress per motor must discover depth x compass x motor interactions from reward alone. Held-out R^2, and the R3 ablation, say whether it did.
Behaviour-policy caveat: the target uses the agent's own later actions (DFS+novelty), so Q_H estimates "best progress prefix under my own search policy", not an optimal value; it is non-stationary
as the policy changes. The 200k replay holds roughly the whole labelled stream, so staleness is mild but real; disclosed.

## 3. Exploration, memory, retries, continual learning, curriculum (inherited, restated)
- Exploration: 3k random warm-up steps, then softmax over S(a), T 1.0->0.1 over 60k steps (eval T=0.1). The visit-count terms are the only novelty drive.
- Episodic memory: N_cell, N_sa, B_sa dicts per row, reset on a new flight, kept over the 3 attempts (r1 ablation B: resetting costs 0.03, so kept). Retry resumption is C3's lever; not touched.
- Continual learning: all nets keep training in eval; Q_H labels from eval flights enter its replay.
- Curriculum: r1's (L1-4 weighted for the first 50k steps, then failure-weighted). Unchanged. L10 is never used for any decision.

## 4. Hyper-parameters (all fixed a priori; no sweep)
beta 2.0 (log form); beta2 = 0.3*beta; lam_c = running mean of -reward on bumps (~1.0); H 24; c 1.0; alpha 0.7; gate R^2 > 0.10; Q_H net 154-128-128-6, lr 1e-3, batch 2048, 4 Adam steps per
update, update every 8 act-calls; replay 200k; hold-out 5k; M_bump/M_prog as r1.
Only permitted tuning, and only if a smoke shows Q_H clearly under-fitted (held-out R^2 < 0.05 at 60k): QH_UPD 4 -> 8, then width 128 -> 256. alpha, H, c, beta are NOT tuned.

## 5. Compute estimate
Q_H forward on (N,154): ~0.1 ms. Training: ~10 ms per Adam step at batch 2048 on one thread -> ~300 updates x 4 steps = ~12 s in training, similar in eval.
Ring buffer emit/flush: vectorised numpy, ~50 us per call, flush loops only on terminal rows. The dominant cost remains the per-row dict loops in act() (r1: train 77 s, eval ~210 s per seed).
Expected wall-clock per full run (3 seeds in parallel, --procs 3 --threads 1): 5-8 min (r1 MAIN ~5-6 min); budget 15. If profiling shows >+15% over r1, merge the two per-row loops in act().

## 6. Logging (agent writes per seed, same style as r1: LWM_LOG prefix)
- Checkpoints at 10k/25k/50k/100k/200k/300k: bump_auc, prog_r2, **qh_r2** (held-out, masked), **prog_as_predictor_r2** (R^2 of M_prog's prediction against the same hold-out y/H: the value Q_H adds over the compass-only one-step model), gate-open step, mean|QH_hat/H| vs mean|prog_hat|.
- Cells visited per flight (len(N_cell) at flight_done) by phase; levels are joined afterwards from harness records by flight order, as r1's summ.py did.
- **Bump cause split (eval phase)**: each collided step is bucketed by the agent's own prediction for the chosen action: (A) pb'>=0.5 chosen (priced-blocked move picked), (B) pb'<0.2 (model false negative),
  (C) 0.2<=pb'<0.5, and (D) share of bumps where (cell,a) already had B_sa>0 (key mismatch/repeat). Pre-registered use: claim (a) is mechanistically confirmed if (A)+(D) are <10% of R1's bumps.
- Re-anchor fraction as r1.
- Post-hoc from harness records only: per-level Success@3, collisions, attempts, first_attempt_success, clean, efficiency, `needs_descent` (present in records) -> L10 split by descent, train_sec/eval_sec.

## 7. EXPERIMENT PLAN (3 harness runs, each `python -m harness.run --agent workspace/r2/c1/agent.py --seeds 0 1 2 --budget 300000 --split val --procs 3 --threads 1`, sequential, <=15 min each)
Smokes (<=4 total, ALL counted and disclosed, including timing runs; r1/c1/smoke.sh style: seed 0, --budget 60000 --n_per_level 4 --levels 3 6 9 --procs 1; never L10).
Reference for comparison at no cost: r1/c1/smk_b2.json.
- S1: LWM_QH=0 (B0 only). Check: runs; collisions at L6/L9 clearly below smk_b2; unit check of the score bound (section 1). Then write the lwm_b0.py path into r2/c1/RESULTS.md (C2/C3 read it).
- S2: LWM_QH=1. Check: labels flow, qh_r2 logged and finite, no NaN, time per step. Unit assert on a toy sequence that the label equals the brute-force max prefix sum, including truncation.
- S3 / S4 reserved: only if S2 shows qh_r2 < 0.05 (S3: QH_UPD=8; S4: width 256). If still failing, STOP the QH branch and report; do not tune alpha/H/c.

- **R1 = B0 alone** (LWM_QH=0). SUPPORTED if collisions/flight <= 4.0 AND overall >= 0.73. REFUTED if collisions > 8 OR overall < 0.70 (collision story wrong, or its price is too high).
  Between: partial, report. Also report whether L7-L10 collisions fell >= 3x, and the bump cause split.
- **R2 = B0+QH, MAIN** (LWM_QH=1). SUPPORTED if L8 >= 0.65 AND L9 >= 0.25 AND (R2-R3) >= 0.05 averaged over L8 and L9 (neither below -0.02) AND cells/flight at L8 falls >= 15% vs R1.
  Directionally supported if the L8,L9 mean beats R1 by >= 0.05 but the targets are missed. REFUTED if (R2-R1) averaged over L8,L9 < 0.02, or R2 overall < R1 overall - 0.02.
- **R3 = ablation, Q_H compass-only** (LWM_QH=1 LWM_QH_NODEPTH=1: depth columns of Q_H's input zeroed; M_bump keeps depth because collision avoidance needs it). Isolates what the camera adds over the multi-step target.
  The vision claim is REFUTED if (R2-R3) < 0.02 at L8-L9, even if R2 beats R1 (the gain is then the multi-step target, not vision). Vision is informative for the model if R2's qh_r2 exceeds R3's by >= 0.10.
  Interpretation grid: R2>R3>R1 = both help; R2~R3>R1 = multi-step helps, vision does not; R2>R1~R3 = vision is the cause; R2~R3~R1 = lever absent.
- Statistics: seed-level paired differences (same canopies, same wirings; r1 seed sd ~0.004) per level, sign consistency over 3 seeds; if records carry canopy ids, a paired bootstrap over canopies within level for R2-R1 and R2-R3.
  The pre-declared criteria use point estimates; bootstrap CIs are reported alongside.
- Report table (same for every run): overall and per-level Success@3; collisions/flight per level; attempts; first-attempt success; cells visited per flight (by level); L10 split by needs_descent; qh_r2 vs step; wall-clock; MAJOR-RULE table; the exact smokes run.
- R4 (extrapolation probe: curriculum weight 0 on L9-L10) is NOT in this plan because the cap is 3 harness runs. It costs ~6 min; if the researcher lifts the cap it runs as MAIN with L9/L10 weights 0 and is read at L9/L10.

## 8. Expected outcomes (calibration only, not part of the tests)
B0 supported ~70%: collisions ~2-4, overall 0.74-0.78. QH supported ~30%: most likely L8 0.55-0.65, L9 0.12-0.25. The likeliest failure is that depth x compass x motor
interactions are hard for an MLP given ~1000 Adam steps; qh_r2 (R2 vs R3) shows this before the success numbers do. L10 stays ~0 either way; it is not a test of this track.
Generalisation note: Q_H is the canopy-specific component (it learns from layered-canopy depth patterns); the secret species has tilted fronds and diagonal twigs, so an overfit would show only in the final OOD run.

## 9. MAJOR-RULE compliance table
| component | what it is | learned from own experience? | hand-coded direction / geometry? |
|---|---|---|---|
| M_bump, M_prog, D, lam_c | as r1 | yes | no |
| Q_H (154-128-128-6) | MLP regression on best-prefix 24-step return of its own flights | yes: SGD on own (obs, a, reward, collided) | no. Depth and compass are flat vectors; no ray grouping, no direction names |
| hindsight target y_t | max over prefixes of summed progress minus bumps, built from rewards | label comes from the drone's own reward/bump signal | no |
| ring buffer | last H own steps | memory of own raw experience | no |
| blend gate (R^2 > 0.10) | opens when Q_H's held-out fit is good | reads own prediction error | no rule on obs |
| alpha=0.7, H=24, c=1 | scalar constants | - | no direction content |
| Nmax-scaled bump price | counts of own visits, direction-free | counts | no |
| B_sa override | pb'=1 where (cell,a) bumped before | episodic memory of own outcome (FLAG for auditor, inherited from r1) | no |
| rint(p) lattice key | quantiser on learned D, as r1 (FLAG: presumes D near-integer) | D learned | no |
| softmax over S | stochastic argmax | - | no if-then on depth/compass; no map, A*, BFS |
| R3 zero-depth input | analysis ablation only | - | not a candidate agent |
Not used: simulator internals, caches, secret, oracle paths, demonstrations; `needs_descent` is read only from output records after the run, never by the agent.

## 10. Worker checklist
1. cp r1/c1/lwm_dfs.py -> r2/c1/lwm_b0.py; write agent.py (`from lwm_b0 import make_agent`); never touch harness/.
2. Implement B0 (section 1) first; smoke S1; write the path into r2/c1/RESULTS.md.
3. Implement Q_H, ring buffer, gate, logging (sections 2, 6); smoke S2 with the toy-label assert.
4. Run R1, R2, R3 (r1 full.sh style, LWM_LOG=workspace/r2/c1/log_<name>), summarise with a modified r1 summ.py. Fill RESULTS.md: report table, pre-declared verdicts, smoke disclosure, wall-clock, compliance table.
5. Never change a pre-declared threshold after seeing results. Any departure from this file goes under DEVIATIONS in RESULTS.md.

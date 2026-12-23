# R3 / C3 METHOD: confirmation and evidence package for the final candidate B1 (+ optional C1xC2 merge)

Base: `workspace/r2/c3/agent.py`, `C3_MODE=main` (= B1: val 0.785 overall, L10 0.046, 2.32 coll/flight). No new learning idea this round.
Add env flags, logging and a pre-registered evidence protocol. With every flag unset the new file MUST behave exactly like r2/c3
(same RNG stream, same actions); plumbing smoke (i) below checks this.

## 1. The algorithm being confirmed (B1), stated precisely
Inputs per drone row: depth obs[0:150] (6x5x5), compass obs[150:154] (unit vector in own frame + dist/32), bump obs[154].
Learned parts (all fitted from own experience; 2 Adam steps every 8 batch-calls, batch 2048, replay cap 200k, 5k hold-out, also in eval):
- M_bump: MLP 150-128-128-6, BCE on the taken motor's head -> P(bump | depth, motor). lr 1e-3.
- M_prog: MLP 4-32-6, MSE on (reward + 0.02) for non-bump steps -> expected goal progress per motor. lr 3e-3.
- D (6x3): per-motor running mean of the change of compass offset (off = unit*dist*32) = learned odometry (converges to an exact signed
  permutation). Position p = running sum of D over successful moves, re-anchored from the compass when far from the goal.
- lam_c: running mean of the collision penalty actually received.
Per-flight episodic memory (cleared at flight start, kept across the 3 attempts): visit counts N_cell[key], tries N_sa, bumps B_sa, per-cell
best loop-erased length, cumulative experienced progress G, stored depth obs per cell. key = rint(p) packed (the "rint lattice quantiser").
Action score: S_a = (1-pb2)*prog_a - lam*pb2*(1+beta*log1p(Nmax)) - 0.02 - beta*log1p(N_cell[next_a]) - 0.3*beta*log1p(N_sa); beta=2;
pb2 = 1 where B_sa>0 else pb. Gumbel-argmax, temperature 1.0 -> 0.1 over 60k train steps, 0.1 in eval. First 3k train steps random.
Retry resumption (attempts 2, 3): target = visited cell with an open action (untried, never bumped, M_bump on stored depth < 0.5, destination
unvisited); U = z(G) + min(n_open/3,1) - best_len/L_prev; replay the loop-erased own action list; abort on bump/key mismatch; then B1 scoring resumes.
Curriculum: first 50k steps [1,1,1,1,.3,.3,.2,.2,.2,.2], afterwards 0.3 + (1 - recent success). Continual learning: observe() keeps updating in eval.

## 2. Pre-declared predictions (apply mechanically; write a PASS/FAIL table; no post-hoc edits)
Definitions: "L6-10" and "L8-10" = Success@3 pooled over all flights of those levels, pooled over seeds 0 1 2 (160 flights/level/seed).
Paired difference = (variant - R0) per seed, then mean; report min/max over seeds and sign consistency.
| claim | run | PASS rule (directive thresholds) | notes |
|---|---|---|---|
| (a1) visit memory | ABL_MEMORY | L6-10 drop vs R0 >= 0.10 | refuted if drop < 0.10 |
| (a2) collision pricing | ABL_PRICING | L6-10 drop >= 0.10 (directive) | prior (r2): pricing costs no success, so I expect FAIL here; ALSO report the pricing claim proper: collisions/flight >= 2x with success change within +-0.02. Report both, never swap. |
| (a3) retry resumption | r2/c3 run_off (flag off, identical code) | L6-10 drop >= 0.10 | prior: L8-10 drop 0.129 but L6-7 ~0, so L6-10 drop ~0.08: expected FAIL at the directive threshold; report both L6-10 and L8-10. |
| (b) extrapolation | CURR_MAXLEVEL=7 | L8-10 loss vs R0 <= 0.05; L1-7 change within 0.02 | refuted if loss > 0.05 |
| (c) quick learning | --budget 100000 | overall >= 0.95 x overall(R0) | refuted if ratio < 0.95 |
| (d) visual shift | EVAL_DEPTH_NOISE | overall drop <= 0.05 | also report L6-10 drop and collisions/flight |
| (e) failures = search timeouts | R0 joined log | >= 70% of failed L8-10 flights are "discovering" at timeout (disc_last100 >= 1) AND |fail-rate(L10 needs-descent) - fail-rate(L10 no-descent)| <= 0.10 | otherwise refuted |
| repro | R0 vs r2/c3 run_main | |overall diff| <= 0.01 | else report as non-reproducible |
Weak spot flagged in advance: ABL_MEMORY also removes the price multiplier (beta=0 -> factor 1); state that the memory effect includes it, and that R2 isolates
the multiplier alone.

## 3. Code changes (worker): copy to workspace/r3/c3/agent.py; edit ONLY these; never touch harness/
Read every flag once in __init__.
1. ABL_MEMORY=1: self.beta = 0.0, self.beta2 = 0.0 (no visit/try novelty, price factor 1). Keep B_sa override and resumption (C3_MODE=main).
2. ABL_PRICING=1: bump term becomes `lam * pb2` (exactly the r1/c1 expression, lwm_dfs.py line 123); beta stays 2 for the novelty terms.
3. ABL_RESUME = C3_MODE=off (exists). Do not rerun; cite r2/c3/run_off.json.
4. CURR_MAXLEVEL=m: in curriculum(), set weights[m:] = 0 (use 1e-6 if the harness rejects zeros), in both phases. Eval untouched (all levels, continual learning on).
5. EVAL_DEPTH_NOISE=1, phase=="eval" only: depth' = clip(depth*(1+N(0,0.15)),0,1); then each ray set to 1.0 with prob 0.10. Depth only.
   Use a separate np.random.Generator(seed+777) so the training RNG stream is untouched (training then identical to R0: paired test).
   Consistency: in act() perturb obs and cache it; in observe() use the cached perturbed obs as `obs`; draw one perturbation for non-terminal next_obs rows
   and cache it for the next act(); terminal rows get a fresh draw at their next act(). Model, replay buffer and policy all see the same noisy sensor.
   Disclosed proxy for an unseen species, NOT the OOD set; never label it OOD.
6. Logging (side effects only): per-flight JSONL append (`${LWM_LOG}_s{seed}.jsonl`, flush each flight, train and eval):
   {phase, idx, cells_visited, steps, reached, attempts, coll1, collT, replays, replay_aborts, disc_last100 (new cells discovered in the last 100 steps
   of the final attempt), n_open_final (visited cells with an open action at the end of the final attempt, same test as _select, batched, FAILED flights only)}.
   Failure type: "discovering" if disc_last100 >= 1 else "saturated". Info has no level field: level comes only from the join.
   Call _write() in end_training and keep the periodic dump; the JSONL removes the lost-tail problem of r1/c3.
7. Join (analysis.py in the r2/c2 analyze.py style): agent eval flights vs harness records in order; accept only if >= 99.5% of (steps, success) match;
   report match counts. Take level, needs_descent, success, attempts, collisions, first_attempt_collisions from records.
   CIs: records carry NO canopy id, so canopy-clustered bootstrap is impossible. Report flight-level percentile bootstrap (2000 resamples, stratified by
   level, resampling within seed then pooled) plus the seed range; state in the paper that flight-level CIs are optimistic (8 drones share a canopy).
   Do not invent canopy ids. Paired contrasts: per-seed difference, mean, min, max, and bootstrap CI on the pooled difference.
8. Plumbing smokes (<= 2; <= 20k steps, seed 0, levels 3/6/9, never L10): (i) all flags unset must reproduce r2/c3's smoke result (same seed) -> default unchanged;
   (ii) all flags set together (ABL_MEMORY, ABL_PRICING, CURR_MAXLEVEL=7, EVAL_DEPTH_NOISE) -> no crash, L9 gets 0 training flights, log files populated.

## 4. Experiment plan (val, seeds 0 1 2, --procs 3 --threads 1, one run at a time, ~8-10 min each)
Deviation from the generic "<= 3 runs": the principal's directive requires 7; they are evidence runs, not tuning, each <= 15 min. If time runs short, drop from the
bottom of the list; never drop R0.
- R0 B1 re-run, 300k, new logging. Denominator for all paired tests; reproducibility check.
- R1 ABL_MEMORY=1, 300k.   R2 ABL_PRICING=1, 300k.   R3 CURR_MAXLEVEL=7, 300k.
- R4 B1 --budget 100000. Caveat: the 60k anneal and 50k curriculum phase are in absolute steps (same agent, less data, not retuned). Add a free learning curve from
  the 300k logs (bump AUC, prog R2, odometry checks at 10k/25k/50k/100k/200k/300k).
- R5 B1 + EVAL_DEPTH_NOISE=1, 300k.
- R6 (conditional) C1xC2 merge, 300k: only if workspace/r3/c1 and r3/c2 both have finished MAIN runs and flags compose without new code. Otherwise write "skipped: precondition not met".
Command: `python -m harness.run --agent workspace/r3/c3/agent.py --seeds 0 1 2 --budget <300000|100000> --split val --procs 3 --threads 1 --out workspace/r3/c3/run_<name>.json`
with flags and `LWM_LOG=workspace/r3/c3/log_<name>` in the environment.

## 5. Outputs
RESULTS.md: for every run overall + per-level Success@3 (pooled, per seed), first-attempt success, attempts, collisions/flight, paired differences vs R0 per seed,
L10 needs-descent split (n, success), failure-type split (L1-7, L8-10, and L10 by needs_descent), wall-clock (train_sec, eval_sec), the Section 2 verdict table;
100k-as-percent-of-300k per level; extrapolation table L8-10 (R0 vs R3). COMPLIANCE.md (Section 6). REFLECTION.md. Report negative results as they are.

## 6. MAJOR-RULE compliance table for B1 (for COMPLIANCE.md and the independent auditor)
| component | what it does | learned from own experience? | hand-coded direction/geometry? | auditor flag |
|---|---|---|---|---|
| M_bump MLP | P(bump) per motor from raw 150 depth values | yes (BCE on own bumps) | no; no ray direction used, net finds which rays matter per motor | none |
| M_prog MLP | progress per motor from compass | yes (MSE on own reward) | no | none |
| D odometry | running mean of own compass-offset change per motor | yes | no; signed-permutation structure not assumed (it emerges) | none |
| rint lattice key | rounds dead-reckoned position to a cell id | uses learned D; quantiser | implicit unit-voxel step size; no axes known | FLAG: hand-set discretisation, a memory index not a controller |
| B_sa override | pb=1 where this (cell, motor) bumped before | read-out of experienced outcome | no | FLAG: episodic memory, not an observation rule; not ablated |
| visit counts | count-based novelty in S | yes | no | none (allowed: count-based novelty) |
| loop-erased replay | replays own recorded action indices to a visited cell | yes (own action list, loop erasure by key equality) | no map, BFS/A*, or action meaning | FLAG: scripted retry; argue read-out of episodic memory |
| target score U | z(G) + open actions - best_len/L_prev | G = experienced reward sum | w_n = w_l = 1 hand-set | FLAG: hand-set constants |
| hand-set constants | beta=2, beta2=0.6, T 1.0->0.1 over 60k, curriculum weights, 3k random steps, lr, batch, replay cap, thresholds 0.5/0.9 | no | not directions | FLAG list; state which were tuned on val L1-9 (none on L10) |
| probes (this round) | noise perturbs inputs only; ablation flags only remove parts | - | none added | none |
Statement: no component reads ray-index geometry, uses a face/action name, or maps observation -> action by hand rule; the observation -> action map is Gumbel-argmax
over S built from learned heads and the agent's own counts.

## 7. Compute
~3 min train + ~5 min eval per seed (3 procs parallel); r2/c3 measured 183 s + 282 s under shared CPU. Logging < 5%; n_open_final only on failed flights. R0-R5 ~ 50-60 min, R6 +9.

## 8. Worker brief
Copy r2/c3/agent.py -> r3/c3/agent.py; add Section 3 flags and logging only; run <= 2 smokes; run R0..R5 in order (R6 if its precondition holds); write analysis.py, RESULTS.md,
COMPLIANCE.md, REFLECTION.md. No tuning, no re-runs to improve, no threshold changes. Never read ../canopy_secret or cache*; never use test/ood/finale; never raise 300k; never edit harness/. Report every deviation.

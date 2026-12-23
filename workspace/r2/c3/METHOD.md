# R2 / C3 METHOD: Retry resumption (Go-Explore style) by loop-erased replay of the drone's own path, on B0

Track: collaborator 3, round 2. Files live in workspace/r2/c3/. Val only, seeds 0 1 2, 300k, --procs 3 --threads 1.
Never touch harness/, ../canopy_secret, cache*, test/ood/finale splits. Never raise the 300k budget.

## 0. Hypothesis (from the directive)
Retries are wasted in round 1 because each attempt restarts at the start cell and persistent counts penalise the
corridor back to the frontier. If attempts 2-3 return to the most promising frontier cell by REPLAYING the loop-erased
sequence of actions the drone itself flew, and then resume B0 exploration there, the exploration budget at L8-L10
roughly triples. Predictions on B0: L8 >= 0.70, L9 >= 0.30, L10 >= 0.15; success in attempts 2-3 among flights that
failed attempt 1, at L8-L10, rises from ~0 to >= 0.25.

## 1. Base agent B0 (identical to the C1 base; if workspace/r2/c1/ already has a B0 file, diff it and use it)
Copy workspace/r1/c1/lwm_dfs.py to workspace/r2/c3/agent.py. Hard-code defaults beta=2, form=log. Everything else unchanged:
M_bump 150-128-128-6 (BCE on the taken head), M_prog 4-32-6 (regression on reward+0.02, non-bump steps), learned odometry D
(running mean of compass-offset change per action), lam_c (running mean of -reward on bump steps), dead-reckoned p with
compass re-anchoring, key=round(p), per-flight counts Ncell/Nsa/Bsa persistent across attempts, Gumbel-softmax with the
temperature schedule, replay buffer CAP 200k, update every 8 batched steps with 2 Adam steps of batch 2048, random actions for the
first 3000 train steps, c1's curriculum, observe() keeps learning in eval.

Collision-pricing fix (the ONLY change to the B0 score):
    Nmax_i = max over the 6 candidate next-cell counts NC[i,:]
    S = (1-pb2)*pg - lam*pb2*(1 + beta*log1p(Nmax_i)) - 0.02 - beta*pen_c - beta2*pen_s
(pb2 keeps the B_sa>0 -> 1 override.) With lam >= ~1 a predicted-blocked action cannot out-score a free one, so the drone
never re-probes a bumped (cell, action) unless all six are blocked.
Log per level the attempt-1 collision split: (a) chosen action had Bsa>0, (b) pb>=0.5 chosen, (c) pb<0.5 yet bumped.

## 2. New component: resumption memory (per flight, per row)
### 2.1 Recorded experience (episodic, straight from the drone's own transitions)
For each row and attempt a keep
- seq[a]: actions of successful (non-bump) moves, in order (replay moves included, see 2.3);
- keys[a]: dead-reckoned key after each move; every attempt starts at k0 (the start key).
- an online loop-erased stack with pos: key -> stack index (empty at attempt start). After each successful move to key k':
  if k' in pos, pop the stack back to that index (cycle erased), else push (k', action). LElen = len(stack).
For each cell c seen in the flight store Cell[c] = {best_len (smallest LElen at which c was reached), att, idx (= index in seq[att]), G, depth}.
  G = cumulative sum of (reward + 0.02) over non-bump steps of that attempt up to arrival at c, i.e. experienced goal progress (reward-derived; not a rule on the compass).
  depth = obs[:150] at first visit (float16, 300 B). If c is reached later with a smaller LElen update best_len/att/idx only.
Memory: a few hundred cells per row, negligible.

### 2.2 Target selection (at info["new_attempt"] & ~info["new_flight"], batched across rows; attempts 2 and 3 only)
Open actions of cell c: a with Nsa[(c,a)]==0 and Bsa[(c,a)]==0 and p_bump(depth_c, a) < 0.5 (M_bump re-evaluated now, one batched forward pass)
and destination round(p_c + D[a]) with Ncell == 0. n_open(c) = number of open actions. Candidates = cells with n_open >= 1.
    U(c) = z(G_c) + w_n * min(n_open(c)/3, 1) - w_l * best_len(c) / L_prev,     w_n = 1.0, w_l = 1.0
z() = z-score over candidates of this flight (0 if one candidate). L_prev = steps the previous attempt lasted (observed, not read from the harness).
Target = argmax U. If there are no candidates: no replay, B0 from the start cell. The score uses only: reward-derived progress, the learned bump model,
experienced counts and the drone's own route length. State this in COMPLIANCE.md.

### 2.3 Replay by loop-erasure
route(target) = loop-erase (same stack algorithm) of seq[att][0:idx] and keys, giving a list of (action, expected_key). The row enters REPLAY, j=0.
act(): a = route[j].action (no scorer, no sampling).
observe() on a successful move: p += D[a] (with the usual re-anchor); if key != expected_key[j] -> ABORT; else append to the current attempt's seq/keys/stack
(so later attempts can reuse the full path), accumulate G, create Cell records for newly seen cells, j += 1; do NOT increment Ncell and do NOT increment Nsa (counts do not grow
the penalty during replay); at j == len(route): mode off, "arrived", the B0 scorer takes over at the target.
On a bump: ABORT (Bsa updated as usual), mode off, B0 scorer at the current cell. Log abort index j.
Replay steps cost budget in training like any step, and the transitions enter the replay buffer; learning continues during replay.
No planner, BFS or graph search anywhere. Never re-probe a bumped (cell, action) (via Bsa, section 1).

### 2.4 Modes (env C3_MODE)
- main: target by U.
- randtarget (R2): same pipeline, target drawn uniformly from the candidate cells (n_open >= 1). This is deliberately a STRONG control. The directive's "random visited cell" is
  the larger pool (including saturated cells); additionally log, for each attempt, the fraction of the unfiltered pool with n_open>=1 so the reader can see the difference (no extra run).
- off (R3): no replay, i.e. B0.

### 2.5 Why this is allowed (THE MAJOR RULE) - paste into COMPLIANCE.md
Rule 3 forbids hand-written geometry and planning: depth-to-map conversion from known ray directions, or A*/BFS/potential fields over maps. Loop-erased replay is neither. It holds no
geometry and searches no graph: it plays back a list of action indices the drone itself executed and that succeeded, after deleting the sub-sequence between two visits of the same
dead-reckoned key (the drone's own record says that sub-sequence ended where it began). It is the same operation as replaying a stored trajectory from episodic memory. No action index is
interpreted (nothing is called up/left), nothing is inferred about unvisited space, and no hand rule maps an observation to an action (Rule 1): the replay is a read-out of a recorded list by
position. Rule 2: D is still the learned running mean and no calibration hands control to a hand controller. Rules 4, 5: only obs/reward/info; no demonstrations (the recorded path is the agent's own).
Hand-written parts, disclosed: loop erasure by key equality, the key=round(p) quantiser (inherited from B0), constants w_n, w_l, 0.5 threshold, z-scoring, and the B_sa override (inherited).
Residual risk: an auditor might call the replay a "hand-written controller"; the answer is that its entire content is recorded experience of the agent.

## 3. Hyper-parameters (new only)
w_n 1.0, w_l 1.0, replay only for attempts 2-3 (attempt 1 identical to B0), abort on first bump or key mismatch. No tuning of w_n, w_l on any level.
Disclosed smokes: at most 4, each <= 60k steps, seed 0, levels 3/6/9 (select levels as workspace/r1/c1/smoke.sh did), never L10. Planned use: (1) correctness of replay (abort rate < 5% expected, because moves are
deterministic and the compass re-anchors p); (2) arrival rate at L6/L9 and replay length; (3)-(4) bug fixes only. Record every smoke in RESULTS.md. Print info.keys() once in smoke 1 to learn which fields exist.

## 4. Compute estimate
B0 ~165 s train + ~180 s eval per seed (3 parallel). Added cost: O(1) dict work per row-step, one batched M_bump pass per attempt change (<= 300 cells x rows), a small stack/dict per row.
Expect +10-20%: about 6-8 min per run; three runs about 25 min sequential, each < 15 min. Do not run arms concurrently (CPU shared with the other collaborators).

## 5. EXPERIMENT PLAN (<= 3 harness runs)
Command: python -m harness.run --agent workspace/r2/c3/agent.py --seeds 0 1 2 --budget 300000 --split val --procs 3 --threads 1 --out workspace/r2/c3/run_<name>.json
with env C3_MODE=<mode> and LWM_LOG=workspace/r2/c3/log_<name>.
- R1 MAIN (C3_MODE=main).
- R2 ABLATION randtarget (C3_MODE=randtarget).
- R3 off (C3_MODE=off). If workspace/r2/c1 has a B0 result from byte-identical B0 code (diff the agent files, ignoring the C3 additions), reuse it and say so; otherwise run it.
For each run report: overall and per-level Success@3 (mean and per-seed); first-attempt success; success in attempts 2-3 conditional on failing attempt 1 (per level);
collisions/flight and the (a)/(b)/(c) split; attempts/flight; cells visited per flight; replay stats per level (n replays, mean replay length, replay length / attempt step limit [use the empirical max attempt length per level, label it as empirical], abort rate, arrival rate, mean U terms of chosen target);
L10 split by descent-needed if derivable from the harness per-flight records in --out (otherwise state "not derivable"); wall-clock; bump AUC, prog R2 and D exactness at checkpoints (no regression vs B0).

### Pre-declared decision rules (pooled over 3 seeds; L8-L10 pooled = flight-weighted over levels 8,9,10)
- H_resume SUPPORTED: MAIN - R3 >= 0.10 at L8-L10 pooled AND same sign on all 3 seeds. REFUTED: pooled difference < 0.03, or attempts-2-3 conditional success at L8-L10 < 0.05. Otherwise inconclusive: report effect and per-seed range.
- H_target SUPPORTED: MAIN - R2 >= 0.05 at L8-L10 pooled. If |MAIN - R2| < 0.02, conclude the gain (if any) comes from resumption, not target choice.
- Point predictions (L8 >= .70, L9 >= .30, L10 >= .15, conditional attempts-2-3 success >= .25) are each reported met/not met. Claim the stop bar only if overall >= 0.88 and L10 >= 0.65.
- Safety: B0 collisions/flight should be <= 4; if > 8 report the fix as failed with the cause split. Replay must not raise L8-L10 collisions by more than 25% vs R3.
- Failure modes that would refute the mechanism even if success rises: abort rate > 20% (dead-reckoning inconsistent), replay length > 40% of the attempt limit (return cost eats the gain), attempts-2-3 success unchanged vs R3.
Deliverables: RESULTS.md (tables, smokes, deviations), COMPLIANCE.md (table from lwm_dfs.py extended with replay and section 2.5), REFLECTION.md (which failure mode occurred: aborts, long returns, targets in saturated regions). Report no number not produced by a logged run.

## 6. Pseudocode
```
# per row: seq[a], keys[a], stack, pos, Cell{}, mode, route, j
act(obs, info):
  for rows with new_attempt & ~new_flight: L_prev = steps of last attempt
      t = select_target(row)  # main: argmax U | randtarget: random candidate | off: None
      if t: route = loop_erase(seq[Cell[t].att][:Cell[t].idx], keys...); mode = REPLAY; j = 0
  for rows: a = route[j].action if mode == REPLAY else B0_scorer(obs, fixed collision pricing)
observe(...):
  for active rows:
    if bump: Bsa += 1; mode = OFF if mode == REPLAY   # abort
    else: p += D[a]; reanchor; k = key(p); push/pop stack; seq.append(a); keys.append(k); G += r + 0.02; update Cell[k]
          if mode == REPLAY: abort if k != route[j].key; j += 1; if j == len(route): mode = OFF   # no Ncell/Nsa increment
          else: Ncell[k] += 1
  new_flight: clear all; new_attempt: clear seq/keys/stack/G (keep Ncell, Nsa, Bsa, Cell)
```
G restarts at 0 for each attempt and accumulates the rewards seen during replay; Cell records created in earlier attempts keep their own G (the z-score uses them as stored).

# R3 / C2 METHOD: within-attempt Go-Explore (stall-triggered loop-erased jump) + dead-room closure, on B1

Track: collaborator 2, round 3 (final round). Files live in workspace/r3/c2/. Val only, seeds 0 1 2, 300k,
`--procs 3 --threads 1`. Never touch harness/, ../canopy_secret, any cache* folder; never `--split test/ood/finale`;
never raise the 300k budget. Smokes: at most 4, <= 60k steps, seed 0, `--levels 3 6 9`, never L10.

## 0. Hypothesis and what is known
B1 = workspace/r2/c3/agent.py with `C3_MODE=main` (val 0.785 overall, L8 .662, L9 .287, L10 .046, 2.32 coll/flight; L8-10 pooled
.332, first-attempt .091, conditional attempts 2-3 .265). B1 resumes only at attempt boundaries. At L8-L10 the first attempt is
spent inside saturated pockets (failed flights visit 850-1200 cells vs oracle 100-136 moves; replays arrived 3036/3036 with 0
aborts, mean replay length ~137 = 0.17 of the longest attempt, so return cost is affordable).

H_C2: if the same loop-erased jump fires INSIDE an attempt when the drone's own cell-discovery rate collapses, and the
persistently-counted visit mass makes dead rooms unattractive, then first-attempt search volume at L8-L10 falls.
Predictions on B1: L8 first-attempt .235 -> >= .40, L9 .033 -> >= .15; L8-10 pooled Success@3 >= B1 + .08 (.332 -> >= .41);
L10 >= .10; collisions <= 2.5/flight overall.

Decomposition into two separable claims (each has its own control):
- (T) stall-DETECTED jumps help (control R3: same number of jumps at random times);
- (C) closure adds on top of jumps (control R2: triggers without closure).

## 1. Files and flags (all default to B1 behaviour)
`cp workspace/r2/c3/agent.py workspace/r3/c2/agent.py`. New env flags, all OFF by default:
| flag | default | meaning |
|---|---|---|
| `C2_TRIG` | 0 | 1 = within-attempt stall trigger + jump |
| `C2_CLOSE` | 0 | 1 = dead-room closure |
| `C2_RAND` | 0 | 1 = trigger replaced by Bernoulli(h) hazard (control), needs `C2_H_TRAIN`, `C2_H_EVAL` |
| `C2_LOG` | unset | prefix for the per-flight trigger/closure log (flush every flight) |
Hard rule for the worker: with all flags at default the agent must make the same decisions as B1. Use a SEPARATE
`np.random.default_rng(seed + 7919)` (`self.rng2`) for every new random draw (holdout coin, random-control Bernoulli); never draw
from `self.rng` in new code, and do not reorder existing draws. Equivalence check = smoke S2 (section 8).
Frozen constants, fixed a priori and disclosed (never tuned on val): q = 0.9, W = 32, n_min = 10 gaps, holdout eps = 0.2,
EMA alpha = 0.05, step eta = 0.1, f0 = 1, f in [0.5, 16]. B1's own constants (w_n = w_l = 1, 0.5 threshold, beta = 2,
3000 random warm-up steps) are unchanged.

## 2. Component (1): stall trigger with a learned threshold factor
### 2.1 Per-row discovery history (agent-side bookkeeping, no harness fields)
- `gap[i]`: count of this row's NON-replay act-steps (moves and bumps both count; budget is spent either way) since the last
  first-visit cell. A "first visit" = a non-bump non-replay move to key nk with `Ncell[i].get(nk,0)==0` before B1's increment
  (the closure mass is only ever added to already-visited cells, so first-visit detection is unaffected).
- When a first visit happens, append the finished gap to `gaps[i]` (flight-level list, cleared on new flight, kept across attempts),
  then `gap[i] = 0`. Reset `gap[i] = 0` at attempt start and at replay arrival; replay steps do not advance `gap` and add no sample.
- `thr[i] = f * quantile_{0.9}(gaps[i])`, defined only when `len(gaps[i]) >= 10` (a 0.9 order statistic is not the sample maximum
  with 10 samples; disclosed constant).
### 2.2 Event rule and spacing
A STALL EVENT at row i occurs when mode is not replay, `len(gaps[i]) >= 10`, `gap[i] > thr[i]`, and `i` is not inside a
measurement window (below). On an event:
1. Build the candidate route (section 3). If none (no candidate, an inverse action unavailable, or route length 0): log
   `no_route`, set `gap[i]=0` (no retry spam), done.
2. Holdout coin (rng2): with prob eps = 0.2 the event is SUPPRESSED ("stay"), else FIRED ("jump").
3. Open a measurement window for the row of horizon H = L + W steps, L = route length, W = 32 (non-replay steps counted from the
   decision for "stay", from the arrival cell for "jump"; a jump's window is the W post-arrival steps). During the window no further
   event can occur on this row (this is the minimum spacing: it is derived from the jump's own cost L + W, not a hand step count).
4. Outcome n = number of first-visit cells inside the window. If the attempt or flight ends first the window is censored and dropped
   (logged as censored; the fraction is reported).
### 2.3 Learning the factor f by the agent's own hindsight (shared scalar, learned online in train and eval)
Keep two EMAs of outcomes: `J` over fired windows (cells found in the W steps after arrival), `S` over suppressed windows (cells found
in the next L + W steps without jumping, i.e. the same total step horizon; the jump gets only W of them because L are spent
returning). Both start at None and are initialised by their first sample. After each resolved window update its EMA
(alpha = 0.05), and if both have >= 5 samples:
`log f += eta * (S - J) / max(S, J, 1)` (eta = 0.1), then clip f to [0.5, 16].
Meaning: if staying finds more new cells than jumping over the same horizon, jumps are unproductive and the threshold rises
(fewer, later jumps); if jumping pays, it falls (earlier jumps). This replaces any hand-tuned step count. Also log, as directed,
the plain fraction of fired triggers followed by >= 1 new cell within W (expected near 1 by construction because the target has an
open action; that is why it is NOT used for adaptation and why the suppressed control exists).
Cost of the holdout: 20 % of events are not acted on; this is disclosed and included in all MAIN/R2/R3 numbers (R3 shares it).

## 3. Route construction from the CURRENT cell (loop-erased, inverse actions learned from D)
Target = argmax U over visited cells of THIS flight with `n_open >= 1` (B1 `_select` unchanged: n_open counts actions a with
`Nsa==0`, `Bsa==0`, `M_bump(depth_c,a) < 0.5` re-evaluated now in one batched forward pass, and destination cell `Ncell==0`;
`U = z(G) + w_n*min(n_open/3,1) - w_l*best_len/L_ref`). Only change to U: `L_ref = max(L_prev_if_any, steps_att[i], 1)` because in
attempt 1 `Lprev` is undefined (observed quantities only; disclosed). Exclude the current key as a target.
Route:
1. `back` = the current attempt's loop-erased stack `stk[i]` read backwards: for j = n..1 emit `(inv(a_j), key_{j-1})`, where
   `a_j` is the action the drone itself took to enter stack cell j. This returns to the start along the drone's own loop-erased path.
2. `fwd` = B1's loop-erased forward route start -> target built from `seqs[att][:idx]` (exactly `_select`).
3. Concatenate `back + fwd`, then loop-erase the combined key sequence again using the stack/dict routine seeded with the current
   key. Common prefixes of the return and outward legs cancel by key equality, so a target on the current branch costs only the
   distance back to the branching point. This is the "loop-erased trajectory between the current key and the target key".
Inverse action: `inv(a) = argmin_{b != a} || D[a] + D[b] ||`, valid only if the residual < 0.25 (D is the learned running mean of
compass-offset change, B1's existing estimator). It is computed from D at trigger time; no direction is named. If any needed inverse
is invalid the event is `no_route` (honest failure rather than a fallback controller).
Execution = B1's replay machinery (`rmode`, `route`, `rj`): play the list; abort on bump or key mismatch (B1 code path, unchanged);
replay steps are recorded into seq/keys/stack/G/Cell as in B1 and do not touch Ncell/Nsa. On arrival the B0 scorer takes over at the
target (which has an untried, unbumped, predicted-free, unvisited-destination action), and `gap=0`.
No BFS, no map, no search: the route is a read-out of recorded action indices plus learned inverse indices.

## 4. Component (3): dead-room closure (flag `C2_CLOSE`)
Online excursion bookkeeping per row, evaluated in `act()` (it already has `pb`, `B`, `NS`, `NC`): for each active non-replay row,
`open_a = (pb2 < 0.5) & (NS == 0) & (NC == 0)` (NC is the next-cell count with the blocked-action substitution, so a predicted-blocked
action is never open) and `n_open_now = open_a.sum()`.
State per row: `f_key` (last frontier cell), `S` (ordered dict of cells visited since leaving f_key, all with n_open == 0), `entry`
(first cell of S). Persistent across attempts, cleared at new flight.
- If `n_open_now >= 1`: if `S` is non-empty AND `key == f_key` (the drone came back out of the closed excursion to the cell it left
  from): CLOSE. Then set `f_key = key`, clear S.
- If `n_open_now == 0`: if S is empty set `entry = key`; add key to S.
- At a stall event whose current cell has n_open_now == 0 and S non-empty (drone is stuck inside): CLOSE before building the jump,
  then the jump leaves the room.
- During replay, bookkeeping is suspended; at arrival `f_key = target`, S cleared.
CLOSE = `Ncell[i][entry] += sum(Ncell[i][c] for c in S)` (the room's visit mass is transferred to its doorway cell). Because Ncell
persists across the 3 attempts, the extra mass is persistent. The doorway then looks heavily visited to the B0 scorer
(`beta * log1p(NC)` and the n_open "destination unvisited" test), so the drone stops re-probing the room. Mass is only added to
already-visited cells; no cell is ever made unreachable (Bsa/blocked sets untouched): the penalty is soft and a drone with nothing
else open can still enter.
Rationale for "return to the same f_key" (not just any frontier): arriving at a different frontier cell means S was a corridor
(through-passage), which must not be penalised. Corridors of explored cells that loop back to the same f_key add a small mass
(the cell's own count); the effect is bounded by log1p scaling. Log all closure events: |S|, mass, whether triggered by return or
by a stall, and how many later re-entries of that doorway happened (re-probe rate).
Fallback if the auditor objects: closure is just a counter increment on the agent's own visit table.

## 5. Experiment plan (3 harness runs; each <= 15 min wall-clock; run SEQUENTIALLY, never concurrently, CPU is shared)
Common command (name = R1|R2|R3):
`C2_TRIG=.. C2_CLOSE=.. [C2_RAND=1 C2_H_TRAIN=.. C2_H_EVAL=..] C3_MODE=main C2_LOG=workspace/r3/c2/log_<name> LWM_LOG=workspace/r3/c2/lwm_<name> python -m harness.run --agent workspace/r3/c2/agent.py --seeds 0 1 2 --budget 300000 --split val --procs 3 --threads 1 --out workspace/r3/c2/run_<name>.json > workspace/r3/c2/run_<name>.txt 2>&1`
- R1 MAIN: `C2_TRIG=1 C2_CLOSE=1`.
- R2 trigger only: `C2_TRIG=1 C2_CLOSE=0`.
- R3 random-time control: `C2_TRIG=1 C2_CLOSE=1 C2_RAND=1`, per-step hazard h matched to R1: `h_phase = (fired triggers in phase) /
  (eligible non-replay row-steps in phase)`, phase in {train, eval}, taken from R1's C2 log (agent logs both counters). "Eligible"
  = non-replay steps of rows with >= 10 gaps and outside a window, the same eligibility as the real trigger. In R3 the event rule
  becomes `Bernoulli(h_phase)` per eligible step, everything else identical (route, holdout coin included, windows, closure,
  f learning is frozen at f=1 since the event is not threshold-based). Hazard is pooled over levels (disclosed: random jumps land
  proportionally more on easy levels than MAIN's; this is a handicap of the control on L8-10 but a gain on L1-7 where jumps are
  rarely needed; therefore report the control also on L8-10 triggers per attempt so the matching on hard levels is visible).
- B1 reference: `workspace/r2/c3/run_off.json` is B0+fix (NOT B1). B1 = `workspace/r2/c3/run_main.json` (`log_main_s*.json`). It is
  byte-identical code if the equivalence smoke S2 passes; reuse it and say so. If S2 fails, run B1 fresh as a 4th run and state it.
Order: R1 -> read R1 hazards -> R3 -> R2 (R2 last, most expendable).

### 5.1 Logging (flush on every flight_done; per row, no harness change)
Agent-side per flight record: phase, cells visited (len Ncell, EXCLUDING nothing), steps, attempts, collisions, per-attempt cells
visited, n_events, n_fired, n_suppressed, n_no_route, route lengths, aborts, arrivals, `new_in_W` per fired trigger, windows
(J and S outcomes, censored), closures (|S|, mass), final f, d0 (start goal distance, logging only, never used for decisions).
Join to harness `records` (`level`, `needs_descent`, `steps`, `success`) by eval `flight_done` order per seed (r2/c2 recipe, analyze.py
in workspace/r2/c2): require steps and success to match on every pair and report the match fraction (must be 100 %; else report only pooled).
Report per level: Success@3, first-attempt success (derive from attempts==1 & success, label as derived), attempts, collisions,
cells/flight, triggers per attempt (fired, suppressed), replay length mean/median, abort rate, arrival rate, fraction of fired
triggers followed by >= 1 new cell within W, J vs S EMAs, final f, closure counts and mass; L10 split by needs_descent.
Also report bump AUC / prog R2 / D exactness at checkpoints (no regression vs B1).

### 5.2 Pre-declared decision rules (pooled over 3 seeds; L8-10 pooled = flight-weighted over levels 8, 9, 10; fixed now)
- SUPPORTED (H_C2): MAIN - B1 >= 0.08 at L8-10 pooled AND same sign on 3/3 seeds AND L8-10 first-attempt >= 0.18 AND
  MAIN - R3 >= 0.04.
- CLOSURE JUSTIFIED: MAIN - R2 >= 0.03 at L8-10 pooled (else report closure as not supported and prefer R2 as the simpler candidate;
  ties within 0.02 go to the simpler agent per the selection rule).
- REFUTED: MAIN - B1 < 0.03 at L8-10 pooled, OR abort rate > 10 %.
- Otherwise INCONCLUSIVE: report the effect and the per-seed range; no claim.
- Selection safety (round-3 rule): overall >= B1 - 0.01 and collisions/flight <= 4. Collision prediction <= 2.5 is reported met/not met.
- Point predictions reported individually met/not met: L8 first-attempt >= .40; L9 first-attempt >= .15; L10 >= .10.
- Stop bar claim only if overall >= 0.88 AND L10 >= 0.65.
- Failure modes to diagnose and name in REFLECTION.md even if success rises: (i) jumps not better than staying (J <= S, f drifts
  to its upper bound) -> detection has no information; (ii) too many triggers (> ~1 per 100 steps in L1-L6, hurting easy levels);
  (iii) route length > 0.4 of the attempt limit; (iv) closure penalises through-corridors (success of L7 falls vs B1);
  (v) hindsight window censoring > 30 %; (vi) holdout suppressed arm outperforming fired (detector useless).
What would refute each hypothesis, run by run:
- R1 MAIN alone refutes H_C2 if MAIN - B1 < 0.03 at L8-10 or abort rate > 10 %.
- R3 refutes "stall detection matters" if MAIN - R3 < 0.04 (benefit would come from jumping per se).
- R2 refutes "closure matters" if MAIN - R2 < 0.03.

## 6. Algorithm summary and pseudocode
Architecture, losses, update rule, exploration, memory, retry handling, curriculum: all INHERITED from B1 unchanged (M_bump 150-128-128-6
BCE; M_prog 4-32-6 regression; learned D and lam_c; dead-reckoned key; per-flight Ncell/Nsa/Bsa persistent across attempts; Gumbel-softmax
with temperature schedule; replay buffer CAP 200k; update every 8 batched steps, 2 Adam steps of batch 2048; random actions for the first
3000 train steps; B1 curriculum; observe() keeps learning in eval; B1 attempt-boundary resumption). The ONLY new learned object is the scalar f
(plus the J/S EMAs it is learned from). No new network, so no new gradient cost.
```
# act(obs, info)   [after pb, B, NS, NC, pb2 are computed as in B1]
for i in active rows, mode != replay:
    n_open = ((pb2[i] < .5) & (NS[i] == 0) & (NC[i] == 0)).sum()
    if C2_CLOSE: excursion_update(i, key[i], n_open)            # section 4; may CLOSE
    if C2_TRIG and len(gaps[i]) >= 10 and not window[i]:
        if (C2_RAND ? rng2.random() < h[phase] : gap[i] > f * quantile(gaps[i], .9)):
            route = build_route(i)                              # back (inverse actions) + fwd, loop-erase
            if route is None: log no_route; gap[i] = 0
            else:
                fired = rng2.random() >= eps
                window[i] = dict(kind='jump' if fired else 'stay', H=len(route)+W, n=0, started=False)
                if C2_CLOSE and n_open == 0 and S[i]: CLOSE(i)
                if fired: install route (rmode=1, rj=0); record rec
# observe(...)
first_visit = non-bump, non-replay move into an Ncell==0 key  ->  gaps[i].append(gap[i]); gap[i] = 0; window n += 1
non-replay step: gap[i] += 1; window steps += 1
replay arrival: gap[i] = 0; jump window starts counting (W steps)
window ends: stay after H steps / jump after W post-arrival steps -> update EMA J or S -> maybe update f (section 2.3)
attempt or flight end with open window -> censored; new flight clears gaps, S, windows
```
Counters kept for logs: eligible non-replay row-steps per phase, fired/suppressed/no_route counts per phase.

## 7. Compute estimate
B1 per seed ~183 s train + ~280 s eval (3 seeds parallel, 12 cores shared by 3 workers). Added per-step cost: vectorised
`n_open` (6-vector ops, one numpy line over active rows) and O(1) dict work per row-step; per event one batched M_bump pass over the
row's cells (<= ~1000 x 150 floats) plus a 6 x n_cells Python loop (~5 ms). Expected events: at most one per ~L+W = 100-170 steps per row
only at stalled rows, i.e. at most a few thousand per seed per phase; <= ~20 s extra per phase. Expected 9-11 min per run; total for
3 runs plus 4 smokes ~ 45 min sequential. If any run exceeds 15 min wall-clock, report it and do not retry with a bigger budget.

## 8. Disclosed smokes (at most 4; seed 0; `--levels 3 6 9 --n_per_level 4`, <= 60k, never L10; do NOT tune any constant on them)
`python -m harness.run --agent workspace/r3/c2/agent.py --seeds 0 --budget <=60000 --n_per_level 4 --levels 3 6 9 --procs 1 --threads 1 --out ...`
- S1 plumbing + timing: all flags on, 20k, check no crash, triggers fire, inverse actions valid, windows resolve.
- S2 equivalence: flags off vs `workspace/r2/c3/agent.py` C3_MODE=main, 30k, same seed; require identical `steps`/`success` records. If different, fix
  (usually an rng draw order) and do NOT proceed until equal.
- S3 diagnostics at 60k: abort rate (must be < 10 %), events per attempt, fraction suppressed, no_route rate, f trajectory, closure counts.
  Only bug fixes may follow; constants stay frozen. If R2/R3 flags need a check, use S4.
- S4 bug-fix reserve. Record each smoke in RESULTS.md.

## 9. MAJOR-RULE compliance table (every action-deciding mapping must be learned from the drone's own experience)
| component | what decides / what it reads | learned from own experience? | hand-coded direction / geometry / planner? |
|---|---|---|---|
| M_bump, M_prog, D, lam_c, key=round(p) | inherited from B1 (audited in r2/c3) | yes (SGD, running means) | rint quantiser, disclosed lattice prior (inherited) |
| gap, gaps[i], quantile 0.9 | counts of own steps between own first visits | yes: the drone's own discovery history | no; 0.9 and n_min=10 are statistical constants |
| factor f, EMAs J and S | updated from the drone's own hindsight (new cells found staying vs jumping) | yes | no; bounds, eta, alpha, eps disclosed constants |
| holdout coin (eps=0.2) | exploration over the decision "jump or stay" | randomised experiment, not a rule on obs | no |
| target = argmax U | z(G) (reward-derived), n_open (learned bump model + own counts), own route length | yes | no ray geometry; U is B1's, unchanged (+ L_ref observed) |
| inverse action inv(a) | argmin ||D[a]+D[b]|| from learned D, valid only if residual < 0.25 | yes: learned odometry | no named direction; the opposite-pair structure is *tested*, not assumed (invalid -> no jump) |
| back path = own loop-erased stack read backwards | list of own recorded action indices + learned inverses | yes | no map, no BFS/A*, no graph search; loop erasure by key equality |
| forward route | B1's loop-erased own recorded actions | yes | same as B1 |
| replay execution | read-out of a recorded list by position; abort on bump/key mismatch | - | not a controller: contains no observation-to-action rule |
| closure (Ncell[entry] += mass) | counter increment on the agent's own visit table | yes | no map; soft penalty only |
| excursion bookkeeping (f_key, S, n_open) | learned bump model + own counts | yes | no |
| B1 curriculum, attempt-boundary resumption, B_sa override | inherited (flagged earlier) | yes | inherited disclosures |
Rule 1 (obs->action rules): none added. Rule 2 (calibration -> hand controller): none; D and inv are used only as in B1's dead reckoning
and as replay of recorded indices. Rule 3 (geometry/planning): no ray directions used, no maps, no search over a graph; the loop-erased
route is a list manipulation, not planning over a model of unvisited space. Rules 4-5: only obs/reward/info; no demonstrations.
Residual risk for the auditor (highest first): (1) the trigger+jump could be read as a hand-written meta-controller; reply: its content is
recorded experience and a learned threshold, with an ablation (R3) showing the detector matters; (2) the inverse action (opposite
pair) reads D; mitigated by the validity test; (3) closure is a soft count increment.

## 10. Deliverables for the worker
RESULTS.md (tables from section 5.1, all smokes, deviations), COMPLIANCE.md (table above extended with the final code lines), a one-line statement of
every number's source file. No number not produced by a logged run. Place agent.py, run_*.json/txt, log_*.json in workspace/r3/c2/.

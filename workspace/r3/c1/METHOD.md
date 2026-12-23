# R3 / C1 METHOD: learned multi-horizon occupancy model O + seen-cell novelty, on B1

Track: collaborator 1, round 3 (final). Files in workspace/r3/c1/. Val only, seeds 0 1 2, 300k, --procs 3 --threads 1.
Never touch harness/, ../canopy_secret, cache*; never use test/ood/finale; never raise 300k.
Base B1 = workspace/r2/c3/agent.py (C3_MODE=main). Copy it to workspace/r3/c1/agent.py. Every addition sits behind an env flag whose default reproduces B1 exactly.

## 0. Hypothesis, restated precisely
H_O: the L8-L10 wall is search volume (first-attempt success 0.09 in all arms; failed flights visit 850-1200 cells vs oracle 100-136). The camera is used only one voxel deep, so a dead pocket is ruled out only by entering it.
A GOAL-FREE target (is the cell k motor-steps along motor a free?) is dense and clean; dead-reckoned keys are exact (D recovered exactly in every run), so hindsight labels from the drone's own visits and bumps are exact. If O learns it, then (i) cells seen along predicted-free lines need not be entered (SEEN term in novelty) and (ii) actions that open onto many unseen predicted-free cells are preferred.
Predictions on B1 (from directive): cells per L8-10 flight -30%; L8-10 first-attempt 0.09 -> >=0.18; L8 >=.75, L9 >=.40, L10 >=.10; overall >=.81; collisions <=2.5.
My own prior: SUPPORTED ~25%. Reasons it may fail: SEEN cells are only the 6 axis lines from each visited cell (a thin subset of a pocket volume); labels at k>=4 are sparse on hard levels (section 2.3); novelty from seeing is partly redundant with counts.

## 1. Flags (all default to B1; one code path)
| env | default | meaning |
|---|---|---|
| OCC_ON | 0 | build O, buffers, training, logging. 0 = B1 behaviour exactly: O is built AFTER the existing nets, and all new sampling uses numpy RNG only, so B1's torch/numpy streams are unchanged |
| OCC_MARK | 1 | with OCC_ON: write SEEN marks and use them in novelty (w_seen) |
| OCC_BONUS | 1 | with OCC_ON: action bonus beta_v*V(a) and the U extra term |
| OCC_SHUF | 0 | control: at inference only, O's depth input is the depth of a random OTHER active row (permutation without fixed points). Training unchanged. The gate still uses the TRUE held-out AUC |
| OCC_WSEEN 0.5, OCC_BETAV 1.0, OCC_WU 1.0, OCC_TAU 0.8 | fixed a priori | never tuned |
| OCC_LOG | - | log prefix |

Runs: MAIN = OCC_ON=1 OCC_MARK=1 OCC_BONUS=1. R2 = OCC_ON=1 OCC_MARK=0 OCC_BONUS=1 (auditor-safe fallback: no SEEN table, no marking in novelty; only the action bonus and the U term, which use O at the current cell only; "unseen" then means "not visited"). R3 = MAIN + OCC_SHUF=1.

## 2. The algorithm (what is new; everything else is B1 verbatim)
### 2.1 Model O
MLP 150-128-128-96 on depth150 only (the compass is NOT an input: the target is goal-free). Output sigmoid, shape 2 x 6 x 8.
- head P[a,k] = P(cell key(c + k*D[a]) is free), pointwise, k=1..8, a = motor index.
- head C[a,k] = P(cells c+1*D[a] ... c+k*D[a] are ALL free), cumulative.
C is the head consumed for marking and the bonus: a ray cannot see past a wall, and the pointwise label of a cell behind a wall can be "free" (visited from elsewhere) without being visible along this ray, so P is noisy. P is trained and reported (it is the directive's primary target) but not consumed.
Which camera rays inform which motor/offset is not given: the first layer is fully connected over the 150 rays. D is B1's learned running-mean displacement table; the per-k offset is rint(p + k*D[a]) (B1's existing key quantiser).

### 2.2 Hindsight labels (per flight, from the drone's own episodic memory)
Per row, per flight (persist across the 3 attempts, cleared at new_flight like Ncell):
- VIS[i]: set of visited keys (union of Ncell keys and cells{} keys, so replay-only cells count).
- BLK[i]: set of keys known blocked. In the existing bump branch of observe(), add key(rint(p + D[a])) (same arithmetic as the scoring).
- cells[i][key][4]: depth150 at first visit (already stored by B1, float16).
For a stored cell c with lattice position P (decode the key as _select does), and every (a,k), x[a,k] = key(rint(P + k*D[a])) (vectorised 6x8):
- pointwise label y_P = 1 if x in VIS; 0 if x in BLK; -1 (masked) otherwise. If x is in both, mask and count it as a dead-reckoning inconsistency.
- cumulative label y_C[a,k]: let kb = first k with x[a,k] in BLK. For k >= kb: 0. For k < kb: 1 if every x[a,j], j<=k, is in VIS, else -1 (masked).
Only outcomes the drone itself experienced are used.
Emission of training rows (labels fill in as the flight proceeds):
 (a) at each attempt end (attempt_failed or flight_done) emit up to 400 cells first stored during that attempt (uniform subsample), labels as of now;
 (b) at flight_done also re-emit up to 300 cells of earlier attempts (labels now richer).
Rows with all 96 entries masked are dropped. Flight-level split: flight counter % 10 == 9 goes to the HELD-OUT ring (8,000 rows), never trained on. Others go to the train buffer (ring, 200k rows: depth f16 + int8 labels, ~70 MB). Splitting by whole flight avoids leakage through within-canopy neighbours. Emission and training continue in eval (continual learning, as B1).

### 2.3 Training
Masked BCE: loss = sum(mask*BCE)/max(1, sum(mask)) over both heads, equal weight. Adam lr 1e-3. Every 8 act-calls, once the train buffer has >= 5,000 rows: 2 Adam steps on batch 1024. No class re-weighting.
Known weakness, to be logged, not fixed: negatives exist only where the drone bumped, so labels at k>=4 are sparse on hard levels; the curriculum (L1-4 heavy for 50k steps) supplies most long free runs. Log per-k label pos/neg counts at each checkpoint.
Quality: at steps 10k, 25k, 50k, 100k, 200k, 300k and every 25k in eval, compute held-out AUC and BCE per k for both heads (require >=50 pos and >=50 neg at that k, else None), and the pos/neg counts.

### 2.4 Gate (learned quality, not a hand rule on observations)
g = mean over k in {1,2,4,8} with valid AUC of the C-head held-out AUC; needs >= 2 valid ks. Recomputed every 400 act-calls from the held-out ring. Gate OPEN when g >= 0.85, CLOSED when g < 0.80 (hysteresis). Second, empirical valve: if the contradicted fraction over the last 2,000 resolved marks (2.7) exceeds 0.15, SEEN is not used (the action bonus still follows g). While closed, behaviour = B1 exactly (SEEN unused, bonus 0, extra U term 0). Marks are still computed in shadow mode so that contradiction rates are logged from step 0; shadow marks never affect decisions.

### 2.5 Marking and scoring (changes to B1 act())
Run O on obs[:, :150] for active rows (batched; for OCC_SHUF permute the input rows among active rows). K[i,a] = largest k such that C[a,1..k] are all >= tau (0.8) (vectorised running minimum; 0 if C[a,1] < tau).
Marking: for each active non-replay row whose current key is not in PROC[i]: add key(rint(p + k*D[a])) for all a and k<=K[i,a] to SEEN[i]; add the current key to PROC[i]. SEEN and PROC are cleared at new_flight and persist across attempts. Replay rows skip marking.
Novelty (collision pricing keeps the raw NC so that B1's pricing identity is untouched):
  NC'[i,a] = NC[i,a] + w_seen * 1[next_key in SEEN[i]]     (w_seen = 0.5; only when OCC_MARK=1 and gate open)
  pen_c = log1p(NC')
Action bonus (OCC_BONUS=1, gate open): V[i,a] = (1/8) * #{k <= K[i,a] : cell_k not in VIS[i] and (OCC_MARK==0 or cell_k not in SEEN[i])}. K is recomputed from the CURRENT obs at every step (batched, cheap); marks are written only at first visit of a cell.
  S = (1-pb2)*pg - lam*pb2*(1+beta*log1p(Nmax)) - 0.02 - beta*pen_c(NC') - beta2*pen_s + beta_v*V      (beta_v = 1.0)
All else is B1: Gumbel-softmax and T schedule, B_sa override, 3000 random warm-up train steps (no O inference then; O still collects rows), curriculum, M_bump/M_prog training, loop-erased retry replay.

### 2.6 Retry-resumption target (B1 _select, attempts 2-3)
One batched O forward over the stored depths cells[i][c][4] (same place where M_bump is already re-evaluated). u(c) = #{(a,k): k<=K_a(c), cell not in VIS and not in SEEN} (R2: not in VIS only). Extra term: U += w_u * min(u(c)/16, 1), w_u = 1.0. Active only when gate open and OCC_BONUS=1. Candidate filter n_open>=1 unchanged.

### 2.7 Measurement and logging (agent-side only; flush every flight)
Flight tuple at flight_done, in the r2/c2 layout so its join works: (phase, n_cells_visited, steps_total, success, n_attempts, coll_attempt1, coll_total, d0). Flush the log file every 200 flights plus at each checkpoint and end of eval. (The r2/c3 logs wrote flights=None, so per-level cells for B1 are NOT available from them; see 4.3.)
Join to harness records by flight_done order in eval (r2/c2/analyze.py method). Require steps and success to match on 1600/1600 per seed; otherwise report the match fraction and do not use the split. Records give level and needs_descent.
Mark resolution: a mark on cell x is "confirmed" when x is first visited, "contradicted" when a bump enters x (BLK event). contradicted fraction = contradicted/(confirmed+contradicted), reported overall, by gate state, and by the k of the mark.
Also log: per-checkpoint held-out AUC/BCE per k and head; per-k label counts; gate-open fraction of train/eval steps; marks per flight; VIS/BLK inconsistency count; M_bump AUC, prog R2, D exactness (no-regression check vs B1).

## 3. Hyper-parameters (all fixed a priori, none tuned on any level)
O 150-128-128-96; lr 1e-3; batch 1024 x2 steps per 8 calls; buffer 200k; held-out ring 8k from 1/10 of flights; K=8; tau 0.8; w_seen 0.5; beta_v 1.0; w_u 1.0; gate 0.85 open / 0.80 close on ks {1,2,4,8}; valve 0.15 over 2,000 marks; emission 400 + 300 cells.
Smokes are for correctness only. If a smoke shows the gate never opening by 60k, report it and do NOT change constants; S4 is for a bug only.

## 4. Compute estimate and EXPERIMENT PLAN
### 4.1 Compute
B1 took ~183 s train + ~283 s eval per seed with 3 procs (~8 min per run, shared CPU). New cost: O forward per act call (256 x ~50k MAC, negligible), O training about +25% of train-update cost, label emission numpy O(cells x 48) per attempt end, marking set ops at first visits only, bonus loops over predicted-free prefixes (at most 48 dict lookups per row per call, same order as B1's NC loop). Expect +30-50%: ~11-12 min for MAIN and R3, ~10 min for R2; each <= 15 min. Run the three sequentially, never concurrently. If the smoke projection (S3 time x 5) puts a run above 13 min, vectorise (skip lookups for k > K_a, only rows with K>0) before the harness runs.
Memory: ~70 MB buffer + ring per process.

### 4.2 Smokes (at most 4; each <= 60k, seed 0, levels 3 6 9, never L10)
Command pattern (as r1/c1/smoke.sh): --budget 60000 --n_per_level 4 --levels 3 6 9 --procs 1 --threads 1.
- S1: new agent with OCC_ON=0 (flags off). Compare with the B1 smoke under the identical command. Pass = identical per-level Success@3, collisions and steps (deterministic given seed); if the harness is not bit-deterministic, require agreement within the B1-vs-B1 spread (use S4 for a second B1 run only if needed). The existing workspace/r2/c3/smoke2.json (3: 1.00, 6: .75, 9: .125, overall .625) can serve as B1 reference ONLY if r2/c3's RESULTS.md confirms it used exactly this command; otherwise S2 below.
- S2: B1 reference smoke (r2/c3/agent.py, C3_MODE=main), if needed.
- S3: MAIN flags at 60k. Check: no exception; held-out AUC reported per k; gate behaviour; marks per flight; contradicted fraction; wall time; collisions <= B1 + 25%.
- S4: reserve for a bug fix or the second B1 run. Record every smoke in RESULTS.md.

### 4.3 The three harness runs (val, seeds 0 1 2, 300k, --procs 3 --threads 1, sequential; OCC_LOG=workspace/r3/c1/log_<name>)
python -m harness.run --agent workspace/r3/c1/agent.py --seeds 0 1 2 --budget 300000 --split val --procs 3 --threads 1 --out workspace/r3/c1/run_<name>.json > run_<name>.txt 2>&1
- R1 MAIN: OCC_ON=1 OCC_MARK=1 OCC_BONUS=1.
- R2 NOMARK: OCC_ON=1 OCC_MARK=0 OCC_BONUS=1.
- R3 SHUF: MAIN + OCC_SHUF=1.
B1 reference: success/collision numbers from workspace/r2/c3/run_main.json (same code path; S1 verifies flags-off equivalence). Per-level cells per flight for B1 do not exist. Before running, check (read-only) whether workspace/r3/c3/ holds a B1 run with per-flight logs whose join matches 1600/1600; if so use it. If not, report the B1 aggregate (r2/c3 log visited_eval, 176.2 cells per eval flight over all levels) against MAIN's all-level mean, compare per level only among MAIN/R2/R3, and mark the "-30% cells" prediction as "tested at aggregate level only". Do not run a fourth harness job.

### 4.4 Reports required
For each run: overall and per-level Success@3 (pooled and per seed), first-attempt success, attempts/flight, collisions/flight (overall and L8-10), cells per flight per level (join), L10 split by needs_descent (join), L8-10 pooled Success@3 per seed, held-out AUC per k vs steps (both heads), gate-open fraction, marks per flight, contradicted fraction, wall-clock, M_bump AUC / prog R2 / D checks. Paired differences MAIN-B1, MAIN-R2, MAIN-R3 per seed and pooled at L8-10. Records carry no canopy id: if harness/run.py evaluate() order (read only) shows flights ordered level-major by canopy index with 8 drones per canopy, cluster the bootstrap by canopy; else bootstrap over flights and label it optimistic.

### 4.5 Pre-declared decisions (pooled over seeds; L8-10 pooled = flight-weighted over levels 8, 9, 10)
- SUPPORTED: MAIN - B1 >= 0.08 at L8-10 pooled with the same sign on 3/3 seeds AND MAIN - R3 >= 0.05 (vision matters).
- Marking justified only if MAIN - R2 >= 0.03 at L8-10 pooled; otherwise recommend R2 as the simpler auditor-safe agent (if R2 itself meets the SUPPORTED rule).
- REFUTED: MAIN - B1 < 0.03 at L8-10 pooled, OR collisions/flight > 3, OR overall < 0.775 (B1 - 0.01). Also REFUTED as a vision claim if MAIN - R3 < 0.02, even if MAIN beats B1 (gain would be exploration noise, not seeing).
- Otherwise inconclusive: report effect and per-seed range.
- Mechanism falsifiers reported even if success rises: held-out C-head AUC at k=4 below 0.85 at 300k (O did not learn); contradicted fraction > 0.15; gate open < 25% of eval steps; cells per L8-10 flight not lower than R3's.
- Point predictions each reported met / not met: cells -30%, L8-10 first-attempt >= .18, L8 >= .75, L9 >= .40, L10 >= .10, overall >= .81, collisions <= 2.5. The stop bar (0.88 / 0.65) is claimed only if met.
- Most species-specific learned component (report explicitly): O's depth-to-line map. It is trained on axis-aligned canopies and its lines c + k*D[a] assume free space runs along lattice axes; the OOD species has tilted fronds and diagonal twigs, so a depth ray may be partly blocked obliquely and an axis line only half visible. Expect O's calibration (more contradicted marks) to shift first. Learned, measured safeguards: continual training of O in eval, the AUC gate, the contradiction valve. Second most: M_bump (shared with B1). The learned D and the lattice quantiser are species-independent.

## 5. MAJOR-RULE compliance table (write to COMPLIANCE.md together with B1's table)
| component | what it is | learned from own experience? | hand-coded direction / geometry? |
|---|---|---|---|
| O (150-128-128-96) | P(line of k motor-steps along motor a is free) from depth | yes: masked BCE on hindsight labels from own visits and bumps | no: which rays inform which motor/offset is learned; ray directions never used; motors are indices, never "up/left" |
| labels | visited set, bump set (episodic memory), keys | yes: outcomes of own moves; keys from learned D | no ray-to-map conversion; no A*/BFS |
| offsets k*D[a] | multiples of the LEARNED displacement table, rint quantiser | D learned (exact signed units recovered); quantiser disclosed (inherited) | no axes or 6-direction structure assumed |
| SEEN set | cells on O's predicted-free prefix | derived from learned O + learned D | Rule 3: not depth-rays-to-3D-map from known ray directions; it records learned predictions at lattice offsets and is read only through a count penalty (planning over a learned model is on the allowed list) |
| action bonus V(a) | expected count of unvisited, unseen predicted-free cells along motor a | learned O + experienced sets | no if-then on observations; a weighted term in the score |
| U extra term | same count at a candidate cell from its stored depth | same | no |
| gate (AUC, valve) | measured quality of O on held-out flights | yes: from own data | thresholds 0.85/0.80/0.15 are hand constants (disclosed); they gate use, never choose a direction |
| fallback R2 | no SEEN table, no marking | - | removes the only "memory of predictions" structure for the auditor |
| inherited from B1 | B_sa override, rint key, loop-erased replay | as in r2/c3 COMPLIANCE.md | disclosed there |
Hand constants disclosed: K=8, tau 0.8, w_seen 0.5, beta_v 1.0, w_u 1.0, gate values, emission caps, held-out 1/10.
Residual auditor risk: marking is planning over a learned model by composition; if the auditor objects, R2 is the submitted variant.

## 6. Pseudocode
```
# per row i, reset per flight: VIS, BLK, SEEN, PROC sets; cells{key: (...,depth)} from B1
act(obs, info):
  <B1 resets; replay target selection, with extra U term if gate open>
  o = O(obs[:, :150])                  # OCC_SHUF: O(obs[perm(active), :150])
  K[i,a] = longest prefix k=1..8 with C[a,k] >= tau      # running minimum
  for i in active & not replay & key[i] not in PROC[i]:
      SEEN[i] |= {key(rint(p + k*D[a])) : a, k <= K[i,a]};  PROC[i].add(key[i])   # shadow if gate closed
  if gate_open:
      NC' = NC + w_seen*[next_key in SEEN]       (if MARK)
      V   = count(unvisited & unseen cells along K)/8   (if BONUS)
      S   = B1 score with pen_c(NC') + beta_v*V
  else: S = B1 score
observe(...):
  <B1 updates>
  on bump: BLK[i].add(key(rint(p + D[a]))); if that key in SEEN: contradicted += 1
  on move: VIS[i].add(nk); if nk in SEEN and first visit: confirmed += 1
  at attempt end / flight end: emit_rows(i)      # section 2.2; held-out if flight % 10 == 9
  every 8 calls: if len(buf) >= 5000: 2 x Adam step, masked BCE, batch 1024
  every 400 calls: held-out AUC per k -> gate (hysteresis), valve
  flush log every 200 flights
emit_rows(i):
  for c in sampled cells: x[a,k] = key(rint(P_c + k*D[a]))
     y_P = 1 if x in VIS else 0 if x in BLK else -1
     y_C = 0 for k >= first blocked k; 1 if all j <= k visited; else -1
```

## 7. Deliverables for the worker
agent.py, runall.sh, run_{R1,R2,R3}.json/txt, log_*, analyze.py (join), RESULTS.md (smokes table, per-level tables, AUC vs steps, gate fraction, contradiction table, the decision rules applied literally), COMPLIANCE.md (section 5 plus B1's table), REFLECTION.md. Report no number not produced by a logged run.

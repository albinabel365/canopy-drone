# R3 / C1 RESULTS: learned occupancy model O + SEEN novelty on B1

All numbers come from logged runs: run_{MAIN,NOMARK,SHUF}.json/.txt (harness), log_*_s{0,1,2}.json (agent log), analysis_out.txt (analyze.py, full output incl. held-out AUC vs steps). Val split, seeds 0 1 2 (dev wirings), 300k budget, `--procs 3 --threads 1`, run sequentially by runall.sh. 1600/1600 flight join per seed for all three runs. B1 = r2/c3/run_main.json (outcomes); B1 per-flight cells from the r3/c3 B1 re-run R0 (read-only; identical pooled outcomes 0.7852, join 1.000).

## Verdict (decision rules of METHOD 4.5, applied literally)
- MAIN: **REFUTED**. MAIN-B1 at L8-10 = -0.050 (per seed -0.067, -0.046, -0.038; flight-bootstrap 95% CI [-0.083, -0.015], optimistic); overall 0.773 < 0.775 (REFUTED trigger); MAIN-R3 = -0.028 (< 0.02 trigger also holds). Collisions 2.54 <= 3 (no trigger).
- Marking justified? NO. MAIN-NOMARK at L8-10 = -0.101 (per seed -0.085, -0.110, -0.108); marking HURT.
- Vision control holds? NO. MAIN-SHUF = -0.028 at L8-10 (per seed -0.052, -0.013, -0.021): the shuffled-depth control did as well or better than MAIN.
- NOMARK (R2, action bonus only) vs B1: L8-10 +0.051 (per seed +0.019, +0.065, +0.071), below the 0.08 SUPPORTED bar, and no shuffle control was run for it, so it is not claimed as a vision effect and is not recommended as SUPPORTED.
- Stop bar (overall >= 0.88 and L10 >= 0.65): NOT met by any arm (MAIN 0.773 / 0.037).

## Overall (pooled over seeds; 1600 flights per seed)
| run | Success@3 | per-seed | L8-10 pooled | L8-10 per seed | L10 | coll/flight | attempts | train s / eval s per seed |
|---|---|---|---|---|---|---|---|---|
| B1 (r2/c3) | 0.785 | - | 0.332 | - | 0.046 | 2.32 | 1.59 | 183 / 283 |
| MAIN (OCC mark+bonus) | 0.773 | .772 .769 .777 | 0.282 | .281 .279 .285 | 0.037 | 2.54 | 1.60 | 154-177 / 308-372 |
| NOMARK (R2: bonus only) | 0.799 | .796 .802 .798 | 0.383 | .367 .390 .394 | 0.065 | 2.13 | 1.59 | 210-229 / 311-338 |
| SHUF (MAIN, shuffled depth at inference) | 0.781 | .790 .775 .779 | 0.310 | .333 .292 .306 | 0.050 | 2.45 | 1.61 | 146-173 / 429-480 |

## Per-level Success@3 / first-attempt / collisions per flight / attempts / cells per flight (pooled)
| L | B1 succ | MAIN succ | MAIN first | MAIN coll | MAIN att | MAIN cells | NOMARK succ | NOMARK first | NOMARK coll | NOMARK cells | SHUF succ | SHUF cells | B1 cells (R0) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.000 | 1.000 | 1.000 | 0.00 | 1.00 | 32 | .996 | .958 | 0.00 | 40 | 1.000 | 33 | 27 |
| 2 | 1.000 | 1.000 | 1.000 | 0.01 | 1.00 | 46 | .994 | .956 | 0.00 | 51 | 1.000 | 44 | 37 |
| 3 | 1.000 | 1.000 | .992 | 0.01 | 1.01 | 63 | .990 | .971 | 0.01 | 64 | 1.000 | 60 | 48 |
| 4 | .996 | .996 | .975 | 0.04 | 1.03 | 82 | .998 | .954 | 0.07 | 87 | .998 | 81 | 71 |
| 5 | .979 | .994 | .963 | 0.09 | 1.05 | 110 | .981 | .908 | 0.04 | 117 | .985 | 109 | 101 |
| 6 | .981 | .985 | .908 | 0.19 | 1.11 | 147 | .971 | .865 | 0.07 | 158 | .981 | 148 | 146 |
| 7 | .900 | .908 | .615 | 1.49 | 1.55 | 233 | .908 | .600 | 0.82 | 248 | .917 | 240 | 244 |
| 8 | .662 | .600 | .173 | 3.80 | 2.39 | 355 | .783 | .300 | 2.44 | 370 | .635 | 365 | 359 |
| 9 | .287 | .208 | .017 | 7.94 | 2.89 | 477 | .302 | .040 | 6.35 | 574 | .246 | 477 | 508 |
| 10 | .046 | .037 | .000 | 11.78 | 2.99 | 520 | .065 | .000 | 11.45 | 680 | .050 | 526 | 594 |
| all | .785 | .773 | .664 | 2.54 | 1.60 | 206.5 | .799 | .655 | 2.13 | 238.9 | .781 | 208.3 | 213.4 |

Per-seed per-level success for each run is in analysis_out.txt. L8 per seed: MAIN .600 .600 .600; NOMARK .769 .806 .775. B1 first-attempt L8/9/10 = .235/.033/.004 (r2/c3 run_main.json); B1 coll L8/9/10 = 3.31/6.94/11.23.

## L10 split by needs_descent (join)
| run | needs_descent (n=144) | no descent (n=336) |
|---|---|---|
| B1 | 0.007 | 0.062 |
| MAIN | 0.000 | 0.054 |
| NOMARK | 0.000 | 0.092 |
| SHUF | 0.007 | 0.068 |

## Learned model quality: O learns very well, but that did not translate into better search
Held-out (whole-flight, never trained on) C-head AUC at k=4 after 300k train steps: 0.997 / 0.997 / 0.998 (seeds 0/1/2) in MAIN; NOMARK 0.998/0.998/0.998; SHUF 0.997/0.998/0.998. The pointwise P head is lower and falls with k: MAIN seed 0 at 300k: k=1 .998, 2 .923, 4 .849, 8 .670. Time course (MAIN seed 0, C head, k=1/4/8): 25k: .67/.73/- ; 50k: .90/.90/-; 100k: .98/.96/.95; 200k: .98/.99/.99; 300k: 1.00/1.00/.99. Full AUC (and BCE and counts) per k, both heads, at 10k/25k/50k/100k/200k/300k train steps and every 25k eval steps are in the agent logs (log_*.json -> occ.ckpts); analysis_out.txt prints a subset.
Per-k held-out label counts (C head, seed 0, MAIN, end of eval) npos/nneg: k=1 26485/210, k=2 13055/415, k=4 5249/690, k=8 789/935. Caveat: negatives are scarce (the drone rarely bumps), so AUC rests on a few hundred bump labels; "free vs blocked, pooled over motors" is not the same as "which pocket is dead".
Gate (g = mean C-AUC at k=1,2,4,8; open at 0.85): opened between 25k and 50k train steps in all seeds; open fraction of train steps 0.869/0.875/0.858 (MAIN), 1.000 of eval steps. Never closed again.
Marks per flight: MAIN 930-987 (train), 1333-1356 (eval); NOMARK shadow marks (unused for decisions) 1126-1146 / 1483-1543; SHUF 1150-1223 / 1645-1683.
Contradicted fraction of resolved SEEN marks: MAIN 0.013/0.012/0.011 overall (gate-open 0.012; shadow/closed 0.047-0.078; by k 0.012 at k=1 down to 0.007 at k=8); SHUF 0.028/0.026/0.026 (shuffle doubles contradictions, so the control is genuinely degraded); valve never tripped. VIS/BLK inconsistency count 0 in every run.
B1 component checks (no regression): M_bump held-out AUC at 300k 0.996-1.000 (MAIN), prog R2 1.000; D recovered as exact signed unit vectors in every seed (counts ~4e4-1.4e5 per motor; see D in each log).

## Mechanism falsifiers (reported although the main claim is refuted)
- C-head AUC at k=4 below 0.85 at 300k: NOT triggered (0.997).
- Contradicted fraction > 0.15: NOT triggered (0.012).
- Gate open < 25% of eval steps: NOT triggered (100%).
- Cells per L8-10 flight not lower than R3's: TRIGGERED. MAIN 451 vs SHUF 456 (-1%, equal within noise).

## Point predictions
| prediction | result | met? |
|---|---|---|
| cells per L8-10 flight -30% vs B1 | MAIN 451 vs B1 487 (-7.4%, per-level join with the R0 B1 re-run); all-level 206.5 vs 213.4 (-3%); NOMARK +11% | NOT met |
| L8-10 first-attempt >= .18 | MAIN .063 (B1 ~.091); NOMARK .113 | NOT met |
| L8 >= .75 | MAIN .600 (NOMARK .783) | NOT met (MAIN) |
| L9 >= .40 | MAIN .208 (NOMARK .302) | NOT met |
| L10 >= .10 | MAIN .037 (NOMARK .065) | NOT met |
| overall >= .81 | MAIN .773 (NOMARK .799) | NOT met |
| collisions <= 2.5 | MAIN 2.54 (NOMARK 2.13) | NOT met (marginal) |

## Paired differences (L8-10 pooled; per-seed rate differences). Bootstrap over flights is optimistic: 8 drones share a canopy, records carry no canopy id, and eval order is completion order so flights are not paired across runs.
MAIN-B1 -0.050 [-0.067 -0.046 -0.038]; MAIN-NOMARK -0.101 [-0.085 -0.110 -0.108]; MAIN-SHUF -0.028 [-0.052 -0.013 -0.021]; NOMARK-B1 +0.051 [+0.019 +0.065 +0.071].
Overall: MAIN-B1 -0.012; MAIN-NOMARK -0.026; MAIN-SHUF -0.008.

## Most species-specific learned component (METHOD 4.5)
O's depth-to-line map (axis-aligned free lines c + k*D[a]); its calibration (contradicted marks) would shift first on tilted-frond canopies. Learned, measured safeguards: continual training of O in eval, the AUC gate, the contradiction valve. In val data the gate and valve never intervened, so they are untested as protections. Second: M_bump. Learned D and the lattice quantiser are species-independent.

## Smokes (4 of 4 used; seed 0, 60k, levels 3 6 9, n_per_level 4, --procs 1 --threads 1, never L10)
| id | what | result |
|---|---|---|
| S1 | new agent.py, OCC_ON=0 | per-level success .812/.875/.250, overall .646, coll 24.33, att 2.02: IDENTICAL to S2 on every printed field |
| S2 | r2/c3/agent.py C3_MODE=main (B1 reference; r2/c3/smoke2.json used n_per_level 2, so it was NOT usable) | same numbers; flags-off equivalence confirmed |
| S3 | MAIN | crashed in _select (bug: reshape of the 96 logits used [:,1] before reshaping to 2x6x8); no result |
| S4 | MAIN after that bug fix only | .844/.906/.156, overall .635, coll 33.35 (+37% vs B1 24.33: exceeds the +25% smoke criterion; constants not changed, per instructions); 192 s wall (B1 126 s) -> full runs took ~8-9 min (MAIN), ~9 (NOMARK), ~11 (SHUF) incl. training and eval at 3 procs; gate open by 50k, held-out C AUC .90 at 50k and .98 at eval 25k, contradicted 5-9% in that smoke |

## Deviations from METHOD.md
1. Marking vs scoring order: in act(), marks for a cell are written AFTER that call's action scores are computed (not before, as in the pseudocode order). Reason: marking first would add the SEEN penalty to the next cell of every predicted-free line and zero V for the current cell's own lines, contradicting hypothesis (ii). The alternative order was not run. If the other order was intended, MAIN does not cover it.
2. Valve needs >= 500 resolved marks before it can act (spec has no minimum). Never mattered (never tripped).
3. No held-out rows exist at the 10k checkpoint, so the first AUC is at 25k.
4. Replay records (log "replays") are not written when OCC_ON=1. Flight tuple has a 9th element, len(VIS). "cells" = len(Ncell) (B1's definition; same as r3/c3 R0 "cells_visited").
5. B1 per-flight cells come from the r3/c3 R0 re-run (read only), not from a run of mine. No fourth harness job was run.
6. OCC_SHUF: depth of active rows is cyclically permuted (a derangement) at inference only; training buffer and gate use true data.
7. Wall-clock: the three sequential harness runs took about 45 min on the shared CPU, so the job exceeded the ~45 min cap.

## Raw observations
- O is accurately learned (held-out C AUC ~0.997 at all k) and calibrated (1.2% contradicted marks), yet MAIN is WORSE than B1 at L8-10, and the shuffled-depth control is equal or better, so MAIN's effect is not a vision effect. The SEEN term (0.5 per marked next cell, through log1p and beta=2) acts as a generic "avoid cells on lines I was shown" penalty; at L8-10 it coincides with more collisions (L8 3.80 vs B1 3.31) and lower first-attempt success.
- The action bonus alone (NOMARK) gave +5.1 points at L8-10 and fewer collisions (L8 2.44 vs 3.31) but more cells (+11%) and lower first-attempt success at easy levels (.958 at L1 vs 1.000): consistent with more tentative exploration, not shown to be vision-driven (no shuffle control for NOMARK).
- needs_descent flights at L10 remain 0/144 in MAIN and NOMARK.

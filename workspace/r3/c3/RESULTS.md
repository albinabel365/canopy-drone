# R3 / C3 RESULTS: confirmation and evidence package for B1 (val, seeds 0 1 2, dev wirings, 300k drone-steps unless stated)

Code: `workspace/r3/c3/agent.py` (r2/c3 + flags ABL_MEMORY, ABL_PRICING, CURR_MAXLEVEL, EVAL_DEPTH_NOISE + per-flight JSONL log).
Analysis: `analysis.py` -> `analysis_out.txt` (all tables below are copied from it). Raw: `run_R*.json`, `log_R*_s*.jsonl`, `log_R*_s*.json`.
Nothing was tuned, no run was repeated to improve a result, no threshold moved. R0-R5 each run exactly once.

## Plumbing smokes (seed 0, 20k steps, levels 3/6/9, n_per_level 2)
- (i) no flags: success L3 0.625, L6 0.562, L9 0.0, all 0.396, collisions 47.33, attempts 2.46 = identical to r2/c3 smoke1 (0.396 / 47.33 / 2.458). Default unchanged.
- (ii) all flags set: no crash; JSONL + json logs populated (55 flights logged incl. 48 eval). "L9 gets 0 training flights" cannot be read from the agent log (info has
  no level field; only 7 training flights in 20k steps); verified instead by calling `curriculum()` directly: weights [1,1,1,1,.3,.3,.2,0,0,0] before 50k and
  [.8,...,.8,0,0,0] after (levels 8,9,10 = 0; the harness accepts zero weights).

## Headline (R0 = B1 re-run)
overall Success@3 **0.785** (seeds 0.790 / 0.783 / 0.782), L10 **0.046**, collisions/flight 2.32, attempts 1.59.
Reproduces r2/c3 run_main (0.785). **The pre-registered val stop bar (overall >= 0.88 AND L10 >= 0.65) is NOT met.**

| level | R0 succ [95% flight-bootstrap CI] | first-attempt | coll/flight | attempts | per-seed |
|---|---|---|---|---|---|
| 1 | 1.000 [1.000,1.000] | 0.998 | 0.00 | 1.00 | 1.000 1.000 1.000 |
| 2 | 1.000 [1.000,1.000] | 0.998 | 0.02 | 1.00 | 1.000 1.000 1.000 |
| 3 | 1.000 [1.000,1.000] | 0.996 | 0.01 | 1.00 | 1.000 1.000 1.000 |
| 4 | 0.996 [0.990,1.000] | 0.979 | 0.07 | 1.03 | 1.000 0.988 1.000 |
| 5 | 0.979 [0.967,0.990] | 0.963 | 0.11 | 1.06 | 0.981 0.981 0.975 |
| 6 | 0.981 [0.969,0.992] | 0.896 | 0.22 | 1.13 | 0.969 0.994 0.981 |
| 7 | 0.900 [0.873,0.927] | 0.562 | 1.23 | 1.63 | 0.906 0.894 0.900 |
| 8 | 0.662 [0.619,0.704] | 0.235 | 3.31 | 2.26 | 0.719 0.619 0.650 |
| 9 | 0.287 [0.248,0.327] | 0.033 | 6.94 | 2.80 | 0.269 0.319 0.275 |
| 10 | 0.046 [0.027,0.065] | 0.004 | 11.23 | 2.97 | 0.056 0.037 0.044 |
| all | 0.785 [0.779,0.792] | - | 2.32 | 1.59 | 0.790 0.783 0.782 |

## All runs: per-level Success@3 (pooled over seeds)
| level | R0 B1 | R1 no-memory | R2 no-pricing | R3 curr<=7 | R4 100k | R5 eval noise |
|---|---|---|---|---|---|---|
| 1 | 1.000 | 0.875 | 1.000 | 1.000 | 1.000 | 1.000 |
| 2 | 1.000 | 0.750 | 1.000 | 1.000 | 0.996 | 0.998 |
| 3 | 1.000 | 0.625 | 1.000 | 1.000 | 0.998 | 0.996 |
| 4 | 0.996 | 0.425 | 1.000 | 1.000 | 0.992 | 0.992 |
| 5 | 0.979 | 0.221 | 0.979 | 0.981 | 0.975 | 0.956 |
| 6 | 0.981 | 0.090 | 0.977 | 0.985 | 0.975 | 0.946 |
| 7 | 0.900 | 0.006 | 0.917 | 0.902 | 0.879 | 0.752 |
| 8 | 0.662 | 0.000 | 0.681 | 0.700 | 0.658 | 0.448 |
| 9 | 0.287 | 0.000 | 0.267 | 0.267 | 0.227 | 0.100 |
| 10 | 0.046 | 0.000 | 0.052 | 0.052 | 0.046 | 0.002 |
| all | 0.785 | 0.299 | 0.787 | 0.789 | 0.775 | 0.719 |
| coll/flight | 2.32 | 47.08 | 13.77 | 2.33 | 7.19 | 36.06 |
| attempts | 1.59 | 2.46 | 1.58 | 1.58 | 1.63 | 1.73 |
| L6-10 | 0.575 | 0.019 | 0.579 | 0.581 | 0.557 | 0.450 |
| L8-10 | 0.332 | 0.000 | 0.333 | 0.340 | 0.310 | 0.183 |

Per-seed overall: R1 0.303/0.301/0.294; R2 0.784/0.791/0.787; R3 0.788/0.791/0.787; R4 0.770/0.782/0.771; R5 0.723/0.716/0.718.
Collisions/flight by level for L8/L9/L10: R0 3.3/6.9/11.2; R1 78.5/137.7/196.8; R2 13.7/33.8/86.1; R3 3.0/7.0/11.7; R4 11.0/23.0/30.4; R5 54.8/102.1/154.3.

## Paired differences vs R0 (variant - R0): per-seed mean [min,max]; sc = same sign in all 3 seeds; CI = flight-bootstrap 95% of the pooled difference
CI is UNPAIRED (records are in completion order, which differs between runs, so flights cannot be paired by index). Records carry no canopy id:
canopy-clustered CIs are impossible and flight-level CIs are optimistic (8 drones share a canopy). No canopy ids were invented.
| run | all | L1-7 | L6-10 | L8-10 | L10 |
|---|---|---|---|---|---|
| R1 | -0.486 [-0.489,-0.482] sc, CI [-0.497,-0.474] | -0.552 [-0.560,-0.546] sc | -0.556 [-0.562,-0.551] sc, CI [-0.571,-0.542] | -0.332 [-0.348,-0.323] sc | -0.046 [-0.056,-0.037] sc |
| R2 | +0.002 [-0.006,+0.008] CI [-0.008,+0.012] | +0.002 [-0.001,+0.007] | +0.003 [-0.012,+0.012] CI [-0.016,+0.022] | +0.001 [-0.019,+0.015] CI [-0.028,+0.032] | +0.006 [-0.006,+0.025] |
| R3 | +0.004 [-0.002,+0.008] CI [-0.006,+0.014] | +0.002 [-0.002,+0.004] | +0.006 [-0.005,+0.014] CI [-0.013,+0.024] | +0.008 [-0.002,+0.019] CI [-0.019,+0.035] | +0.006 [-0.006,+0.025] |
| R4 | -0.011 [-0.020,-0.001] sc, CI [-0.020,-0.000] | -0.006 [-0.012,+0.002] | -0.018 [-0.034,-0.004] sc, CI [-0.037,+0.002] | -0.022 [-0.040,-0.006] sc, CI [-0.049,+0.008] | +0.000 [-0.025,+0.019] |
| R5 | -0.066 [-0.068,-0.064] sc, CI [-0.076,-0.056] | -0.031 [-0.032,-0.030] sc | -0.126 [-0.129,-0.124] sc, CI [-0.146,-0.107] | -0.149 [-0.154,-0.140] sc, CI [-0.176,-0.122] | -0.044 [-0.056,-0.037] sc, CI [-0.065,-0.025] |

## Section 2 verdicts (thresholds applied mechanically)
| claim | rule | measured | verdict |
|---|---|---|---|
| (a1) visit memory | L6-10 drop >= 0.10 | drop +0.556 (L6-10 0.575 -> 0.019) | PASS |
| (a2) pricing, directive | L6-10 drop >= 0.10 | drop -0.003 | FAIL |
| (a2') pricing proper | coll/flight >= 2x AND abs(overall change) <= 0.02 | coll x5.95 (2.32 -> 13.77), overall +0.002 | PASS |
| (a3) retry resumption (r2/c3 run_off, not rerun) | L6-10 drop >= 0.10 | L6-10 drop +0.083; L8-10 drop +0.129 | FAIL |
| (b) extrapolation | L8-10 loss <= 0.05 AND abs(L1-7 change) <= 0.02 | loss -0.008 (a gain); L1-7 change +0.002 | PASS |
| (c) quick learning | overall(100k) >= 0.95 x overall(300k) | ratio 0.986 (0.775 / 0.785) | PASS |
| (d) visual shift | overall drop <= 0.05 | drop +0.066 (L6-10 drop +0.126; coll/flight 2.32 -> 36.06) | FAIL |
| (e) failures = search timeouts | >= 70% of failed L8-10 flights discovering AND abs(fail(L10 nd) - fail(L10 no-nd)) <= 0.10 | discovering 0.78 (752/962); fail nd 0.993 vs no-nd 0.938 (diff 0.055) | PASS |
| repro | abs(overall diff) <= 0.01 | R0 0.785 vs r2 0.785 | PASS |

Weak spot as flagged in advance: ABL_MEMORY also removes the price multiplier; R2 isolates the multiplier (no success effect), so the R1 collapse is due to the novelty/try terms.
(a2) FAIL at the directive threshold is reported next to (a2') PASS; neither swapped.

## L10 needs-descent split (R0): needs-descent n=144, success 0.007; no-descent n=336, success 0.062. (R3: 0.000 / 0.074.)

## Failure-type split (R0, failed flights; discovering = >= 1 new cell in the last 100 steps of the final attempt)
| group | failed n | discovering | saturated | mean n_open_final |
|---|---|---|---|---|
| L1-7 | 69 | 63 (0.91) | 6 | 227.0 |
| L8-10 | 962 | 752 (0.78) | 210 | 221.4 |
| L10 needs-descent | 143 | 95 (0.66) | 48 | 224.9 |
| L10 no-descent | 315 | 224 (0.71) | 91 | 213.5 |

Cells/flight at L8/9/10: 359 / 508 / 594; replays/flight 1.26 / 1.80 / 1.97; replay aborts were 0.00 in every run (every replay arrived, as in r2/c3: 1041/1041).
n_open_final is about 220 on failed flights in R0, so a failed flight mostly ran out of step budget while open actions remained. In R1 (no memory), failures at L8-10 are 91% saturated (mean 35 cells visited): without novelty the agent loops.

## 100k as percent of 300k (success): L1-8 98-100%, L9 79% (0.227/0.287), L10 100% (0.046/0.046); overall ratio 0.986.
Learning curve (R0, 3 seeds; step: bump AUC / prog R2): 10k 0.73-0.79 / 0.40-0.52; 25k 0.86-0.88 / 0.85-0.89; 50k 0.93-0.97 / 0.98-0.99; 100k 0.98-0.99 / 0.99-1.0;
200k 0.99-1.0 / 1.0; 300k 0.997-1.0 / 1.0. D converged to an exact signed permutation matrix in all 3 seeds (a different one per wiring seed).
Caveat for R4: the 60k anneal and 50k curriculum phase are absolute steps (same agent, less data, not retuned).

## Extrapolation (R0 vs R3; L8-10 never trained in R3; eval on all levels, continual learning on)
L8 0.662 vs 0.700; L9 0.287 vs 0.267; L10 0.046 vs 0.052; collisions/flight L8 3.3 vs 3.0, L9 6.9 vs 7.0, L10 11.2 vs 11.7. No difference beyond noise.

## Wall-clock (3 procs in parallel per run; seeds in parallel; CPU shared with the other workers)
| run | train s (per seed) | eval s (per seed) | total wall s |
|---|---|---|---|
| R0 | 185/186/185 | 335/329/321 | 541 |
| R1 | 195/198/199 | 256/255/195 | 471 |
| R2 | 110/99/121 | 261/204/271 | 469 |
| R3 | 166/173/173 | 159/136/168 | 358 |
| R4 | 75/72/69 | 202/151/191 | 329 |
| R5 | 100/124/86 | 388/407/342 | 579 |
Times depend on CPU sharing with other workers, so they are not a clean cost comparison.
Join: all 6 runs matched 4800/4800 (steps, success) pairs (fraction 1.0000; threshold 0.995).

## Deviations from METHOD.md (all reported)
1. 7-run plan vs the generic 3-run limit: followed the METHOD/principal directive; ran R0-R5 (6 runs). **R6 (C1xC2 merge): skipped: precondition not met** (workspace/r3/c1 and r3/c2 do not exist).
2. Paired-bootstrap CI not possible: eval flights are recorded in completion order, which differs across runs. Used an unpaired flight-level bootstrap for contrasts (conservative).
3. Smoke (ii) L9 check done on `curriculum()` weights directly (the agent cannot see the level). Smoke (i) was compared with the r2/c3 smoke1 numbers (assumed identical arguments: seed 0, 20k, n_per_level 2, levels 3 6 9); the numbers matched exactly.
4. disc_last100 counts first visits to cells within the flight (the cell dict persists across attempts), with step index measured in the final attempt; JSONL steps = total flight steps across attempts (matches harness `steps`).
5. R4 was run with a 100k budget and no retuning, as specified. Smoke (i) ran without LWM_LOG.
6. The job exceeded the ~45 min wall-clock cap (6 sequential runs, about 55 min of compute plus plumbing); no run was dropped.

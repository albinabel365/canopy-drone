# R2 / C3 RESULTS: retry resumption by loop-erased replay (on B0 with collision-pricing fix)

All numbers are from logged runs: run_<name>.json / run_<name>.txt (harness) and log_<name>_s{0,1,2}.json (agent log).
Val split only, dev wirings 0,1,2 (seeds 0 1 2), 300k budget, `--procs 3 --threads 1`. Runs executed sequentially (main, randtarget, off) via runall.sh.
agent.py = copy of workspace/r1/c1/lwm_dfs.py, beta=2 and form=log hard-coded, plus the collision-pricing fix and the C3 resumption memory (env C3_MODE=main|randtarget|off).

## Smokes (2 of the 4 allowed used; both seed 0, levels 3/6/9, never L10)
1. 20k steps, n_per_level 2: ran; printed info.keys(): act: active,new_attempt,new_flight,slot; observe adds active_before,attempt_failed,collided,flight_done,reached. There is NO per-flight level field, so agent-side per-level replay stats are not derivable (see Deviations). 76 s wall.
2. 60k steps, n_per_level 2, LWM_LOG on: 197 replays logged (train 154, eval 43), 0 aborts, mean replay length 106. Abort rate 0% (<5% target), no change needed. w_n, w_l not tuned.

## Overall (val, 3 seeds, 1600 flights per seed; 160 per level pooled)
| run | Success@3 overall | per-seed overall | L10 Success@3 | coll/flight | attempts/flight | train s per seed | eval s per seed |
|---|---|---|---|---|---|---|---|
| R1 MAIN | 0.785 | .790 .783 .783 | 0.046 | 2.32 | 1.59 | 183/186/184 | 287/281/278 |
| R2 randtarget | 0.755 | .757 .751 .759 | 0.013 | 2.35 | 1.60 | 244/237/386 | 213/212/215 |
| R3 off (B0+fix) | 0.745 | .746 .747 .743 | 0.004 | 2.50 | 1.61 | 80/80/67 | 175/135/137 |

Stop bar (overall >= 0.88 AND L10 >= 0.65): NOT met by any run. Given PPO baseline: 0.192 overall.

## Per-level Success@3 (pooled; per-seed in brackets where informative)
| L | MAIN | randtarget | off |
|---|---|---|---|
| 1 | 1.000 | 1.000 | 1.000 |
| 2 | 1.000 | 1.000 | 1.000 |
| 3 | 1.000 | 1.000 | 1.000 |
| 4 | .996 | 1.000 | 1.000 |
| 5 | .979 | .985 | .985 |
| 6 | .981 | .983 | .990 |
| 7 | .900 [.906 .894 .900] | .844 [.856 .831 .844] | .867 [.875 .869 .856] |
| 8 | .662 [.719 .619 .650] | .573 [.575 .537 .606] | .510 [.531 .512 .487] |
| 9 | .287 [.269 .319 .275] | .156 [.150 .163 .156] | .094 [.081 .100 .100] |
| 10 | .046 [.056 .037 .044] | .013 [.013 .013 .013] | .004 [0 .006 .006] |

## First-attempt success, conditional attempts-2-3 success, collisions, attempts
cond = (success - first_attempt)/(1 - first_attempt), derived from harness pooled numbers.
| L | MAIN first | MAIN cond | MAIN coll | MAIN att | R2 first | R2 cond | R2 coll | R3 first | R3 cond | R3 coll | R3 att |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 7 | .562 | .771 | 1.23 | 1.63 | .577 | .631 | 1.48 | .604 | .663 | 1.44 | 1.62 |
| 8 | .235 | .559 | 3.31 | 2.26 | .240 | .438 | 3.57 | .235 | .360 | 4.01 | 2.37 |
| 9 | .033 | .263 | 6.94 | 2.80 | .025 | .135 | 7.33 | .035 | .060 | 8.05 | 2.90 |
| 10 | .004 | .042 | 11.23 | 2.97 | .000 | .013 | 10.65 | .000 | .004 | 11.09 | 3.00 |

L1-L6, all runs: first-attempt .89-1.00, coll/flight 0.00-0.23 (MAIN L6: first .896, coll .22).

L8-L10 pooled (flight-weighted):
| run | Success@3 [per seed] | first-attempt | cond attempts 2-3 | coll/flight |
|---|---|---|---|---|
| MAIN | 0.332 [.348 .325 .323] | 0.091 | 0.265 | 7.16 |
| randtarget | 0.247 [.246 .238 .258] | 0.088 | 0.174 | 7.19 |
| off | 0.203 [.204 .206 .198] | 0.090 | 0.124 | 7.71 |

## Attempt-1 collision split (EVAL, summed over 3 seeds)
(a) chosen action had Bsa>0 / (b) pb>=0.5 chosen / (c) pb<0.5 yet bumped / total
| run | a | b | c | total | per flight (4800 flights) |
|---|---|---|---|---|---|
| MAIN | 0 | 86 | 4945 | 5031 | 1.05 |
| randtarget | 0 | 107 | 4678 | 4785 | 1.00 |
| off | 0 | 85 | 4343 | 4428 | 0.92 |

(a) is 0 by construction of the Bsa override. TRAIN totals (a/b/c/total): MAIN 31/330/21669/22955; randtarget 28/281/19869/21103; off 30/279/19382/20616. Nearly all collisions are type (c): the bump model predicted "free" and was wrong.
Collisions per flight overall: MAIN 2.32, randtarget 2.35, off 2.50 (<= 4, safety OK). Replay did not raise L8-L10 collisions (7.16 vs 7.71 off).

## Replay statistics (EVAL phase; per-level not derivable)
| | MAIN | randtarget |
|---|---|---|
| attempts with a replay (eval) | 1671 (in 984 flights) | 1692 (in 954 flights) |
| arrived / aborted | 1671 / 0 | 1692 / 0 |
| abort rate | 0.0% | 0.0% |
| mean replay length (moves), median | 137.6, 136 | 87.6, 78 |
| mean of (replay length / steps of that attempt) | 0.41 | 0.25 |
| longest eval attempt seen (empirical) | 824 steps | 824 steps |
| mean U terms of chosen target (z(G), n_open term, -length term) | 1.90, 0.79, -0.36 | random target: -0.00, 0.57, -0.23 |
| fraction of unfiltered cell pool with n_open>=1 | 0.538 | 0.539 |

TRAIN phase: MAIN 1365 replays, 0 aborts, mean length 122.9; randtarget 1414 replays, 0 aborts, mean 81.4.
Mean cells visited per eval flight (mean over seeds): MAIN 176.2, randtarget 197.1, off 227.4.
MAIN eval flights with at least one replay: 984 total; 297 succeeded on attempt 2, 127 on attempt 3, 560 failed after 3 attempts.
L10 split by descent-needed: the harness reports needs_descent=0.30 at L10 but no per-split success in the JSON, so NOT derivable.

## Model checkpoints (no regression vs B0)
Bump AUC at 300k: MAIN .997/.999/1.000, randtarget .988/.996/.995, off .995/.995/.998 (seeds 0,1,2 vary in order, see logs). prog R2 at 300k >= .997 everywhere. D is an exact signed permutation matrix in all 9 runs.

## Decision rules (applied mechanically)
- H_resume: MAIN - R3 at L8-10 pooled = 0.332 - 0.203 = +0.129 (>= 0.10); per-seed +.144, +.119, +.125 (same sign on all 3). SUPPORTED.
- H_target: MAIN - R2 = 0.332 - 0.247 = +0.085 (>= 0.05). SUPPORTED. (R2 - R3 = +0.044: random-candidate resumption also helps, less.)
- Point predictions: L8 >= .70 NOT MET (.662). L9 >= .30 NOT MET (.287). L10 >= .15 NOT MET (.046). Conditional attempts-2-3 success at L8-10 >= .25 MET (.265; off .124).
- Stop bar (0.88 / 0.65): NOT claimed (0.785 / 0.046).
- Safety: coll/flight 2.32 <= 4 OK; L8-10 collisions not raised.
- Pre-declared failure modes: abort rate 0% (not occurred); replay length / own attempt steps 0.41 (borderline over the 0.40 line) but 0.17 of the longest observed attempt (824); attempts-2-3 success rose vs R3 (+0.14), so not "unchanged".

## Deviations / disclosures
- R3 was run fresh: workspace/r2/c1 does not exist and r1/c1 B0 differs (beta=1, no pricing fix).
- CPU was shared with other collaborators, so train/eval seconds are noisy (randtarget seed 2 train 386 s). Treat as indicative.
- Per-level replay stats could not be produced: info has no level field. A logging-only start-goal-distance proxy (d0) turned out constant across flights, so it is useless; it feeds no decision.
- "replay length / attempt step limit": limit not visible to the agent; used (a) steps of the same attempt and (b) the empirical max eval attempt (824), both labelled empirical.
- Agent-log flight counters (n_flights_*) reflect the last periodic write and are not reported.
- A target equal to the start cell is logged as an "arrived" replay of length 0 (not separately counted).
- Replay never starts during the first 3000 random-action training steps.
- Conditional numbers derived from harness pooled values (rounded in JSON).
- Smokes: 2 used (of 4 allowed).

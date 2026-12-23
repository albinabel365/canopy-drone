# R2/C1 RESULTS: B0 collision-priced LWM-DFS + hindsight Q_H (val split, wirings 0,1,2, 300k steps)

B0 file for C2/C3: c:/Work/claude_code/medium_articles/canopy/workspace/r2/c1/lwm_b0.py (agent.py re-exports make_agent).
Defaults in file: beta=2, LWM_BUMPK=1.3 (declared fallback bump price lam*(1+1.3*beta*log1p(Nmax))), LWM_QH=0 = B0 alone.
Raw: results_R{1,2,3}.json, run_R*.txt, log_R*_s*.json; summarised with summ2.py (python summ2.py R1 R2 R3).

## Runs
R1 = LWM_QH=0 (B0). R2 = LWM_QH=1 (MAIN). R3 = LWM_QH=1 LWM_QH_NODEPTH=1.

## Success@3 (pooled over 3 seeds)
| level | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | ALL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R1 | 1.000 | 1.000 | 1.000 | 1.000 | 0.983 | 0.988 | 0.875 | 0.481 | 0.094 | 0.006 | 0.743 |
| R2 | 0.996 | 0.994 | 0.998 | 0.998 | 0.975 | 0.983 | 0.846 | 0.421 | 0.060 | 0.008 | 0.728 |
| R3 | 0.998 | 0.998 | 0.998 | 1.000 | 0.971 | 0.981 | 0.790 | 0.400 | 0.052 | 0.004 | 0.719 |

Per-seed overall: R1 .740/.745/.743, R2 .733/.716/.734, R3 .719/.725/.713.

## Collisions per flight
| level | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | ALL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R1 | .006 | .015 | .033 | .067 | .083 | .223 | 1.40 | 3.61 | 7.29 | 10.49 | 2.32 |
| R2 | .012 | .008 | .054 | .075 | .258 | .263 | 1.47 | 3.89 | 7.81 | 11.85 | 2.57 |
| R3 | .000 | .015 | .037 | .098 | .183 | .244 | 1.50 | 3.68 | 7.47 | 11.00 | 2.42 |

## Attempts per flight
R1: 1.00 1.00 1.00 1.03 1.06 1.11 1.59 2.35 2.90 2.99 | R2: 1.04 1.07 1.04 1.04 1.15 1.19 1.70 2.48 2.92 3.00 | R3: 1.05 1.05 1.04 1.06 1.17 1.22 1.84 2.51 2.93 3.00

## First-attempt success
R1: 1.000 .998 1.000 .981 .958 .906 .608 .258 .031 .002 | R2: .971 .954 .969 .967 .896 .852 .546 .192 .031 .000 | R3: .963 .958 .965 .954 .881 .825 .467 .179 .021 .002

## Cells visited per eval flight (by level)
Joined by flight order to harness records. Agent logs are written only every 2000 calls, so the join is a PREFIX of the eval flights (R1 seed0 1322/1600, seed1 1177/1600, seed2 1598/1600; R2/R3 >=1590/1600). R1 is therefore biased low (missing flights are the last-finishing ones), so the R2-vs-R1 cells comparison is unreliable, in R1's favour.
| level | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| R1 | 29.6 | 38.3 | 50.5 | 72.1 | 105.9 | 155.0 | 304.8 | 518.4 | 716.7 | 833.9 |
| R2 | 36.6 | 51.4 | 61.4 | 80.3 | 127.2 | 179.7 | 379.5 | 686.3 | 980.2 | 1211.8 |
| R3 | 39.7 | 52.7 | 65.4 | 91.9 | 141.7 | 197.7 | 421.6 | 695.4 | 988.7 | 1226.5 |

## L10 split by needs_descent (from output records; 144 descent / 336 non-descent flights pooled)
R1: descent 0.000, no-descent 0.009. R2: 0.014 / 0.006. R3: 0.000 / 0.006. L10 is ~0 everywhere.

## Q_H quality: held-out qh_r2 vs step (seeds 0/1/2)
R2: 10k .055/.048/.002; 25k .049/-.039/-.004; 50k .072/.143/.102; 100k .173/.215/.187; 200k .211/.215/.144; 300k .234/.251/.138. Gate opened at step 73213 / 34891 / 56741.
R3 (compass only): 10k -.67/-.66/-.79; 25k -.08/-.18/-.13; 50k .049/.052/.053; 100k .134/.205/.179; 200k .160/.058/.088; 300k .169/.164/.188. Gate 73213/72136/78548.
R2 minus R3 qh_r2 at 300k: +.065/+.087/-.050 (mean +.034 < 0.10): vision not informative for the model by the pre-set criterion.
prog_as_predictor_r2 (M_prog*H vs y) is hugely negative (-6 to -44) in both runs: M_prog predicts mean per-step progress (~0.43) which scaled by 24 overshoots best-prefix returns, so this comparator is not a meaningful R^2 benchmark; it only shows the two targets are different quantities.
mean|Qhat/H| ~0.06-0.08 vs mean|prog_hat| ~0.43 (about 6x smaller), so at alpha_eff=0.7 the blend is roughly 0.3*prog_hat plus a small Q_H term: Q_H has little steering amplitude.

## Bump cause split (eval phase; counts from last periodic log write, not all eval steps)
| run | seed 0/1/2: A (pb'>=0.5 chosen) | B (pb'<0.2) | C (0.2-0.5) | D (B_sa>0) |
|---|---|---|---|---|
| R1 | 6/6/5 | 222/223/233 | 3021/2895/3210 | 0/0/0 |
| R2 | 0/0/0 | 245/392/678 | 3317/3981/3720 | 0/0/0 |
| R3 | 0/0/0 | 372/386/350 | 3501/3600/3421 | 0/0/0 |

About 93% of bumps are in bucket C (model said 0.2-0.5 blocked, move chosen anyway). (A)+(D) < 1% of bumps: the priced-blocked-move channel is gone; remaining collisions are first-visit exploratory tries. Re-anchor fraction 0.18-0.21.

## Wall clock
R1: train 428/415/237 s, eval 205/198/198 s (825 s total; likely inflated by shared-CPU load from other workers). R2: train 92/103/94, eval 310/316/325 (439 s total). R3: train 113/107/96, eval 245/237/288 (400 s total). All runs under 15 min, so act() loops were not merged; overhead vs r1 is not measurable given contention.

## Paired differences (3 seeds, same canopies and wirings)
R2-R1 per level: -.004 -.006 -.002 -.002 -.008 -.004 -.029 -.060 -.033 +.002; L8/L9 mean -0.047 (per seed -.013/-.106/-.022); overall -0.015. Negative in all 3 seeds at L7 and L8.
R2-R3 per level: +.002 +.004 0 +.002 -.004 -.002 +.056 +.021 +.008 -.004; L8/L9 mean +0.015 (per seed +.044/-.044/+.044); sign-consistent only at L7.
R3-R1 L8/L9 mean -0.061 (all seeds negative).
Canopy bootstrap not possible: harness records carry no canopy id (keys: level, kind, success, attempts, collisions, first_attempt_collisions, steps, oracle, needs_descent).

## VERDICTS against pre-declared criteria
- R1 (B0): SUPPORTED. Collisions/flight 2.32 <= 4 and overall 0.743 >= 0.73. Mechanism confirmed by the cause split ((A)+(D) < 1% < 10%). The ">=3x fall at L7-L10" cannot be fully checked here; only r1's L9 figure (16.2, quoted in METHOD) is available: 7.29 is a 2.2x fall, i.e. not >=3x at L9. Val stop bar is far from met (overall 0.743 < 0.88; L10 0.006 < 0.65).
- R2 (Q_H): REFUTED. R2-R1 averaged over L8,L9 = -0.047 < 0.02. Also L8 0.421 < 0.65, L9 0.060 < 0.25, cells at L8 up (not down 15%), R2-R3 +0.015 < 0.05. The other refutation clause (R2 overall < R1 - 0.02 = 0.723) is not triggered (0.728).
- R3: vision claim REFUTED: R2-R3 = +0.015 < 0.02 at L8-L9 (and R2 does not beat R1).

## Major-rule compliance
| component | learned from own experience? | hand-coded direction/geometry? |
|---|---|---|
| M_bump, M_prog, D, lam_c | yes (SGD / running means) | no |
| Q_H 154-128-128-6 on [depth150, compass4], flat vector | yes, SGD on own rewards/bump flags | no |
| hindsight label (max prefix sum of reward-minus-bump, H=24) and ring buffer | built from own reward/collided/reached | no |
| blend gate (held-out R^2>0.10), alpha=0.7 | reads own prediction error | no |
| Nmax-scaled bump price (K=1.3) | own visit counts | no |
| B_sa override, rint lattice key | inherited from r1 (FLAG for auditor) | no |
| R3 zero-depth input | analysis ablation only | - |
No simulator internals, cache, canopy_secret, oracle paths or demonstrations read; needs_descent read only post-run from records. harness/ untouched.

## DEVIATIONS
1. Score unit check (unit.py, 200k random count vectors, equal progress term): a blocked move out-scored a free move in 0.025% of cases for N>50 with K=1.0, and 0.0005% with K=1.3. Because the fraction was > 0, the declared fallback (K=1.3) is the default in all runs, including R1.
2. Smokes run (3 of the allowed 4): S1 (K=1.0, LWM_QH=0), S1b (K=1.3, LWM_QH=0, rerun after the fallback), S2 (LWM_QH=1; the toy label assert is in unit.py and passed, including truncated windows). S3/S4 not run: qh_r2 was above 0.05 at 60k and the gate opened at step 60065. Smokes (seed 0, 60k steps, levels 3/6/9, 4 canopies per level) Success L3/L6/L9: S1 .75/.875/.00 (coll .59/6.75/83.9); S1b .72/.81/.03 (.53/5.78/54.8); S2 .69/.75/.00 (.44/6.03/51.3); r1 smk_b2 .875/.94/.16 (.66/10.84/149). No L10, no timing-only runs.
3. Nmax includes the current cell (as in METHOD).
4. Per-flight cell counts and cause-split counts come from periodic log writes (every 2000 calls in eval), which miss the tail of eval; joined by prefix.
5. R1 wall-clock inflated by shared CPU; overhead check inconclusive.
6. Q_H replay stores only unmasked rows (first step not a bump), equivalent to a mask. Running std is an EMA (0.99/0.01) of batch std, floor 0.05; labels are divided by it with no mean shift.
7. R4 extrapolation probe not run (3-run cap).

## Raw observations
- The hindsight target was only weakly learnable: held-out R^2 0.14-0.25 at 300k; gate opening 35k-78k steps. Depth added little (R2 vs R3 qh_r2 gap ~0.03).
- Q_H slightly hurt L7-L9 and raised cells visited, plausibly because a weak, small-amplitude Q_H term perturbs the DFS-novelty balance.
- B0 removed the priced-blocked and repeated-bump channels; the residual is bucket C, first-visit tries on uncertain moves. L8-L10 remain exploration-limited (500-1200 cells per flight).
- L10 is unsolved by every variant, including needs_descent=False flights.

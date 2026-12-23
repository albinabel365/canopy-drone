# R2 / C2 RESULTS: B0 + pricing fix + multi-scale counts + learned escape value E

Files (all in workspace/r2/c2/): `agent.py` (header from METHOD sec. 10; body source also in `body.py`), `results_{R2,R1,R3}.json`, `run_*.txt`
(printed tables), `log_{R2,R1,R3}_s{0,1,2}.json` (agent logs: E R^2 checkpoints, per-flight cells/steps/success/excursions),
`analyze.py` (all numbers below), `smk_*` and `plumb*` (smokes). Val split only, dev wirings 0,1,2, 300k train drone-steps, `--procs 3 --threads 1`.
Nothing in harness/ edited; no cache / canopy_secret read; no test/ood/finale split; budget not raised.

Implemented as in METHOD: pricing fix (`lam*pb'*(1+Pmax)`), one per-row dict with three-scale keys `(floor(rint(p)+512 per axis / s), s)`, w=(1,.5,.25),
E = MLP 12-32-32-1 (12 memory features, no action id), 32-step hindsight targets from vectorised ring buffers (full windows only), 100k replay,
newest 3000 held out, 2 Adam steps (lr 1e-3, batch 1024) per 8 batched steps, `eta_eff = eta*clip(R2/0.2,0,1)`; flags C2_SCALES/C2_E/C2_SHUF/C2_ETA/C2_LOG
(defaults reproduce MAIN: beta 2, log form, scales 123, E on, eta 1.5). R^2 gate re-evaluated every 50 E-updates.

## 1. Disclosed smokes (seed 0, `--levels 3 6 9 --n_per_level 4`, never L10; 4 canopies x 8 drones = 32 flights per level)
| id | settings | L3 | L6 | L9 | L6+L9 mean | coll/flight |
|---|---|---|---|---|---|---|
| plumbing/timing | SCALES=123 E=1 eta 1.5, 20k budget, `--levels 1 5 --n_per_level 2` (the METHOD brief asked for 1 5 10; L10 dropped to obey "never L10") | L1 .625, L5 .500 | | | | 12.75 |
| S1 | SCALES=123 E=1 eta 1.5, 60k | .750 | .656 | 0 | .328 | 19.3 |
| S2 | eta 0.75 | .750 | .688 | 0 | .344 | 19.3 |
| S3 | eta 3 | .781 | .656 | 0 | .328 | 19.1 |
| S4 (bug check, not tuning) | SCALES=1 E=0 (= B0 + pricing fix), 60k | .844 | .875 | .062 | .469 | 27.0 |

Eta choice: spread of L6+L9 mean 0.016 < 0.02 -> tie -> **eta = 1.5** kept. In all three smokes the E gate stayed closed during training (held-out R^2 < 0 at 25k and 50k)
and opened only in eval, so the eta smokes could not discriminate (identical training trajectories). S4 was used as a bug check of the B0 path (it lands in c1's smoke range:
c1 log beta2 smoke L3 .875 / L6 .938 / L9 .156) and no bug was found; S4 shows that at 60k the three-scale counts, not the pricing fix, cost accuracy on L6 (.875 -> .66-.69).
Smoke runs were done as 3 concurrent single-process commands (S1-S3) and S4 alone.

## 2. Main table (3 seeds pooled, 160 flights/level/seed; per-seed values in sec. 3)
| level | R2 MAIN Succ | coll | attempts | first-att | clean | R1 Succ | coll | R3 Succ | coll | B0 ref (r1 c1 MAIN, no pricing fix) Succ | coll |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | .992 | 0.00 | 1.05 | .967 | .965 | .996 | 0.01 | .975 | 0.00 | 1.000 | 0.00 |
| 2 | .998 | 0.02 | 1.05 | .958 | .944 | 1.000 | 0.05 | .992 | 0.04 | 1.000 | 0.01 |
| 3 | .975 | 0.05 | 1.08 | .950 | .921 | .990 | 0.06 | .969 | 0.07 | 1.000 | 0.03 |
| 4 | .998 | 0.11 | 1.09 | .925 | .885 | 1.000 | 0.16 | .988 | 0.21 | 1.000 | 0.09 |
| 5 | .973 | 0.31 | 1.18 | .869 | .765 | .979 | 0.28 | .935 | 0.41 | .983 | 0.22 |
| 6 | .967 | 0.50 | 1.26 | .808 | .683 | .973 | 0.49 | .910 | 0.69 | .985 | 0.45 |
| 7 | .765 | 2.21 | 1.95 | .419 | .246 | .771 | 1.94 | .575 | 2.44 | .871 | 5.11 |
| 8 | .371 | 4.42 | 2.57 | .154 | .075 | .421 | 4.23 | .198 | 4.61 | .498 | 19.17 |
| 9 | .054 | 8.74 | 2.95 | .015 | .004 | .038 | 7.48 | .031 | 8.21 | .102 | 42.29 |
| 10 | .004 | 11.92 | 2.99 | .002 | 0 | .008 | 10.49 | .004 | 11.53 | .006 | 94.23 |
| **all** | **.710** | **2.83** | 1.72 | | | **.717** | **2.52** | **.658** | **2.82** | **.745** | **16.16** |

B0 reference: C1 had not produced a B0 file under workspace/r2/c1/ (directory absent), so the reference is r1 c1 MAIN (`workspace/r1/c1/results_main.json`), which LACKS the pricing fix
(different pricing, so it is not a clean B0 + fix baseline; R1 is the closest same-code B0-like control, with scale 1 replaced by three scales). Pre-registered bar (overall >= .88 and L10 >= .65): **not met**
(.710 / .004).

## 3. Per-seed (Success@3)
| run | overall s0/s1/s2 | L8 s0/s1/s2 | L9 s0/s1/s2 | L10 s0/s1/s2 |
|---|---|---|---|---|
| R2 | .716/.713/.700 | .369/.344/.400 | .050/.044/.069 | .006/.006/0 |
| R1 | .726/.714/.713 | .456/.369/.438 | .069/.019/.025 | .013/.006/.006 |
| R3 | .670/.671/.632 | .206/.175/.212 | .031/.037/.025 | .006/0/.006 |

Bootstrap over flights (2000 resamples, 3 seeds pooled, 480 flights per level): R2-R1 at L8 -0.050 [-0.113, +0.010]; L9 +0.017 [-0.008, +0.042]; L8-9 mean -0.017 [-0.055, +0.021].
R2-R3 at L8 +0.173 [+0.117, +0.227]; L9 +0.023 [-0.002, +0.050]; L8-9 mean +0.098 [+0.064, +0.131]. (The bootstrap resamples flights and ignores canopy clustering, so the intervals are optimistic.)

## 4. Diagnostics
Cells per flight (agent-side; eval; 3 seeds; the join of agent eval logs to harness `records` by flight_done order matched steps and success on **1600/1600 flights per seed for every run = 100%**, so the splits below are valid):
| | R2 | R1 | R3 | r1 c1 MAIN (all levels, eval) |
|---|---|---|---|---|
| all levels mean | 403 | 382 | 439 | 226 |
| L8 all / succ (n) / fail (n) | 727 / 491 (178) / 866 (302) | 684 / 476 (202) / 835 (278) | 786 / 508 (95) / 854 (385) | not logged per level |
| L9 all / succ / fail | 995 / 684 (26) / 1013 (454) | 949 / 509 (18) / 966 (462) | 984 / 635 (15) / 995 (465) | |
| L10 all / fail | 1199 / 1202 (n succ = 2) | 1110 / 1112 (4 succ) | 1175 / 1176 (2 succ) | |
| L8-9 mean | 861 | 817 | 885 | not available |
Cell counts per flight are HIGHER than c1's (226 all-level): with bumps now expensive the drone no longer wastes steps on collisions but spends them on new cells and still times out. The predicted -30% cell reduction did not happen
(R2 vs R1 +5%, vs c1 +78% overall).

Wall-clock: R2 train 204/207/209 s, eval 347/330/351 s; R1 225-231 / 280-297 s; R3 238-243 / 309-339 s. R1, R2 and R3 were started at the same time (9 processes on 12 cores; the METHOD said R2 first, then R1/R3 together)
so each run took about 9-10 min wall-clock and the timings are inflated by contention (c1 alone: 77 s train + 210 s eval).

E held-out R^2 (newest 3000 samples; seeds 0/1/2):
| step | 10k | 25k | 50k | 100k | 200k | 300k | end of eval |
|---|---|---|---|---|---|---|---|
| R2 | 0 (replay too small)/0/0 | -14.5/-18.2/-28.6 | -0.55/-0.50/-1.03 | .157/.294/.296 | .508/.425/.561 | .581/.493/.609 | .435/.565/.466 |
| R3 (E trained on aligned data) | same early values | | | .363/.267/.295 | .589/.375/.391 | .560/.479/.617 | .354/.322/.457 |
The gate opened (R^2 > 0) between 50k and 100k; fraction of agent steps with eta_eff > 0: train 0.72/0.72/0.70 (R2, R3), eval 1.00 in all seeds. R^2 at 25k/50k is hugely negative because the first 10k of replay has tiny target variance; the gate clips it to 0 so E had no effect before ~80k steps.
(R^2 is measured on the 3000 newest samples, which overlap in time with the training windows, so it is optimistic.)

L10 excursion metric: `max_regress_dist` (compass distance minus best so far, per attempt, max over attempts) and `max_regress_axis` (retreat from best of -p.u0).
Sign check on L1 flights: -p.u0 rises as distance falls (corr of max axis progress with distance drop 0.96-0.97 in all three runs, mean drop 13.1, mean axis progress 14.3-14.6), so no flip needed.
Result: **100% of L10 flights (480/480) in R2, R1 and R3 have an excursion >= 3**, so the threshold carries no information (saturated; the L10 flights run 1000+ cells and wander everywhere), and the
"MAIN - R1 excursion fraction >= 0.10" hypothesis cannot be supported (difference 0.000). Success with excursion: R2 .004, R1 .008, R3 .004; there is no excursion-free group.

L10 by descent-needed (3 seeds, n = 144 needs-descent / 336 not):
| run | needs descent: succ / cells | no descent: succ / cells |
|---|---|---|
| R2 | 0 / 1324 | .006 / 1145 |
| R1 | 0 / 1219 | .012 / 1063 |
| R3 | 0 / 1287 | .006 / 1126 |
L10 is unsolved in every variant (2-6 successful flights of 480).

## 5. Verdicts against METHOD sec. 8 (B0 = r1 c1 MAIN, no pricing fix; L8 .498, L9 .102, overall .745, 16.2 coll/flight)
| criterion | result | verdict |
|---|---|---|
| SUPPORTED (full): MAIN L8 >= .70 and L9 >= .30 and cells -30% and R2-R3 >= .05 and coll <= B0 | L8 .371, L9 .054; cells +5% vs R1 (no per-level B0 cells); R2-R3 +.098; coll 2.83 <= 16.2 | **NOT supported** |
| Multi-scale part: R1 L8 >= B0 + .08 or R1 cells at L8-9 -15% | R1 L8 .421 vs .498 (-.077); cells not reduced (all-level R1 382 vs c1 226) | **NOT supported** (B0 here lacks the pricing fix, so the contrast is confounded) |
| E part: (R2-R1) >= .05 on L8-9 and R2-R3 >= .05 | R2-R1 -.017 (L8 -.050, L9 +.017); R2-R3 +.098 | **NOT supported** (E beats shuffled E, not no-E) |
| REFUTED a: MAIN L8 < .55 and L9 < .15 | .371 and .054 | **met -> REFUTED** (no usable improvement) |
| REFUTED b: (R2-R1) < .02 and (R2-R3) < .02 | R2-R3 = +.098 | not met |
| REFUTED c: MAIN collisions > 1.2x B0 | 2.83 vs 16.2 | not met |
| REFUTED d: MAIN overall < B0 - .03 | .710 < .715 | **met (by .005; B0 lacks pricing fix; vs R1 the gap is -.007)** |
| L10 hypothesis (excursion +.10 vs R1; success with > without) | 1.00 vs 1.00 | not supported (saturated metric) |
Overall: the lever as pre-registered is REFUTED on the primary criteria. Prob. predicted in METHOD that MAIN alone meets the bar (<5%) held: L10 .004.

## 6. Raw observations (not tuned on; reported as seen)
1. The pricing fix is a strong collision lever: collisions per flight fell from 16.2 (c1) to 2.5-2.8 in all variants (L8 19.2 -> 4.4, L10 94 -> 12) while overall Success@3 slipped (.745 -> .71-.72) because
   more flights now time out rather than crash. L1-L6 are essentially unchanged (.96-1.0), L7 .77 vs c1 .87. Whether the success loss is from the pricing fix or from the coarser counts is not separable here
   (no run isolates "pricing fix, scale 1 only" at 300k; only the 60k smoke S4, n = 32 flights per level, shows scale-1 pricing is not worse than three scales on L6).
2. Multi-scale counts (R1) did not improve clean-flight rates versus c1 at L5-L7 (L6 clean: c1 .735, R2 .683, R1 .654), consistent with the coarse penalty also discouraging legitimate local moves.
3. E has real skill (held-out R^2 0.5-0.6 by 300k) but adds nothing over R1 in success: R2 - R1 = -.007 overall. Shuffling the same trained E across rows hurts a lot (R3 .658, L8 .198), so the policy does use E and E's
   alignment matters; E's information is mostly redundant with counts + p_b' + prog_hat (all of which are in its features), as R^2 grows while the policy gain is zero.
4. Failed flights at L8-L10 visit 850-1200 cells and run out of time; the failure is exploration inefficiency, not collisions.
5. D table (seed 0) exact signed unit vectors again; lam_c = 1.02.

## 7. Deviations from METHOD / the task brief
- R1 and R3 were started immediately alongside R2 instead of after R2 (CPU had 9 of 12 cores in use); results unaffected, wall-clock inflated.
- The timing smoke used levels 1 5 (not 1 5 10) to respect "never L10 in smokes".
- Four smokes used (3 eta + 1 bug check S4), plus the timing smoke; the S4 run was a B0-path check.
- Held-out R^2 of E at 10k is reported as 0 because the replay (3059 samples) was below the 3100 needed for a hold-out; the first gate evaluation occurs after the first 50 E-updates (replay > 5000).
- Hindsight windows are dropped when an attempt or flight ends, and the terminal step of each flight/attempt is not pushed (it carries no next-state), so the last step of an attempt is never part of a sample.
- Features at warm-up (first 3000 train steps) are not computed; the E ring buffer starts after warm-up.
- The brief asks to "report the match fraction": 100% in all runs, so full L10 splits are reported.
- c1's B0 reference file did not exist; r1 c1 MAIN used as reference, labelled as lacking the pricing fix.
- Excursion metric threshold of 3 is saturated at L10 (see sec. 4); it is a measurement and never feeds the policy.

## 8. Compliance table (updated to what was implemented)
| component | what it does | learned from own experience? | hand-coded direction / geometry? |
|---|---|---|---|
| M_bump 150-128-128-6, M_prog 4-32-6, D (6x3), lam_c | unchanged c1 | yes (SGD / running means) | no |
| dead-reckoned p, `rint` key | position from learned D, compass re-anchor | learned D; `rint` is a lattice prior (declared) | no axes named |
| Nreg: floor(r/s), s in {1,2,3}, weights (1,.5,.25) | multi-scale visit counts | counts are own visits | declared prior: axis-aligned lattice scales/weights fixed a priori (not tuned) |
| Nsa, Bsa (pb'=1 override) | episodic memory | yes | no (auditor flag kept) |
| Pmax pricing | blocked action costs lam*(1+Pmax) | lam_c learned; formula = learned + memory terms | no |
| E 12-32-32-1 | hindsight outcome regression, 12 memory scalars, no action id | yes (SGD on own replay) | no; uses compass MAGNITUDE only |
| E gate R^2/0.2, eta 1.5 | scales E by held-out skill | data-driven gate | constants eta, 0.2, H=32, kappa=1 |
| argmax(S/T + Gumbel) | action choice | learned and memory terms only | no if-then on depth/compass/ray/action index; no map, A*, BFS |
| excursion / cell-count logging | measurement only | - | never reaches the policy |
| curriculum | c1's | own success rates | no |
R3's row shuffle is an inference-time ablation only (fixed generator seed 12345 + seed).

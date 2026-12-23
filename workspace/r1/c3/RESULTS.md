# R1/C3 RESULTS - EGF (experience graph + frontier planning)

Split val only, seeds 0 1 2, budget 300000, `--procs 3 --threads 1`. Files: agent.py (A), agent_B.py (RESET_ON_ATTEMPT=1), agent_C.py (NO_PROGRESS=1),
runA/B/C.json (+ .log), logs/{A,B,C}_s{seed}.json (agent diagnostics), mk_results.py (table generator), smoke.json (not counted; 20k budget).
Each run: one pass, no tuning, no re-runs. Wall-clock per run about 9 min (A alone) and about 11-12 min (B and C run concurrently with 6 procs).

## Headline
| run | overall Success@3 | L10 Success@3 | collisions/flight | attempts/flight |
|---|---|---|---|---|
| A (main) | 0.468 | 0.000 | 19.63 | 2.22 |
| B (graph reset each attempt) | 0.385 | 0.000 | 11.88 | 2.27 |
| C (no learned progress) | 0.000 | 0.000 | 0.07 | 3.00 |
| PPO baseline | 0.192 | 0.000 | 6.6 | - |

Stop bar (overall >= 0.88 and L10 >= 0.65): NOT met.
Value of retries in Run A (Success@3 minus first-attempt success, points): L1 4.4, L2 7.5, L3 17.3, L4 23.5, L5 35.2, L6 15.8, L7 5.6, L8 0.2, L9 0, L10 0.

Per-level tables: mean over seeds, sd over 3 seeds (ddof=1). Seeds were near identical (sd <= 0.022).
The L10 failure breakdown aligns the agent's flight log with harness records by completion order (the agent log has 1-2 flights fewer per seed than the records, because the last periodic log dump preceded the last flights; the alignment is a prefix and the success flags were checked consistent). "Exhausted" (no frontier left) never occurred at L10.

C:\Work\claude_code\medium_articles\canopy\workspace\r1\c3\mk_results.py:19: RuntimeWarning: Mean of empty slice
  out.append(f"| {lv} | {g('success').mean():.3f} | {g('success').std(ddof=1):.3f} | {np.nanmean(g('first_attempt_success')):.3f} | {g('collisions').mean():.2f} | {g('attempts').mean():.2f} |")

## Run A

| level | Success@3 mean | sd(seeds) | first-attempt | collisions/flight | attempts/flight |
|---|---|---|---|---|---|
| 1 | 1.000 | 0.000 | 0.956 | 0.02 | 1.05 |
| 2 | 0.990 | 0.010 | 0.915 | 0.11 | 1.11 |
| 3 | 0.927 | 0.004 | 0.754 | 0.31 | 1.40 |
| 4 | 0.825 | 0.011 | 0.590 | 1.09 | 1.69 |
| 5 | 0.604 | 0.022 | 0.252 | 2.40 | 2.29 |
| 6 | 0.254 | 0.004 | 0.096 | 4.23 | 2.74 |
| 7 | 0.077 | 0.013 | 0.021 | 13.74 | 2.94 |
| 8 | 0.002 | 0.004 | 0.000 | 28.89 | 3.00 |
| 9 | 0.000 | 0.000 | 0.000 | 52.96 | 3.00 |
| 10 | 0.000 | 0.000 | 0.000 | 92.54 | 3.00 |
| all | 0.468 | 0.003 | nan | 19.63 | 2.22 |

timings train/eval sec per seed: [(136, 414), (133, 410), (136, 415)]

Diagnostics per seed:
- seed 0: D_valid_step=2048 (row-steps), K_changes=0, odo_mismatch=0.0, checked=864576, AUC_final=0.9998215012857485, c0=0.018, c1=-1.038, mean_graph train/eval=161/187, travel_frac train/eval=0.054/0.087
- seed 1: D_valid_step=2048 (row-steps), K_changes=0, odo_mismatch=0.0, checked=903403, AUC_final=0.9994433462280902, c0=0.020, c1=-1.040, mean_graph train/eval=152/186, travel_frac train/eval=0.051/0.097
- seed 2: D_valid_step=2048 (row-steps), K_changes=0, odo_mismatch=0.0, checked=881520, AUC_final=0.9994951825699059, c0=0.020, c1=-1.040, mean_graph train/eval=153/186, travel_frac train/eval=0.064/0.100
- WARNING seed 0: flight_log 1599 vs records 1600 (log dump may be truncated)
- WARNING seed 1: flight_log 1598 vs records 1600 (log dump may be truncated)
- WARNING seed 2: flight_log 1598 vs records 1600 (log dump may be truncated)

L10 flight outcomes (all seeds pooled): {'exploring_timeout': 311, 'travelling_timeout': 164}

## Run B

| level | Success@3 mean | sd(seeds) | first-attempt | collisions/flight | attempts/flight |
|---|---|---|---|---|---|
| 1 | 0.963 | 0.000 | 0.956 | 0.02 | 1.08 |
| 2 | 0.944 | 0.013 | 0.906 | 0.14 | 1.16 |
| 3 | 0.792 | 0.010 | 0.748 | 0.30 | 1.46 |
| 4 | 0.660 | 0.019 | 0.581 | 0.99 | 1.78 |
| 5 | 0.342 | 0.010 | 0.258 | 2.96 | 2.44 |
| 6 | 0.119 | 0.006 | 0.096 | 4.55 | 2.79 |
| 7 | 0.035 | 0.004 | 0.025 | 13.23 | 2.94 |
| 8 | 0.000 | 0.000 | 0.000 | 23.89 | 3.00 |
| 9 | 0.000 | 0.000 | 0.000 | 31.30 | 3.00 |
| 10 | 0.000 | 0.000 | 0.000 | 41.45 | 3.00 |
| all | 0.385 | 0.002 | nan | 11.88 | 2.27 |

timings train/eval sec per seed: [(173, 360), (175, 361), (172, 361)]

Diagnostics per seed:
- seed 0: D_valid_step=2048 (row-steps), K_changes=0, odo_mismatch=0.0, checked=890592, AUC_final=0.9998130090941431, c0=0.016, c1=-1.036, mean_graph train/eval=74/83, travel_frac train/eval=0.024/0.030
- seed 1: D_valid_step=2048 (row-steps), K_changes=0, odo_mismatch=0.0, checked=930246, AUC_final=0.9971288171459709, c0=0.017, c1=-1.037, mean_graph train/eval=72/83, travel_frac train/eval=0.023/0.030
- seed 2: D_valid_step=2048 (row-steps), K_changes=0, odo_mismatch=0.0, checked=905732, AUC_final=0.9995790533891008, c0=0.017, c1=-1.037, mean_graph train/eval=73/83, travel_frac train/eval=0.026/0.036
- WARNING seed 0: flight_log 1599 vs records 1600 (log dump may be truncated)
- WARNING seed 1: flight_log 1599 vs records 1600 (log dump may be truncated)
- WARNING seed 2: flight_log 1598 vs records 1600 (log dump may be truncated)

L10 flight outcomes (all seeds pooled): {'exploring_timeout': 409, 'travelling_timeout': 67}

## Run C

| level | Success@3 mean | sd(seeds) | first-attempt | collisions/flight | attempts/flight |
|---|---|---|---|---|---|
| 1 | 0.000 | 0.000 | 0.000 | 0.01 | 3.00 |
| 2 | 0.000 | 0.000 | 0.000 | 0.01 | 3.00 |
| 3 | 0.000 | 0.000 | 0.000 | 0.04 | 3.00 |
| 4 | 0.000 | 0.000 | 0.000 | 0.03 | 3.00 |
| 5 | 0.000 | 0.000 | 0.000 | 0.03 | 3.00 |
| 6 | 0.000 | 0.000 | 0.000 | 0.05 | 3.00 |
| 7 | 0.000 | 0.000 | 0.000 | 0.04 | 3.00 |
| 8 | 0.000 | 0.000 | 0.000 | 0.05 | 3.00 |
| 9 | 0.000 | 0.000 | 0.000 | 0.15 | 3.00 |
| 10 | 0.000 | 0.000 | 0.000 | 0.30 | 3.00 |
| all | 0.000 | 0.000 | nan | 0.07 | 3.00 |

timings train/eval sec per seed: [(142, 359), (140, 348), (140, 354)]

Diagnostics per seed:
- seed 0: D_valid_step=2048 (row-steps), K_changes=0, odo_mismatch=0.0, checked=900197, AUC_final=None, c0=-0.016, c1=-1.004, mean_graph train/eval=211/272, travel_frac train/eval=0.009/0.009
- seed 1: D_valid_step=2048 (row-steps), K_changes=0, odo_mismatch=0.0, checked=899968, AUC_final=1.0, c0=-0.017, c1=-1.003, mean_graph train/eval=185/269, travel_frac train/eval=0.008/0.009
- seed 2: D_valid_step=2048 (row-steps), K_changes=0, odo_mismatch=0.0, checked=903540, AUC_final=None, c0=-0.016, c1=-1.004, mean_graph train/eval=202/270, travel_frac train/eval=0.008/0.009
- WARNING seed 0: flight_log 1599 vs records 1600 (log dump may be truncated)
- WARNING seed 1: flight_log 1599 vs records 1600 (log dump may be truncated)
- WARNING seed 2: flight_log 1599 vs records 1600 (log dump may be truncated)

L10 flight outcomes (all seeds pooled): {'exploring_timeout': 472, 'travelling_timeout': 5}

## Deviations from METHOD.md (disclosed)
1. c0 from the specified running least squares on [1, bump'] is about +0.018 (A, B), not the -0.02 quoted in METHOD.md: regressing r on a constant over non-bump steps returns mean(progress) - 0.02. I implemented the instruction literally, so node progress is mean-centred progress. In Run C c0 is about -0.016. c1 = -1.04.
2. If D becomes valid mid-attempt, rows already in that attempt stay random until the next new_attempt/new_flight (their key would be wrong). Not specified in METHOD.md. Ready = D valid and >= 3000 row-steps (D valid at 2048 row-steps in all seeds).
3. Held-out AUC: every 20th replay sample is excluded from training; AUC is on the last <= 20000 held-out samples, taken-action bump logit. In Run C bumps are so rare that held-out positives < 5 gave None for 2 seeds.
4. Ties: local choice random among candidates within 0.05 (Run A); Run C ties by 1e-4 noise; frontier ties 1e-6 noise.
5. No-frontier fallback is a random action (METHOD: least-tried); it never triggered at L10 (no exhausted flights).
6. Agent logs dumped every 50 batch-steps in eval (no end-of-eval hook), so the last 1-2 flight-log entries per seed are missing.
7. A harmless float(loss) torch warning.
No bug fixes, no re-runs after the counted runs. The smoke run (20k budget, levels 1 5 10) was only used for timing.

## Raw observations
- Odometry is exact: mismatch rate 0.0 over about 0.9M checks per run, K never changed after becoming valid, D valid at 2048 row-steps. K differs across seeds (wiring is per seed): see logs.
- The bump predictor is excellent (held-out AUC 0.997-0.9998), so the learned local-safety model is not the bottleneck.
- Success falls steeply with detour ratio: L1-L4 0.83-1.0, L5 0.60, L6 0.25, L7 0.08, L8-L10 about 0. Cross-attempt graph memory helps at L3-L6 (retries add 16-35 points) and is useless at L7+: frontier search runs out the attempt limit (4*oracle+40 steps).
- L10 failures (A, all seeds): 311 exploring timeouts, 164 travelling timeouts, 0 exhausted. About 93 collisions per L10 flight.
- Run B: 8.3 points lower overall (L3-L6 gaps 13-26 points), 0 gap at L8-L10. First-attempt success matches A within 1 point at L1-L6. Mean graph size is half of A.
- Run C collapsed: 0.000 everywhere with almost no collisions (0.07/flight): following min P_bump wanders through open space until the attempt limit (about 270 nodes mean graph, 0.9% travelling). Without a learned progress signal the drone never heads for the goal. The mechanism is my reading of the graph/collision statistics, not separately verified.

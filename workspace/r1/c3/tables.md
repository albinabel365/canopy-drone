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

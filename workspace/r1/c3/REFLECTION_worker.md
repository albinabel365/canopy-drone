# R1/C3 REFLECTION

## What happened
EGF was implemented as in METHOD.md and run once per variant (A, B, C), 3 seeds, 300k budget, val split, no tuning. The learned parts work: dead-reckoning from the learned odometry table is exact (0 mismatches in about 0.9M checks, K valid at 2048 row-steps), the bump predictor reaches held-out AUC about 0.999, and the experience graph with frontier search is a large gain over PPO's 19.2% (A: 46.8% overall; L1-L5 at 0.60-1.00 vs PPO 0.26-0.42). But it does not scale to deep canopies: L7 0.08, L8-L10 about 0, and collisions per flight 19.6 (PPO 6.6). The attempt limit (4*oracle+40) is too short for node-by-node graph exploration: 311 of 475 aligned L10 failures are exploring timeouts, 164 travelling timeouts, none exhausted. The one-step learned progress score does not discriminate branches well enough to prune search at depth (interpretation, not tested).

## Refutation criteria (Run A)
- overall < 0.45: NOT triggered (0.468, margin 1.8 points).
- L10 < 0.30: TRIGGERED (0.000).
- retries add < 5 points at L8-L10: TRIGGERED (0.2, 0, 0 points).
- collisions > 6.6/flight: TRIGGERED (19.63).
Run A is refuted on 3 of 4 criteria; the stop bar (0.88 / 0.65) is far from met.
- Run B vs A: A - B = 8.3 points overall; 0 points at L8-L10 (< 3, so the cross-attempt-memory claim is refuted at L8-L10), but supported at L3-L6 (gaps 13-26 points). First-attempt success matches within 1 point at L1-L6.
- Run C vs A: A - C = 46.8 points overall (>= 10, supported). The clause "C >= A - 2 at L10" is technically true (both 0) and uninformative.

## Compliance risks
- K=round(D): a hand-written rounding of a fitted parameter; the position key is a dead-reckoned integer lattice position. An auditor may call this hand-written geometry (rule 3). It uses no ray directions or wiring knowledge and is fitted from compass differences.
- BFS over flown edges, the argmax-F frontier rule and the untried-first / tau_b rule are hand-written planning/decision rules over learned predictions (rules 1 and 3 risk, as METHOD.md stated). The fallback (a learned value over graph features) was not built.
- Curriculum weights and tau_b/beta/lambda are constants fixed a priori, not tuned.
- The compass vector is used in odometry via obs only.

## Bugs / re-runs
No re-runs and no bug fixes after the counted runs. Smoke test used only for timing. Unspecified decisions are listed in RESULTS.md (c0 sign, unclean rows after D becomes valid, held-out AUC, 1-2 missing final flight-log entries).

## Ideas (untested)
Use failed-attempt evidence to down-rank dead branches on retry; a learned node value (progress-to-go over graph features) instead of one-step pp; stronger collision avoidance before expanding pb >= 0.35 frontiers.

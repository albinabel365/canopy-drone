# R3/C2 COMPLIANCE (MAJOR RULE), worker 2 extension of METHOD.md section 9
All new code is in workspace/r3/c2/agent.py (methods `_invmap`, `_quant`, `_c2_build`, `_close`, `_c2_act`, `_c2_resolve`, `_c2_step`, `_c2_flush`, `_c2_summary`; hooks in `act`, `observe`, `_reset`).

| component | code | learned from own experience? | hand-coded direction / geometry / planner? |
|---|---|---|---|
| inherited B1 (M_bump, M_prog, D, lam_c, key, scorer, _select) | unchanged | yes | rint quantiser lattice prior (inherited) |
| gap, gaps, 0.9 quantile (n_min 10) | `_c2_step`, `_quant` | counts of own steps between own first visits | no |
| factor f, J/S EMAs | `_c2_resolve`: logf += 0.1*(S-J)/max(S,J,1), clip [0.5,16] | own hindsight of new cells | no (alpha .05, eta .1, bounds, eps .2 disclosed, untuned) |
| holdout coin / R3 Bernoulli | `self.rng2` (seed+7919) only | randomised experiment | no |
| target selection | `_c2_build`: B1 score U | learned bump model + own counts | no rays/maps |
| inverse action | `_invmap`: argmin_b ||D[a]+D[b]||, valid if residual < 0.25 and both actions observed to move (Dn>=1, ||D||>=0.5) | learned odometry D; opposite pair tested, not assumed | no named direction; invalid -> no_route |
| back route | `_c2_build`: own loop-erased stack read backwards + inverses, concatenated with B1 forward route, loop-erased by key equality | own recorded action indices | no map, no BFS/A*, no graph search |
| execution | B1 replay (rmode/route/rj), abort on bump or key mismatch | - | read-out of a recorded list, no obs->action rule |
| closure | `_close`: Ncell[entry] += sum(Ncell[S]) | counter on own visit table | no; soft penalty, nothing blocked |
| excursion bookkeeping | `_c2_act`: n_open from pb2<.5, NS==0, NC==0 | learned bump model + own counts | no |

Rules 1-5: no observation-to-action rule added; no hand controller after calibration; no ray geometry, maps or graph search; only obs, reward and info are read (info keys seen: active, new_attempt, new_flight, slot, active_before, attempt_failed, collided, flight_done, reached; `info["level"]` is read only inside `_c2_flush` for logging if present, and is absent in this harness); no demonstrations.
Logging-only data: d0 (start goal distance) and per-flight records; none feeds a decision.
Residual risks for the auditor: (1) trigger+jump could read as a meta-controller (its content is own recorded experience plus one learned scalar); (2) inverse action uses D with a validity test; (3) closure is a count increment; (4) B1's inherited flags (B_sa override, curriculum, attempt-boundary resumption).

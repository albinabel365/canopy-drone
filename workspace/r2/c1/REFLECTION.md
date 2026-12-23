# R2 / C1 REFLECTION: B0 collision pricing + hindsight Q_H

## Verdict
B0 alone (R1, `LWM_QH=0`): val Success@3 0.743, L10 0.006, 2.32 collisions/flight. This is 3.9x PPO (0.192) and about equal to r1 MAIN (0.745), with 7x fewer collisions (16.2 -> 2.32, PPO 6.6).
B0 + Q_H (R2): 0.728, L10 0.008. Compass-only Q_H (R3): 0.719.
Q_H is REFUTED. The vision claim is REFUTED (R2-R3 = +0.015 at L8-L9, below 0.02).
The B0 pricing claim is SUPPORTED on collisions and success, with one miss: the L9 collision drop is 2.2x, not the 3x target.
The stop bar (0.88 overall, 0.65 at L10) is far from met.
Per level for B0: 1.00 1.00 1.00 1.00 .983 .988 .875 .481 .094 .006.

## Code audit
- `lwm_b0.py` (368 lines) implements METHOD.md. The score has the Nmax-scaled bump price `lam*pb2*(1+1.3*beta*log1p(NMAX))`. NMAX includes the current cell, as disclosed. Q_H is a 154-128-128-6 MLP on a flat depth+compass vector, trained on the hindsight label with a ring buffer. The blend uses `alpha_eff` after the held-out R^2 gate.
- I found no use of the harness internals, cache, canopy_secret or oracle. `needs_descent` is read post-run from the output records only. `agent.py` just re-exports `make_agent`.
- THE MAJOR RULE: no ray, face or action index is interpreted, and there is no if-then on depth or compass. There is no map, BFS or A*.
  Compass magnitude and direction reach decisions only through learned nets (M_prog, Q_H) and the learned D.
  Compliant in letter.
- Flags for the auditor, as in r1:
  - the `B_sa -> pb'=1` override (a hard rule over stored outcomes);
  - the `rint` lattice quantiser (assumes D is near-integer; true here and wiring-free);
  - hand constants (K=1.3, alpha=0.7, the 0.10 gate, H=24, 3k warm-up).
  K=1.3 is a declared algebraic fallback, not a sweep.
- Weakness in the analysis, not in the code: the cells-per-flight join is a prefix of the eval flights (periodic log writes). R1 is biased low, so the "Q_H raises cells by 32%" figure is probably overstated. The sign is plausible but not proven.
  Canopy-level bootstrap is impossible (no canopy id in records), so CIs are seed-level, n=3.

## Mechanism
1. B0 works because it removes a self-inflicted failure. The bump model is near-perfect (AUC ~1.0). Bumps from a chosen pb'>=0.5 move or from a B_sa hit are now under 1%.
   About 93% of the remaining bumps are first-visit tries on moves the model rates 0.2-0.5 blocked.
   These are the price of exploration in a partially observed world: the drone cannot know whether an unseen cell is free without trying it, and a depth image only shows one voxel in a given direction. I read this as a floor for this agent family, not as a bug.
2. Pricing fixes safety, not success. Success moved by +0.00 (0.745 -> 0.743). Failures changed from "crash a lot, then time out" to "avoid crashes, then time out". Why: at L7+ the step budget binds, not the bump cost.
   The wall is the volume of search. L8 flights visit about 520 cells, L10 about 830, against an oracle path of 136.
3. Why Q_H failed.
   - It is a weak learner of a hard target. Held-out R^2 was only 0.14-0.25 at 300k. The label is the best-prefix progress under the agent's own non-stationary DFS policy, which is noisy and behaviour-dependent.
   - Its output is about 6x smaller than prog_hat, so even at alpha=0.7 it carries little steering amplitude. It mostly perturbs the DFS-novelty balance, which cost -0.03 to -0.06 at L7-L8.
   - Depth added about 0.03 R^2 over compass only. A plain MLP on 150 raw depth values has to discover depth x compass x motor interactions by SGD from about 300k samples. That is too few for a sparse, noisy target, and the learned depth features are not exploited.
   - More fundamentally, progress toward the goal is the WRONG currency at L8-L10. The escape needs detours (ratio up to 2.8) and, at L10, descent (30% of flights). A progress predictor, however good, pulls toward the dead ends.
4. L10 is about 0 for all variants, with or without a required descent (R1: 0.009 no-descent vs 0.000 descent). Descent is therefore not the specific blocker. The same search-volume wall applies. This matches the r1 finding.
5. Body learning and generalisation. All tracks agree that the wiring is learned in under 5% of the budget, and L1-L6 are at 0.98-1.00 on unseen canopies, against PPO .14-.42. The generalisation is solid where the policy is local. It breaks where the task needs long-horizon search under partial observability.

## Comparison with other tracks
- PPO 0.192: no memory, so it fails on hidden exits from L3.
- r1 c1/c2/c3: 0.745 / 0.694 / 0.468. Same conclusion in all three: memory is the causal ingredient.
- r2 c2 (multi-scale counts + learned escape value E): 0.710, REFUTED. Collision savings came from the pricing fix. A learned value on top of counts did not help, consistent with my Q_H result.
- r2 c3 (loop-erased retry resumption on B0): 0.785, L8 .662, L9 .287, L10 .046. This is the best so far. The only lever that moved L8-L10 changes the search structure (where to restart), not the scoring or the value estimate.
- Pattern across r2: learned predictive value or progress heads (my Q_H, c2's E) fail to help. Structural changes to the search help (c3). This suggests the remaining gap is an exploration-structure problem.

## Proposal for the principal researcher (round 3)
Diagnosis: B0 is the right base for scoring (safety solved to ~2.3 collisions/flight). Value heads do not buy search efficiency. Use c3's resumption as the base and attack within-attempt search structure.
1. Drop Q_H and any progress-value head from the main line. Keep B0 + c3 resumption as the new baseline (0.785).
2. Within-attempt Go-Explore (c3's proposal, which I support): jump back to the frontier with the most untried exits when the cell-discovery rate stalls. The stall threshold must come from the agent's own discovery history. Falsifier: L8 first-attempt < 0.12.
3. Dead-region closure as a count-level mechanism. When every cell reachable from a frontier is saturated, add the region's visit mass to its entry cell (a direction-free count), so the DFS leaves dead rooms instead of re-sweeping them. This targets the measured 520-1200 cells per flight.
4. For L10, test in a diagnostic run whether progress bias or count bias traps the drone. Run a variant where the progress term is zeroed after N stalled steps (a learned stall detector, not a hand rule on observations). If L10 stays below 0.2, the honest framing is "about 4x PPO, bar not met".
5. Measurement fixes (agent-side, harness untouched): log per-flight cells every flight (flush at the end), and log canopy ids, so cells comparisons and bootstraps are valid.
Realistic expectation: 0.83-0.86 overall, L10 ~0.1-0.2. The L10 bar of 0.65 probably needs a different representation of space than the dead-reckoned count lattice.

best_agent_path = c:/Work/claude_code/medium_articles/canopy/workspace/r2/c1/lwm_b0.py (LWM_QH=0): val overall 0.743, L10 0.006, 2.32 collisions/flight.
Best across all tracks so far: r2/c3/agent.py (0.785, L10 0.046).

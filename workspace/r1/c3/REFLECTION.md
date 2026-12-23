# R1 / C3 REFLECTION (collaborator, System 2) - EGF: experience graph + frontier planning

## Verdict
Run A (agent.py): val overall Success@3 0.468 (sd 0.003, 3 seeds), L10 0.000, collisions/flight 19.63. 2.4x PPO (0.192), far below the bar (0.88 / L10 0.65). Refuted on 3 of 4 own criteria (L10, retries at L8-10, collisions). Ablations: B (reset graph per attempt) 0.385, C (no learned progress) 0.000.
Per level A: 1.00 .99 .927 .825 .604 .254 .077 .002 0 0 (PPO: .42 .42 .38 .27 .26 .14 .015 0 0 0).

## Code audit
- agent.py (382 lines) implements METHOD.md: net with per-action bump/progress heads, odometry table D fitted from compass differences, graph keyed by dead-reckoned integer position, untried-first then BFS to best frontier. grep shows no use of ray/face indices as directions; the camera enters only as net input. No action is named by a human (no "go up/left"): THE MAJOR RULE is respected in letter.
- Soft-compliance risks (unchanged from worker): K=round(D); hand-written BFS/frontier rule; constants tau_b=0.35, beta=1, lambda=0.05. An auditor could call the planner "hand-written search"; RULES allows search over learned models, so I rate it defensible but the weakest point.
- Deviations are disclosed and immaterial (c0 sign: node progress is mean-centred, harmless).

## Mechanism
1. Body learning is solved, cheaply. Odometry is exact (0 mismatches / 0.9M checks) after 2048 row-steps; bump AUC 0.999. So wiring is not the bottleneck: the per-seed random body is learned in under 1% of the budget, and everything downstream is wiring-free. This is the main sample-efficiency win over PPO (which must re-learn wiring implicitly inside the policy).
2. Partial observability is converted into a Markov problem by memory: dead-reckoned position + visited-edge graph makes the "hidden exit behind a third leaf" case tractable, and cross-attempt memory pays exactly where it should: retries add 16-35 points at L3-L6 (A-B = 13-26 points) with identical first-attempt success. Retries are not a trivial add-on; they are the agent's second look at the same canopy.
3. Why it dies at L7+ : it is a search-complexity wall, not a perception wall. Failures are 311 exploring timeouts, 164 travelling timeouts, 0 exhausted: the agent has the time budget (4*oracle+40 steps: 584 at L10) eaten by systematic node-by-node expansion of a 6-neighbour lattice. Detour ratio grows 1.03 -> 2.8 and at L10 the exit requires moving AWAY from goal (progress score points the wrong way, frontier cost lambda*L(n) penalises coming back). Untried-first expansion is breadth-ish: every visited free-space voxel gets probed on all 6 actions.
4. Collisions are a self-inflicted cost: 93 per L10 flight with a near-perfect bump predictor means the agent deliberately probes actions it predicts blocked (frontier set admits pb >= tau_b, penalised only by beta=1) and also probes unvisited cells of the first-visit cache. Verified indirectly by A vs C (C: 0.07 collisions because it chases min P_bump); the causal split between "deliberate probes" and "predictor error at cached first visit" was not measured. Since a bump is also a wasted step, this is the same inefficiency as in point 3.
5. Run C shows progress signal is essential: with only safety, the drone drifts in open space (travel frac 0.9%). Compass (3rd coordinate vs destination) must supply the "toward-goal" objective; vision supplies safety; the planner supplies the escape from local optima. This maps directly onto the two questions in the brief.
6. Generalisation: all learned parts (D, bump, progress) are body/physics properties that transfer across canopies; L1-L5 success on unseen val canopies from 300k steps is the evidence. The failure is in deep canopies, not unfamiliar ones.

## Comparison with other tracks (r1, files seen)
- c2 (RESULTS.md): learned world-model memory, MAIN 0.639, variant A (unshared heads, raw obs, index-aligned memory) 0.694; L7 0.71 vs mine 0.08, L8 0.27, L10 0; 4.8 collisions.
- c1 (run_main.txt, no RESULTS/REFLECTION yet): overall 0.745, L8 0.498, L9 0.102, L10 0.006, 16.2 collisions.
Both beat EGF by 20-27 points mostly at L6-L9. No track reaches L10 > 0.01. So the common wall is L8-L10, where the exit needs a counterintuitive (away-from-goal / downward) route; my planner hits it in time-out not in knowledge.

## Refined proposal (for the principal researcher)
Best compliant agent so far from C3: workspace/r1/c3/agent.py, val 0.468 overall, L10 0.000. (Across tracks, c1's 0.745 is higher; defer to those reflections.) Next, C3 would test ONE change set, not tuning:
 H1 (efficiency, highest prior): use the near-perfect bump predictor as a pruning model: never probe an action with pb > 0.9 (treat as virtual BLOCKED edge, verified lazily only if the frontier is otherwise empty). Prediction: collisions/flight drop >= 3x and L5-L7 success rise; falsified if L7 gain < 5 points.
 H2 (dead-end learning): learn a node-value V(graph features: depth, local openness, visits, prog) trained on episode outcome (success vs timeout), replacing lambda*L(n)+pp. Prediction: L8 > 0.2. Falsified if L8 <= 0.1.
 H3 (merge): combine c1/c2's learned-memory policy as the proposer and EGF graph as the 'never-repeat' memory, to remove re-probing; ablate each.
 H4 (the L10 question): add an "away-from-goal commitment": a frontier ordering by learned expected remaining steps instead of immediate progress; check per-level on L10 first, with failure split (exploring vs travelling timeouts). Success claim only if overall >= 0.88 and L10 >= 0.65 on val over 3 seeds, no tuning on L10.
Honest expectation: H1+H2 plausibly take EGF to 0.6-0.7 overall; reaching the bar likely needs the ideas of the best other track plus H4. Confidence moderate-low.

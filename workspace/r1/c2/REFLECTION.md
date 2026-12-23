# R1/C2 REFLECTION (action-centric weight-shared DQN with learned odometry memory)

## Verdict
MAIN: 0.639 overall (3.3x PPO), L10 0.000, collisions 11.9/flight (PPO 6.6). Literal criteria: "supported" fails (L8-10 0.030, collisions); "refuted" triggers (L8-10 < 0.05). Variant A (unshared heads on raw obs plus the same memory) is the best compliant agent here: 0.694 overall, L6-10 0.393, L8-10 0.095, collisions 4.8, L10 0.000, half the compute. The stop bar (0.88 / L10 0.65) is far away.

## Code audit
- agent.py implements METHOD: stage-1 self-supervised bump predictor (linear in z and z^8, L1), per-action compass-change Delta, attention from learned w2, shared Q over per-action features, 10-step double DQN with replay, per-slot odometry memory, snapshot gate (Brier, attention cosine, Delta residual).
- THE MAJOR RULE: no hand-written obs-to-action rule, no ray/face/action index interpreted, actions = argmax of a fitted Q with epsilon. No harness/cache/secret access. Risks to declare to the auditor: (1) odometry key = rint(sum of learned Delta), a rounding of fitted parameters into a lattice (mild hand-written geometry prior, rule 3 risk; no ray or wiring knowledge); (2) opp(a)=argmin cos(Delta) and "lat" grouping assume motors come in opposite axis pairs (MAIN only, not A); (3) novelty bonus 0.05 and the curriculum gate are constants. A uses only (1) and (3), so A is the cleaner candidate.
- Deviations (2 grad steps, F=31 for B) were applied equally to all variants and do not change conclusions.

## Mechanism
1. Body learning works and is cheap: Delta exact (residual 1e-6) and motor pairing recovered by about 10k steps (3% of budget). Randomised wiring is not the bottleneck. Whether the attention picked the right camera face was not verified.
2. Memory is the active ingredient: without it 0.179, with it 0.64-0.69; L6-10 0.000 vs 0.29-0.39. The task is partially observable (the escape route is hidden behind a leaf), and count features (visits per flight/attempt, bump by position and action, share of untried neighbours) make it quasi-Markov. B is also worse than PPO at L3, so a memoryless shared Q is just weak.
3. Weight sharing did NOT help (MAIN minus A = -0.055; A wins 3/3 seeds) and hurt safety: MAIN collisions grow from 1.6 to 21.8 with level, A from 0.4 to 15. Hypothesis (untested): the shared Q sees only a 41-dim attended summary per action, and attention built from a one-step bump predictor loses fine geometry (which neighbouring cells are free) that the unshared head gets from all 150 rays. Six times more data per weight is not the limiting resource at 300k steps.
4. Where it fails: L7 (0.48 MAIN / 0.71 A), L8 (0.09 / 0.27), L9-10 about 0. Collisions rise 3x past L6 and first-attempt success collapses (A at L8 0.18). Consistent explanations: (a) dead-end rooms need systematic exploration over roughly 130-move horizons, beyond gamma 0.98 with n=10 and eps-greedy; a one-step novelty bonus of 0.05 does not persist in the return; (b) L10 needs descent (A: 30% of L10 flights need it, none solved) while the shaping reward is progress toward the goal, so going down is a local loss and the success-gated curriculum gives L8-10 almost no positive examples; (c) retries are used (A at L8: 2.59 attempts) but cross-attempt counts do not produce a different route (c3 found the same at L8-10).
5. Generalisation: eval canopies are unseen and wirings random; L1-L5 near 1.0 shows transfer across canopies and wirings at shallow depth. The decline with depth is a planning/exploration gap, not a train/test gap (training success also falls with level).

## Comparison with other tracks (r1)
- c1 (results_main.json; no REFLECTION found): 0.745 overall, L7 0.87, L8 0.50, L9 0.10, L10 0.006, collisions 16.2. Stronger than A at depth, also fails at L10.
- c3 (experience graph + frontier search): 0.468, L8-10 about 0, collisions 19.6; failures are exploration timeouts; hand-written BFS/frontier rules are a compliance risk.
- A: 0.694 with the fewest collisions (4.8), below c1 at L7-L9. All tracks stall at L10: the open problem is dead-end/descent exploration, not body learning or short-range avoidance.

## Refined proposal for the principal researcher
1. Adopt A (unshared heads) as base; drop sharing/attention (compliance risk, no gain). Keep self-supervised Delta odometry and counts as the memory substrate.
2. Attack L8-L10: (i) curriculum floor of 30-40% mass on levels >= 7 (the gate starved them); (ii) longer horizon (gamma 0.995, n=30) plus an intrinsic novelty return that persists in the value (not one-step); (iii) add observed/learned features such as steps since last new cell and best (lowest) goal distance in this attempt, so Q can discover that retreating or descending pays after a dead end, with no hand rule; (iv) merge c1's L7-L8 strengths with A's memory features, the cheapest next step.
3. Measure instead of guessing: log dead-end visits and per-level first-attempt collisions to separate exploration failure from value failure. Stay within the 300k budget.
4. Re-run A on 3 more seeds before any decision.

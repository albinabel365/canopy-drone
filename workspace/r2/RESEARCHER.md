# Round 2: principal researcher's notebook (meta-reasoning over round 1)

## 1. Scoreboard (val, dev wirings 0,1,2, 300k steps, Success@3)
| agent | overall | L7 | L8 | L9 | L10 | coll/flight | seed sd |
|---|---|---|---|---|---|---|---|
| PPO baseline | 0.192 | .015 | 0 | 0 | 0 | 6.6 | - |
| c1 LWM-DFS (lwm_dfs.py) | **0.745** | .871 | .498 | .102 | .006 | 16.2 | ~0.004 |
| c2-A unshared count-DQN (agent_A.py) | 0.694 | .71 | .27 | .02 | 0 | 4.8 | ~0.01 |
| c2 MAIN shared DQN | 0.639 | .479 | .087 | .002 | 0 | 11.9 | ~0.003 |
| c3 EGF graph+frontier | 0.468 | .077 | .002 | 0 | 0 | 19.6 | 0.003 |
Stop bar (0.88 overall, 0.65 at L10) is not met by any candidate, so the decision is **continue**.

## 2. What round 1 has settled (with high confidence: 3 tracks agree and seed spread is tiny)
1. **Learning the body costs almost nothing.** In all three tracks the learned odometry D came out as exact signed unit vectors, with 0 mismatches in 0.9M checks (c3). Bump AUC reached 0.96 by 50k steps and 1.0 by 300k. Progress R^2 was 0.99 by 50k. The random wiring is learned with under 5% of the budget. This is the main reason all three tracks beat PPO by 2.4-3.9x.
2. **Episodic memory is the causal ingredient at L6+.** Removing it costs about 0.44 (c1-A 0.305, c2-B 0.179) and drives L8-L10 to 0.000 in both tracks.
3. **Value learning and weight sharing did not pay.** c2's shared DQN lost to unshared heads on 3 of 3 seeds. Neither DQN beat c1's no-RL scorer at L7-L9.
4. **The wall is search volume per unit of time budget, not perception and not specifically descent.** At c1 L10, flights that do not need descent succeed 3/336, about the same rate as flights that do need it (0/144). c1 visits 212-316 cells per flight against an oracle of 136. In c3, failures are timeouts (311 exploring + 164 travelling), and no graph is ever exhausted.
5. **Collisions are self-inflicted.** The bump predictor is near-perfect (AUC 1.0), yet L10 flights take 94 (c1) or 93 (c3) collisions. In c1's scorer the bump cost is fixed at about 1 while the visit penalty 2*log1p(N) grows without bound, so in a saturated region a predicted-blocked action becomes the "best" choice. This one design error also explains why c1 fails the pre-registered C4 (collisions <= PPO): 16.2 vs 6.6.

## 3. Unexploited levers (the diagnosis for round 2)
A. **The camera is used only one step deep.** c1's progress model M_prog takes ONLY the compass as input (4 -> 32 -> 6). The depth image, which shows open columns and gaps up to 8 voxels away, feeds only the bump model. The search is therefore blind beyond 1 voxel and must probe the lattice cell by cell, which is exactly the search-volume wall. A *learned multi-step* predictor (hindsight Monte-Carlo target: the best goal progress reached within the next H steps after taking a from this obs) can learn "steer toward the visible opening" from the drone's own flights, with no ray geometry. This is the user's question 1 (vision chooses the path incrementally), learned rather than told.
B. **Retries restart from scratch.** c1's attempts 2-3 begin at the start cell. Its persistent counts then *penalise* the only corridor that leads back to the frontier, and retry memory is worth only +0.03 (c1-B). At L10 one attempt is 584 steps and a flight is 3 x 584 = 1752. If attempts 2-3 resume exploration at the best frontier, reached by replaying the loop-erased flown path, the effective exploration budget roughly triples at L8-L10. c3 showed that cross-attempt memory pays when it is used to return (+13-26 points at L3-L6), but its BFS travel was slow and its expansion untargeted.
C. **Collision pricing** (section 2.5) is a one-line fix that is a precondition for C4. With an exact bump model, collisions/flight should fall from 16 to around 1-3.
D. **Coarse novelty.** Cell-level counts make the agent probe every voxel of an open pocket. Region-level counts (key//k) or a learned novelty value let it leave a pocket after exploring it once.

## 4. Strategy for round 2 (round 3 is the last, and it must merge and confirm)
Design a near-factorial round on ONE shared base so that round 3 can merge the winners with known individual effects:
- **Base B0** = c1 lwm_dfs.py + the collision-pricing fix. C1 builds and runs B0 first and shares the path. C2 and C3 may each implement the identical fix in a copy until it lands, because they run in parallel.
  B0 fix (identical in all tracks): (i) bump cost scales with the search penalty, S(a) uses -lam_c*p_b'*(1 + beta*log1p(N_cell_max_local)) where N_cell_max_local is the largest count among the candidate next cells, so predicted-blocked actions can never out-score free ones; (ii) the existing B_sa (experienced bump) memory stays.
- **C1 = vision lever (A)**: a hindsight H-step progress model Q_H(depth, compass, a) replaces the compass-only M_prog in the score.
- **C2 = memory/novelty lever (D)**: coarse region counts plus a learned novelty/escape value trained on flight outcomes.
- **C3 = retry lever (B)**: Go-Explore return-to-best-frontier across attempts by loop-erased path replay, grafted on B0.
Every track reports the same table: overall and per-level Success@3, collisions, attempts, first-attempt success, cells visited per flight, and the L10 split by descent-needed (from info/records already logged by the harness, never from the simulator).

## 5. Guard rails
- Val only, seeds 0 1 2, 300k, --procs 3 --threads 1. At most 4 short tuning smokes per track (<=60k, seed 0, levels 3/6/9; never L10), disclosed.
- No ray-geometry maps, no hand-named directions. Path replay must use the agent's own recorded action sequence (episodic memory), not a planner over depth rays.
- Generalisation check (C2 because of OOD): the secret species has tilted fronds and diagonal twigs. Learned visual heuristics could overfit to "horizontal layers with square gaps". Each track states which component is canopy-specific. C1 runs one extrapolation probe: train with curriculum weight 0 on L9-L10, then evaluate all levels.
- Expected outcome: B0 alone ~0.75-0.78 with collisions <=4; A or B each +0.05-0.10 at L8-L9; L10 >= 0.65 probably needs A+B+D together, which is round 3's merge job. Probability of meeting the bar in round 3: ~25-35%.

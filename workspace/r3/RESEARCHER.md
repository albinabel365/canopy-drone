# Round 3 (final round): principal researcher's notebook (meta-reasoning over rounds 1-2)

## 1. Scoreboard (val, dev wirings 0,1,2, 300k, Success@3; all 3 seeds, seed sd <= 0.01 everywhere)
| agent | overall | L7 | L8 | L9 | L10 | coll/flight | L8-10 first-att | note |
|---|---|---|---|---|---|---|---|---|
| PPO | 0.192 | .015 | 0 | 0 | 0 | 6.6 | 0 | calibration |
| r1/c1 LWM-DFS | 0.745 | .871 | .498 | .102 | .006 | 16.2 | - | fails C4 |
| r2/c1 B0 (pricing fix) | 0.743 | .875 | .481 | .094 | .006 | 2.32 | - | fixes C4 |
| r2/c1 B0+Q_H (vision via hindsight progress) | 0.728 | .846 | .421 | .060 | .008 | 2.57 | - | refuted |
| r2/c2 B0+multi-scale counts+E | 0.710 | .765 | .371 | .054 | .004 | 2.83 | - | refuted |
| **r2/c3 B0+retry resumption (incumbent, "B1")** | **0.785** | .900 | .662 | .287 | .046 | 2.32 | 0.091 | best |
Stop bar (0.88 / 0.65) not met; decision = continue (round 3 is the last; after it the best candidate is selected).

## 2. What is settled (cross-track, replicated)
1. Body learning is free: exact signed-permutation odometry in every run (0 mismatches), bump AUC >= .99, prog R^2 >= .99 by 50k. This explains the 4x win over PPO and is wiring-agnostic.
2. Episodic visit memory is causal (-0.44 overall when removed, two tracks).
3. Collision pricing fixes care: 16.2 -> 2.3 collisions/flight with no success cost. ~93-98% of remaining bumps are first-visit tries the bump model rated 0.2-0.5 / "free" in novel cells.
4. Adding learned scalar scorers on top of counts does not help: Q_H (-0.047 at L8-9), E (-0.017), DQN, weight sharing - all null or negative. Learned heads re-describe what counts + compass already give.
5. Only a change to the SEARCH STRUCTURE moved the hard levels: retry resumption +0.129 at L8-10 pooled (same sign 3/3 seeds), informed target +0.085 over random target.
6. The wall is within-attempt search volume. L8-10 first-attempt success is 0.09 in every arm; L10 first-attempt 0.004. Failed L8-10 flights visit 850-1200 cells versus an oracle of 100-136 moves; attempt limit = 4*oracle+40 (~584 at L10). Descent is not the proximal cause (no-descent L10 flights also ~0.6%).

## 3. Diagnosis: why the search is so expensive
The agent learns from the camera only ONE voxel ahead (bump model). Every cell of a pocket must be physically entered to be known. A pocket of size V costs ~V steps to rule out; the camera already "shows" it closed from 8 voxels away. Q_H failed because its target (best goal progress within H) is a noisy, goal-entangled proxy (R^2 0.14-0.25). The right self-supervised target is not progress but OCCUPANCY: "is the cell k learned-steps along motor a free?", labelled in hindsight by the drone's own later visits and bumps in the same flight (dead-reckoned keys are exact). That is a dense, goal-free, species-portable label, and it turns vision into "seen" cells, so novelty can be satisfied by looking instead of flying. This is the user's question 1 (vision chooses the path), learned rather than told. Compliance: no known ray directions; the net learns which rays matter for which motor; marking is planning over a learned model (allowed list). Fallback if the auditor objects: use only the action-level summary (expected number of unseen predicted-free cells along a) without writing marks.

Second lever (orthogonal): within-attempt Go-Explore. Replay currently only fires at attempt boundaries, so attempt 1 at L8-10 is wasted in saturated pockets. Trigger the same loop-erased replay inside an attempt when the agent's own discovery rate collapses.

## 4. Honest expectation
P(bar met) ~10%. L10 0.65 likely out of reach; realistic: overall 0.82-0.87, L10 0.1-0.3. Round 3 must therefore ALSO produce the evidence package for the paper: final-candidate ablation flags, extrapolation probe, budget curve, descent split, a depth-perturbation robustness probe (proxy for the OOD species), canopy-clustered CIs.

## 5. Round-3 design
All tracks start from B1 = workspace/r2/c3/agent.py (C3_MODE=main), unchanged, with every new component behind an env flag defaulting to B1 behaviour.
- C1: learned multi-horizon occupancy model + seen-cell novelty ("vision sees the pocket closed").
- C2: within-attempt Go-Explore (discovery-stall trigger learned from own history) + dead-room closure.
- C3: confirmation & evidence on B1 (ablation flags, probes, measurement) + a C1xC2 merge run if both files exist in time.
Selection rule after round 3 (pre-declared now): among compliant agents with 3-seed val runs, pick the highest L8-L10 pooled Success@3 subject to overall >= B1 - 0.01 and collisions/flight <= 4; ties within 0.02 -> the simpler agent. Backup = B1. Auditor risk counted: a marked-occupancy agent is preferred only if it beats its no-marking fallback by >= 0.03 at L8-10.

## 6. Guard rails
Val only, seeds 0 1 2, 300k, --procs 3 --threads 1; <= 4 disclosed smokes (<= 60k, seed 0, levels 3/6/9; never L10). No harness edits, no caches/secret. Use agent-log <-> harness-record join (c2 r2 method, 1600/1600 match) for per-level and descent-split stats; flush logs every flight.

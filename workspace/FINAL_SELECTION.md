# FINAL SELECTION (principal researcher, after round 3)

## Decision
**Final candidate:** `workspace/r3/c1/agent.py` run with env `OCC_ON=1 OCC_MARK=0 OCC_BONUS=1` (referred to as **B1+OCC-bonus**, called "NOMARK" in r3/c1).
**Backup:** `workspace/r2/c3/agent.py` with `C3_MODE=main` (**B1**). The identical copy `workspace/r3/c3/agent.py` with all flags unset reproduced it exactly.

The stop bar is **NOT met** by any agent: val overall is 0.799 against the 0.88 target, and L10 is 0.065 against 0.65. This selection only picks the agent for the single pre-registered test evaluation.

## Mechanical rule application
Task rule: highest val overall Success@3, ties broken by L10, and the agent must be compliant. All runs: val split, seeds 0 1 2, 300k steps, 1600 flights per seed.

| Candidate (compliant, 3-seed, 300k) | Overall | per seed | L8-10 pooled | L10 | coll/flight |
|---|---|---|---|---|---|
| **r3/c1 NOMARK (B1 + O action bonus)** | **0.799** | .796 .802 .798 | **0.383** | **0.065** | **2.13** |
| r3/c2 R1 (B1 + in-attempt jumps + closure) | 0.787 | | 0.332 | 0.033 | 2.04 |
| r3/c2 R2 (B1 + in-attempt jumps) | 0.786 | | 0.334 | 0.052 | 2.04 |
| B1 r2/c3 main (= r3/c3 R0 re-run) | 0.785 | .790 .783 .782 | 0.332 | 0.046 | 2.32 |
| r3/c1 SHUF | 0.781 | | 0.310 | 0.050 | 2.45 |
| r3/c1 MAIN (marking) | 0.773 | | 0.282 | 0.037 | 2.54 |
| r2/c1 B0 | 0.743 | | | 0.006 | 2.32 |
| PPO baseline | 0.192 | | 0 | 0 | 6.6 |

How the candidate fares under each rule:
- **Task rule:** NOMARK has the highest overall score (0.799), and every one of its three seeds beats every B1 seed. No tie-break is needed.
- **Round-3 rule declared in r3/RESEARCHER.md before the results:** this rule picks the highest L8-10 pooled score, subject to overall >= B1 - 0.01 and collisions <= 4. NOMARK has 0.383, which is +0.051 over B1 and outside the 0.02 tie band. Its overall is 0.799 (needs >= 0.775) and its collisions are 2.13 (needs <= 4). It is **also selected** under this rule. The "marking must beat its no-marking fallback" clause does not apply, because NOMARK writes no marks.
- **Compliance:** I checked r3/c1/COMPLIANCE.md and the code path. In letter the agent obeys THE MAJOR RULE. O is learned from hindsight labels (the drone's own visits and bumps). The offsets are multiples of the learned D. Ray directions are never used, and motors are only indices. There is no map, BFS or A*. The bonus is a weighted score term, not an if-then rule. NOMARK has no SEEN table, which removes the single riskiest structure in r3/c1. Inherited items flagged for the auditor: the rint key quantiser, the B_sa override, loop-erased replay of the drone's own actions, and hand constants (K=8, tau 0.8, beta_v 1.0, w_u 1.0, gate 0.85/0.80).

## Caveats on the selection (honest framing for the paper)
1. **Uncontrolled mechanism.** No shuffled-depth control was run for NOMARK. The MAIN-vs-SHUF control showed no vision effect for the marking variant. The +0.051 at L8-10 over B1 (per seed +0.019, +0.065, +0.071) is below that track's pre-declared 0.08 SUPPORTED bar. So NOMARK is selected on its **score**, not on a claim that vision causes the gain. The paper must not claim a vision effect unless ablation 2 below supports one.
2. **Winner's curse.** NOMARK is the maximum of roughly 10 val arms. A regression toward B1 (about 0.785) on test should be expected. The prediction is declared below.
3. **Diffuse exploration side-effect.** First-attempt success at L1-L6 falls to 0.87-0.97, against about 0.99 for B1, and cells visited rise about 11%. Success@3 is unaffected at L1-L6.
4. **Sensor shift.** B1 already loses 0.066 overall under eval-only depth noise (r3/c3 R5). NOMARK has a second depth-driven head (O), so it may be more brittle on the unseen-species OOD set. This was not measured.
5. **Statistics.** CIs are flight-level and optimistic, because records carry no canopy id. Effects rest on 3 dev wirings.

## Pre-registered final ablations (component switched off; same agent file, test protocol identical)
1. `OCC_ON=0`: the learned occupancy bonus is off. This is exactly B1 (verified: flags-off smoke S1 equals the B1 smoke).
2. `OCC_ON=1 OCC_MARK=0 OCC_BONUS=1 OCC_SHUF=1`: O receives another drone's depth at inference. This is the missing vision control, and it tests whether the bonus gain is a vision effect.
3. `OCC_ON=1 OCC_MARK=0 OCC_BONUS=1 C3_MODE=off`: retry resumption by loop-erased replay is off. This is the search-structure lever that moved L8-10 by +0.129 on val.

(Visit-memory causality, -0.49 overall, is already established on val in r3/c3 R1. It needs no flag in this file, so I did not add one to the selected code.)

## Pre-declared expectations for the single test evaluation
- Overall Success@3 0.74-0.80. L10 0.02-0.08. Collisions 1.8-3.0 per flight. The stop bar will NOT be met.
- Ablation 1: about -0.01 to -0.05 at L8-10. Ablation 2: if its drop is under 0.02, the bonus gain is not a vision effect, and the paper must report it as such. Ablation 3: about -0.10 at L8-10.
- If the test overall falls below B1's val score by more than 0.04, report it as a winner's-curse regression, not as a new finding.

## What the programme established (for the write-up)
- The random body wiring is learned self-supervised in under 5% of the budget. Odometry is an exact signed permutation, bump AUC >= 0.99, and progress R^2 0.99. No direction is ever given.
- Episodic visit memory is causal: removing it takes overall from 0.785 to 0.299 and L8-10 to 0.
- Collision pricing cuts collisions from 16.2 to 2.3 per flight at no cost in success.
- Retry resumption by loop-erased replay of the drone's own path adds +0.129 at L8-10, and informed target choice adds +0.085.
- Learned scorers stacked on the counts were null or negative: Q_H, E, DQN with weight sharing, and occupancy marking. In-attempt jumps were null on success and reduced collisions.
- The remaining wall is search volume inside one attempt. 78% of failed L8-10 flights were still discovering new cells at timeout. Descent is not the proximal cause, because the result is at the floor.
- Overall: 4.2x PPO (0.799 vs 0.192), with about 3x fewer collisions. The hardest levels remain unsolved.

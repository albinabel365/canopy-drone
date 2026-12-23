# Pre-registration: can a hierarchical AI research team discover a quick-learning, generalising
# obstacle-course learner for a randomly wired drone?

Written 2026-12-23, before any research-agent round was run. The SHA-256 of this file is recorded
in `PREREGISTRATION.sha256`. Calibration runs done before writing it: random policy, oracle and PPO at
300k steps on the development (val) split only. Test and OOD canopies were generated and sealed, but not
flown by any agent.

## 1. Question
A drone with a 360° depth camera (6×5×5 rays, range 8), a compass to its goal and a bump sensor must
climb through a procedurally generated tree canopy (10 difficulty levels) and reach a goal in the sky.
Its body is randomly wired per run, so no hand-written direction rule can work. Can an AI research
hierarchy (1 researcher → 3 collaborators → 3 workers, iterating) produce a *learning* method that, within
**300,000 training drone-steps**, flies unseen canopies, including a forest species it has never seen,
with high success and few collisions and retries?

## 2. Environment (frozen: harness/, verified)
- Levels 1–10. Validation statistics per level: layers 2→11; oracle path 22.6→136.3 moves; detour
  ratio (oracle / Manhattan) 1.03→2.80; 30% of level-10 flights *require* flying down at least once.
- Every flight is BFS-verified solvable. Harness check: the oracle reached 100% success with 0 collisions
  under two random wirings.
- 3 attempts per flight; attempt step limit = 4 × oracle + 40.
- Wiring: random signed-permutation camera frame, independent compass frame, random 6-way motor permutation.

## 3. Splits
| split | canopies | wirings (seeds) | who may use it |
|---|---|---|---|
| train pool | 150 per level | any | agents, during training |
| val | 20 per level × 8 drones | dev wirings 0, 1, 2 | agents, for development |
| **test** | 40 per level × 8 drones (3,200 flights per wiring) | **fresh wirings 100–104** | final evaluation only, once |
| **OOD** | 20 per level × 8 drones, secret "frond" species (32×32, tilted fronds, irregular layer gaps, diagonal twigs) | fresh wirings 100–104 | final evaluation only, once |
| finale | 1 wide OOD forest, 252 drones, goals spell "HAPPY NEW YEAR 2027" | wiring 100 | demonstration only, no claims |

## 4. Research hierarchy protocol
- Researcher (Claude Opus 5.5, medium effort): System-2 meta-reasoning over all tracks; issues directives.
- 3 collaborators (Claude Sonnet 5.5, medium): turn a directive into a detailed method and experiment plan,
  then reflect on the results and propose next steps.
- 3 workers (Claude Sonnet 5.5, medium): implement and run the experiments (val split, dev wirings only).
- A round is researcher → collaborators → workers → collaborators → researcher. **Maximum 3 rounds.**
- Early stop: the researcher may select a final candidate once one reaches, on val (3 dev wirings),
  overall Success@3 ≥ 0.88 and level-10 Success@3 ≥ 0.65. After round 3 it must select its best candidate.
- **Exactly one** candidate goes to the final test. It is first audited for rule compliance (RULES.md) by an
  independent auditor agent. If the audit fails, the next-best candidate is audited instead (at most 2 tries).

## 5. Final evaluation (run once, by the PI)
Methods on test and OOD, 5 fresh wirings each, training budget as stated:
- **Candidate** (300k), **PPO** (300k), **PPO-10×** (3M), **Random** (0), **Oracle** (map + wiring known; upper bound).
- Up to 3 ablations of the candidate, named by the researcher at selection, run as analysis only.

Primary endpoint: **Success@3** = the fraction of flights reaching the goal within 3 attempts.
Secondary: collisions per flight, attempts per flight, first-attempt success, clean-flight rate (first
attempt, 0 collisions), path efficiency (oracle / steps), learning curves.

Statistics: hierarchical bootstrap (resample wirings, then canopies within level; 10,000 reps) for
95% CIs of each metric and of paired differences between methods (same canopies, same wirings).

## 6. Success criteria: the research effort "succeeded" only if ALL hold
- **C1 Competence:** test Success@3 ≥ 0.85 over all levels, and ≥ 0.60 at level 10.
- **C2 Generalisation:** OOD Success@3 ≥ 0.75, and (test − OOD) ≤ 0.10.
- **C3 Quick learning:** candidate − PPO(300k) > 0 with the 95% CI excluding 0, *and* candidate − PPO-10×(3M)
  has a 95% CI lower bound > −0.02 (at least as good as standard RL given 10× the experience).
- **C4 Care:** collisions per flight on test are no higher than PPO(300k)'s (CI upper bound of the
  difference < +1.0).
- **C5 Body-agnostic:** each of the 5 fresh wirings individually reaches test Success@3 ≥ 0.75.
- **C6 Compliance:** the independent audit passes (it learns; nobody hard-codes directions).

Any failed criterion is reported as a failure of that criterion. No criterion will be changed after
the hierarchy starts. Everything is reported, including failed tracks.

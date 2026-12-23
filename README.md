# The Drone Nobody Told Which Way Was Up

Code, data and full lab notebook for a pre-registered study. A hierarchical AI research team (1 Claude Opus 5.5 researcher,
3 Claude Sonnet 5.5 collaborators and 3 Claude Sonnet 5.5 workers) invented a quick-learning navigation learner for a randomly wired
drone in procedurally generated tree canopies.

**Headline (sealed test, 5 fresh wirings, 300k training steps):**

| | Unseen canopies | Unseen forest species | Collisions/flight | Level 10 |
|---|---|---|---|---|
| AI-invented learner (300k) | 80.4% [79.7, 81.0] | 79.6% | 1.7 | 4.4% |
| PPO (3M, 10× experience) | 60.5% | 60.7% | 6.3 | 0% |
| PPO (300k) | 30.3% | 0.8% | 8.3 | 0% |

5 of the 6 pre-registered criteria passed. Competence at level 10 failed.

## Layout
| path | what |
|---|---|
| `RULES.md`, `PREREGISTRATION.md`, `PREREGISTRATION.sha256` | the task, the rules and the pre-registration (hashed together with the harness before any agent ran) |
| `harness/` | frozen simulator: canopy generator, batched environment with random wiring, and the runner that enforces the budget |
| `baselines/` | random agent, PPO, BFS oracle (reference only) |
| `workspace/r1..r3/` | the AI lab notebook: RESEARCHER.md, METHOD.md, RESULTS.md, REFLECTION.md and agent code for every arm |
| `workspace/FINAL_SELECTION.md`, `workspace/final/` | the researcher's selection, the final agent and its 3 ablations |
| `workspace/workflow_result.json` | structured outputs of all 33 agent calls |
| `final_eval.py`, `run_final.sh` | the one-shot sealed evaluation |
| `analysis.py`, `results/final/` | hierarchical bootstrap, criteria and raw per-flight records |
| `finale.py`, `results/finale/` | the HAPPY NEW YEAR 2027 demonstration (252 drones) |
| `released/canopy_secret/` | the secret OOD generator and test salt, released after the evaluation |
| `diagrams/`, `paper/` | figures and the manuscript (.docx) |

## Reproduce
Python 3.12, numpy, torch (CPU), scipy, matplotlib.
```bash
python -m harness.prebuild val 20 && python -m harness.prebuild train
python -m harness.run --agent workspace/final/agent.py --seeds 0 1 2 --budget 300000 --split val --out val.json
# sealed test (needs the released secret folder next to this repo folder):
cp -r released/canopy_secret ../canopy_secret
CANOPY_FINAL=1 python -m harness.prebuild test 40 && CANOPY_FINAL=1 python -m harness.prebuild ood 20
CANOPY_FINAL=1 python final_eval.py candidate workspace/final/agent.py 300000
python analysis.py
```
Training takes about 4 minutes per seed on one CPU core. The full exam takes about 25 minutes per seed.

## Rules in one line
The body is randomly wired per run (camera frame, compass frame, motor map: about 1.7 million bodies), so no one can tell the drone left, right, up or down. It has to learn them.

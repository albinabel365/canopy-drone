# The Canopy Challenge — rules for research agents

## The task
A drone starts on a forest floor beneath a tree canopy. It must climb through up to 11 leaf
layers, with gaps that do not line up, twig walls, dead-end pockets and (at level 10) rooms that can
only be left by flying back DOWN. Then it must reach a goal point in the open sky above. The levels
run from 1 (2 loose layers) to 10 (11 dense layers, mazes). Every canopy is verified solvable.

The drone has:
- a **depth camera**: 6 faces x 5 x 5 rays, range 8 voxels (obs[0:150], value = distance/8, 1.0 = nothing seen).
  Index = face*25 + row*5 + col. Faces are the 6 axis directions of the *camera's own frame*.
- a **compass**: unit vector to its goal in the *compass's own frame* (obs[150:153]) and distance/32 (obs[153]).
- a **bump sensor**: obs[154] = 1 if the previous command hit something.
- **6 motor commands** (actions 0..5), each moving one voxel in some world direction.

**The body is randomly wired for every run (seed).** The camera frame, the compass frame and the
motor-to-direction mapping are each an unknown random rotation/reflection/permutation, so
"action 4 = up" or "face 0 = forward" are not true in general. The drone must *learn its own body*.

Reward (fixed by the environment): metres of progress toward the goal, -1 per collision, -0.02 per step,
+5 on arrival. Each flight has 3 attempts. A timed-out attempt restarts the drone at its start (a "retry").

**Quality = success within 3 attempts, few collisions and few retries. Speed does not matter.**

## Budget and splits
- Training budget: **300,000 drone-steps per run** (counted and enforced by the harness). This is "quick
  learning": standard deep RL usually needs millions.
- The harness owns the loop. Your code is an agent module exposing `make_agent(obs_dim, n_actions, seed)`;
  see the docstring of `harness/run.py` for the act/observe/curriculum contract.
- Development split: `--split val` only (20 canopies x 10 levels x 8 drones by default). The final test
  canopies, a secret *different species* of forest and fresh random wirings are held back and
  run ONCE, at the end, by the human PI.
- Continual learning is allowed: `observe()` is also called during evaluation.
- The batch size N changes: training runs 16 canopies x 8 drones = 128 rows, evaluation 32 x 8 = 256 rows.
  Each row is one drone slot; a slot gets a new flight after `flight_done`.

Run: `python -m harness.run --agent <your agent.py> --seeds 0 1 2 --budget 300000 --split val --procs 3 --threads 1 --out <json>`
(about 40k env steps/s plus your agent's cost; keep each experiment under ~15 min wall-clock).

## THE MAJOR RULE: it learns. Nobody tells it left, right, up or down.
Forbidden (any one of these disqualifies a method):
1. Hand-written decision rules from observations to actions ("if the up face is close, try another action").
2. Hand-written calibration that identifies the wiring and then passes control to a hand-written controller.
3. Hand-written geometry or planning: turning depth rays into 3-D obstacle maps from known ray directions,
   or running A*/BFS/potential fields over such maps.
4. Reading anything except obs / reward / info: no simulator internals, cache files, harness state or
   `canopy_secret`. Do not edit anything in `harness/`.
5. Human demonstrations or oracle paths.

Allowed: any *learning* algorithm. That includes model-free or model-based RL, learned world models,
self-supervised predictors (for example, predicting the bump sensor or compass change from experience),
search or planning over *learned* models, intrinsic rewards or curiosity, count-based novelty, episodic
memory of raw observations, replay, evolution of parameters, curricula through `agent.curriculum`, and
general architectures (MLP, CNN over the 6x5x5 depth image, GRU, attention). Every mapping that
decides an action must have parameters fitted from the drone's own experience.

The final candidate's code is audited for compliance by an independent auditor before the final test.

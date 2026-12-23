# Round 1 - Principal Researcher notebook (System-2 meta-reasoning)

Date: 2026-12-23. No prior rounds. No candidate exists, so decision = CONTINUE.

## 1. What the numbers say before we start
- Random 0% Success@3. PPO (300k) 19.2% overall, falling with level: L1-L2 42%, L5 26%, L7 1.5%, L8-L10 0%.
  6.6 collisions/flight. Stop bar: overall >= 0.88 AND L10 >= 0.65. Gap to close at L10: 0% -> 65%.
- Ladder: oracle 22.6 moves (L1) -> 136 (L10); detour ratio 1.03 -> 2.80; 30% of L10 flights REQUIRE a descent.
  Step limit per attempt = 4 x oracle + 40 (L10 ~584 steps), 3 attempts -> ~1,750 steps of slack per L10 flight.
  So speed is NOT the constraint. The constraint is exploring systematically without repeating dead ends.
- Budget 300k steps / 128 slots = ~2,340 steps per slot = only ~4-30 flights per slot. A method whose
  competence depends on reward propagating through credit chains of 100+ steps (PPO, gamma 0.99) cannot get there.

## 2. First-principles diagnosis: why PPO needs millions of steps and fails to transfer
1. It must learn THREE unrelated things through ONE scalar reward: (a) its body (motor -> world motion,
   camera/compass frames), (b) local collision physics, (c) long-horizon search in a partially observed maze.
   (a) and (b) are cheap to learn with dense self-supervision. Only (c) is hard. PPO pays the RL sample cost for all three.
2. Reactive memoryless policy + partial observability: at L8-L10 the right move depends on WHERE IT HAS BEEN
   (dead ends, gaps already tried). A Markov MLP policy oscillates or loops. That alone explains L8-10 = 0%.
3. Retries are wasted: a failed attempt restarts at the same start in the same canopy, but PPO has no
   episodic memory across attempts, so attempt 2 repeats the dead end from attempt 1.
4. Transfer: a policy that memorises "pattern in camera -> action k" depends on the statistics of the training canopies.
   Predictors of LOCAL physics (will action a bump? how much does action a change goal distance?) do not depend on
   the canopy or the species. The OOD "frond" species changes shapes, not physics.

## 3. Structure a learner can use without breaking THE MAJOR RULE
- Dense self-supervised signals at EVERY step: the bump bit (collision label for (obs, a)), the compass change
  (goal-offset delta for action a), and the reward itself (= progress - collision - step). That is ~300k labelled
  examples, compared with a few thousand flight outcomes for RL.
- The body has a fixed linear structure: each motor moves one voxel along a fixed (unknown) axis, so
  E[delta goal-offset | a] is a constant 3-vector per action in the compass frame. Regression learns it in
  ~100 non-bump steps. This is LEARNED odometry (allowed: parameters fitted from experience), not a calibration
  handed to a hand-written controller, provided the decision-maker is a learned model or objective.
- Goal offset = compass unit vector x distance x 32 is a near-Markov position key. Caveat: distance is clipped at 32,
  so far from the goal only the direction is exact. The robust alternative is learned dead-reckoning: integrate the
  learned per-action displacement on non-bump steps.
- Episodic memory of raw observations and count-based novelty are explicitly allowed. Within a flight (and across
  its 3 attempts) the agent can remember which positions and actions it already tried. Dead-end escape and
  backtracking (L10 descents) then come from novelty, not from a "go down" rule.
- Continual learning during eval is allowed (observe() runs at eval), so predictors keep adapting to new canopies.
- Curriculum via agent.curriculum(stats): learn body and collisions on L1-L4 first, then shift weight to hard levels.

## 4. Compliance red lines every track must respect (the audit is criterion C6)
- No fixed formula like "if face k is close, avoid action j". Every ray->action relation must be a fitted weight.
- Do not decode depth rays into a 3-D occupancy map using known ray geometry (rule 3). Memory of EXPERIENCED
  transitions, keyed on a learned position (compass offset / learned odometry), is fine.
- Any action-selection objective must be built from learned predictors (reward model, bump model, value,
  novelty counts). Its few scalar trade-off weights are hyper-parameters and should preferably be fitted
  (for example, a learned reward model already prices collisions at -1).

## 5. Three diverse bets (one per collaborator)
- C1 "Learned one-step world model + episodic novelty" (no RL credit assignment at all). Hypothesis: almost all
  of the difficulty is local. A learned reward model r_hat(obs,a) (= predicted progress - predicted collision cost)
  plus a within-flight count-based novelty bonus over learned position keys gives a systematic depth-first search
  that escapes dead ends. Fastest to build and cheapest to run. My prior favourite (~50% chance to reach L10 >= 0.65).
- C2 "Action-centric, weight-shared value learning" (RL with the right inductive bias). Hypothesis: PPO fails because
  of its representation. Learn the body by self-supervision (which camera rays / compass axes are "in front of" each motor),
  then score every action with ONE shared Q-network over action-centric features plus memory features (visit counts),
  trained by n-step double DQN with replay. Equivariance gives 6x the data per sample and carries over to any wiring.
  Tests whether learned long-horizon value beats one-step greed at L8-L10.
- C3 "Experience graph + frontier planning (Go-Explore style) with learned edges". Hypothesis: L10 dead-end rooms
  need GLOBAL backtracking, which local novelty may do inefficiently. Build a per-flight graph of experienced states
  (learned position key) and of experienced or predicted-free transitions. Choose frontiers by a learned goal-progress
  score and travel there along edges already flown. Keep the graph across the 3 attempts so retries never repeat
  a dead end. Tests whether explicit memory structure is what L10 needs.

Diversity check: C1 = model-based greedy, no value function; C2 = model-free value with equivariant features;
C3 = non-parametric memory + planning over the experienced graph. All three will probably share the cheap learned
body and bump predictors, but they solve the long-horizon search problem in different ways.

## 6. Common reporting requirements (so the round-2 meta-reasoning has comparable evidence)
- Always val, seeds 0 1 2, budget 300000, --procs 3 --threads 1, JSON in workspace/r1/ci/.
- Report: overall and per-level Success@3, L10 Success@3, collisions/flight, attempts/flight, first-attempt success,
  train s + eval s per seed, spread across seeds. Plus at least one ablation that isolates the track's key idea.
- Report learning speed: steps until bump-predictor AUC > 0.95 and action->compass model R^2 > 0.9 (if used).
- Flag any component the auditor might call a hand-written rule, and state why it is learned.

## 7. What would change my mind / plan for round 2
- If C1 reaches >= 0.8 overall but L10 << 0.65: graft C3's cross-attempt graph memory onto C1.
- If C2 beats C1 at L8-L10: long-horizon value matters, so combine C2's value head with C1's predictors.
- If all fail at L10 with few collisions but many timeouts: the bottleneck is exploration order, so study frontier scoring.
- If collisions dominate: the bump predictor or its weighting is the bottleneck, so run a calibration study.

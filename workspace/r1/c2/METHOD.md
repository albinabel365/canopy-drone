# Round 1 / Collaborator 2 - METHOD
Track: **Action-centric, weight-shared value learning** (equivariant n-step double DQN with learned self-supervised features and per-flight memory features).
Files for this track go in `workspace/r1/c2/` (agent: `agent_c2.py`, logs, result JSONs, `RESULTS.md`).

## 0. One-paragraph idea
The body wiring (camera frame, compass frame, motor map) is random per run, so a network that ties "output unit k" to a fixed direction must re-learn the wiring through the scalar reward, and it learns each of the 6 actions with 1/6 of the data. Instead we first learn, by **dense self-supervision** (bump bit, compass change), what each motor command *does* and *which camera rays look along the direction it moves*. These learned per-action models define a feature vector f(obs, a) for each action. ONE shared network Q(f) scores each action from its own feature vector. All 6 actions train the same weights, and the network never sees an absolute direction, so it is wiring-invariant by construction. Within-flight visit counts, kept in a learned odometry frame, give the memory a Markov MLP lacks, so dead ends are not repeated within an attempt or across the 3 attempts. Long-horizon value comes from n-step double DQN with replay (each sample reused ~16 times, versus PPO's few epochs on on-policy data).

## 1. Notation
N = batch rows (128 train / 256 eval). Obs x = [d(150) depth/8 (1.0 = nothing), c_unit(3), c_dist (= dist/32, clipped at 1), bump(1)]. Actions a in 0..5. z = 1 - d (proximity; an adjacent voxel gives d = 1/8, z = 0.875).

## 2. Stage 1: self-supervised "body" learner
All data come from the agent's own transitions (x_t, a_t, x_{t+1}). Rows with flight_done/attempt_failed (next_obs belongs to a new flight) and padding rows (active_before False) are discarded. Stage-1 buffer: ring of 60k samples (float16): z_t (150), a_t, bump_{t+1} = next_obs[154], compass offset c_t and c_{t+1}, valid flag.

### 2.1 Per-action bump model (logistic, 6 x 301 weights)
logit_a(x) = b_a + w1_a . z + w2_a . z^8. (z^8 is a fixed generic monotone basis that makes "something touching" separable; it is not a threshold or a direction.) Loss: BCE on the column of the executed action, label = bump_{t+1}, plus L1 1e-4 on w. Adam lr 3e-3, batch 1024, one step per batched env step until the snapshot, then one every 4. Because the body is random, the weight mass of action a ends up on whichever camera face/rays look along motor a's world direction. Nobody tells it which.

### 2.2 Per-action displacement model (learned odometry), running mean
Delta_a (3-vector, compass frame) = running mean of (c_{t+1} - c_t) over transitions with bump = 0 and both compass distances unclipped (c_dist < 1), where c = c_unit * c_dist * 32. Also keep the residual std r_a. This is regression fitted from experience (what each action does to the goal offset). Action a is "Ready" when n_a >= 30 and r_a < 0.15.
Learned relations (all derived from Delta, none hand-written):
- opp(a) = argmin_b cos(Delta_a, Delta_b): the action that undoes a.
- lat(a) = the other 4 actions.
- prog_a(x) = - g_hat . Delta_a with g_hat = c_unit: learned expected change of goal distance for action a.

### 2.3 Learned action-centric attention features
Per action a, s_a = max(w2_a, 0) / (max_i w2_{a,i} + 1e-6) (learned relevance of each ray to a collision after a). Softmax attention alpha_a^k = softmax(kappa_k * s_a) over the 150 rays for kappa in {20, 6, 2} (sharp, medium, broad), applied to both bases (z and z^8): 6 attended numbers per action, packed in a (300 x 36) matrix A so all come from one matmul C = [z, z^8] @ A. The three kappa are the only non-fitted numbers in this block.

Snapshot rule ("stabilised"): check every 2k steps from step 8k; take the snapshot when all 6 actions are Ready, the bump model skill on the newest 5k samples (held out, newest 10% not trained on) has Brier skill >= 0.5 versus the base rate, and A changed little since the previous check (mean cosine of s_a >= 0.95). Hard cap: snapshot at 40k even if not met (flag it in the report). The Q network uses the **frozen snapshot copy** of A, W, Delta (so replay features stay consistent). Stage 1 keeps learning for diagnostics but no re-snapshot is done (state this as a limitation). Log the snapshot step and every criterion value each 2k steps: this is the "steps for learned features to stabilise" deliverable.

## 3. Action-centric feature vector f(x, a, mem), F = 41
| block | dim | content |
|---|---|---|
| front | 6 | C_a (the 6 attended numbers of action a) |
| back | 6 | C_opp(a) |
| sides | 12 | mean and max over the 4 lat(a) of C_b |
| bump | 3 | sigmoid(logit_a), sigmoid(logit_opp(a)), max over lat of sigmoid(logit_b) |
| goal | 4 | prog_a, max and min of prog over lat(a), c_dist |
| memory | 4 | log1p N_f(next_a), log1p N_att(next_a), log1p tried(key,a), log1p bumped(key,a) |
| state memory | 2 | fraction of the 6 neighbour keys with N_f = 0, fraction of 6 actions already bumped at this key |
| attempt | 4 | one-hot attempt index (3) and t_in_attempt / 600 |
The same function is applied to all 6 actions; only the roles (front/back/sides) differ. Before odometry is Ready, the memory blocks are zero.

## 4. Memory in a learned odometry frame (per drone slot)
p (3-vector) = sum of Delta_a over executed (non-bump) actions since the attempt start; key = tuple(round(p)). Per-slot dictionaries (reset on new_flight, kept across new_attempt of the same flight, because the start cell is the same):
- N_f[key]: visits over the whole flight; N_att[key]: visits in the current attempt (reset on new_attempt),
- tried[(key,a)], bumped[(key,a)] counts.
next_a key = round(p + Delta_a). This is episodic count-based novelty (allowed by RULES). It encodes no direction, only "I have been here / bumped here". p is reset to 0 on new_attempt and new_flight.

## 5. Value learning
- Q(f) = MLP 41 -> 128 -> 128 -> 1, ReLU, shared by all actions: q_a = Q(f(x, a)). About 22k parameters.
- n-step (n = 10) double DQN: y = sum_{k<n} gamma^k r_{t+k} + gamma^n Q_target(f(x_{t+n}, a*)), a* = argmax_a Q_online(f(x_{t+n}, a)). Windows are truncated at flight_done / attempt_failed (terminal, no bootstrap, per harness contract). gamma = 0.98 (deviation from 0.97 in the directive: horizon ~50 steps rather than 33, since L10 detours are long; state this in the report).
- Learning reward r = env reward + beta * 1[N_f(next key) == 0 before this step], beta = 0.05 (first-visit-in-flight novelty bonus, a hyper-parameter, removed in ablation B). Env reward already has progress, -1 per collision, -0.02 per step, +5 arrival.
- Huber loss, Adam lr 5e-4, grad-clip 10, target soft update tau = 0.005 per gradient step.
- Replay: ring of 100k n-step transitions. Per transition (float16): F_s (6 x 41), chosen a, n-step return R, gamma^k, terminal mask, F_next (6 x 41, zeros if terminal). About 200 MB per process.
- Updates: train: 4 gradient steps of batch 512 per batched env step once step >= snapshot (replay ratio ~16). Eval: 1 gradient step per 4 batched steps (continual learning; if eval time is too long, raise the period and report it).
- Exploration: epsilon = 1.0 until the snapshot (this is the self-supervised data collection phase); then linear 1.0 -> 0.10 by step 100k, then 0.10 -> 0.03 by 250k; eval epsilon = 0.02 (collisions are scored). No action masks, no hand rules: repeats are discouraged only through the learned Q on memory features.
- Curriculum agent.curriculum(stats), stats[l] = (n, success): weight_l = gate_l * (0.3 + (1 - s_l)), gate_l = 1 for l <= 3, else 1 if s_{l-1} >= 0.3 and n_{l-1} >= 10, else 0.15. Return None (uniform) before the snapshot.

## 6. Pseudocode (worker implements; do not copy blindly)
```
act(obs, info):
  reset per-slot state on info.new_flight (p, N_f, N_att, tried, bumped) / info.new_attempt (p, N_att)
  finalize pending n-step windows whose bootstrap state is this obs: F_next = F(obs)   # one-step pipeline delay
  F = build_features(obs, mem)                 # (N, 6, 41): frozen A, W, Delta, relations, counts
  q = Q_online(F)                              # (N, 6)
  a = argmax q; with prob eps(t) replace by uniform random action
  keep F, a in the window ring
observe(obs, a, r, next_obs, info):
  valid = info.active_before & ~(info.flight_done | info.attempt_failed)
  stage1.add(obs, a, next_obs, valid); stage1.maybe_step(); stage1.maybe_snapshot()
  moved = next_obs[154] == 0 -> p += Delta_a (snapshot Delta if Ready); update counts at the new key
  r_learn = r + beta * novel
  push r_learn, done to window ring; emit n-step transitions (done rows: all open windows, terminal)
  gradient steps per Sec. 5
```
Handle the batch-size change 128 -> 256 between train and eval like baselines/ppo_agent.py (rebuild rings and per-slot state; new_flight flags re-initialise memory).

## 7. Compute estimate
Env 300k steps ~8 s. Agent per act call (N = 128): matmul + features + 768 dict lookups + Q forward on 768 x 41: ~4 ms x 2340 calls = ~10 s. Gradient steps: ~9k x ~20 ms = ~3 min worst case. Eval: PPO eval was 180 s; add ~6 ms x ~30k calls = ~3 min, updates ~1 min. Expected per seed: train 3-4 min + eval 5-6 min = 9-11 min, 3 seeds in parallel (--procs 3 --threads 1). Under the 15 min cap. If the first smoke test projects > 13 min, halve the gradient steps (2 per batched step) and say so.

## 8. Why the features are *fitted*, not hand-written (audit notes)
| item | what is learned | fixed hyper-parameter / structural prior (declare in report) |
|---|---|---|
| bump model | all 6 x 301 weights by SGD on the agent's own bump labels | basis (z, z^8), L1, lr |
| attention | derived from the learned weights | kappa in {20, 6, 2} |
| Delta_a | regression of compass change on non-bump steps | integer rounding of p for count keys |
| opp(a), lat(a), prog_a | functions of learned Delta | structural prior that motors come in opposite pairs (no obs -> action rule) |
| counts | experience memory | beta = 0.05 novelty bonus |
| Q | all weights by DQN | architecture |
No term maps an observation to an action except the learned Q (plus epsilon-random). No ray direction, face index or motor index is interpreted by hand. Before the snapshot the policy is uniform random. Flag in the report: (i) opp(a) prior, (ii) rounding keys, (iii) novelty bonus.

## 9. EXPERIMENT PLAN (worker): max 3 harness runs, each <= 15 min wall-clock
Common command: `cd c:/Work/claude_code/medium_articles/canopy && python -m harness.run --agent workspace/r1/c2/<agent>.py --seeds 0 1 2 --budget 300000 --split val --procs 3 --threads 1 --out workspace/r1/c2/<name>.json`
Before the 3 runs: implement and smoke-test with tiny runs (`--seeds 0 --budget 30000 --n_per_level 2 --levels 1 2 3`, each <= 3 min; report how many; not used for claims). Smoke checklist: no crash at the 128 -> 256 batch switch; snapshot step found; Delta_a residual < 0.15; for each action the top attention face and the opp(a) pairing are consistent (Delta_a ~ -Delta_opp(a)); key re-visit rate sane; act cost per call.
Never use test/ood/finale splits, never read caches, never edit harness/.

**Run 1: MAIN** (`agent_c2.py`, out `main.json`). Report overall and per-level Success@3, collisions/flight, attempts/flight, first-attempt success, each seed separately (spread), train/eval seconds, snapshot step per seed, learned-relation sanity, learning curve (success per 25k-step bin from `curve`).
- Supported if overall >= 0.45 (over 2x PPO's 19.2%) AND pooled L8-L10 >= 0.15 AND collisions/flight < 6.6.
- **Refuted if** overall < 0.25 (within seed noise of PPO's 19.2%) OR pooled L8-L10 < 0.05 OR the snapshot is hit only by the 40k cap on >= 2 seeds (features did not stabilise).
- 0.25-0.45: weak support; rely on the A/B contrasts.

**Run 2: Ablation A, no weight sharing** (`agent_c2_A.py`, out `ablA.json`). Identical (stage 1, odometry, memory counts, curriculum, n-step DDQN, eps, replay, updates) except the network: input = [raw obs 155, attempt one-hot + time (4), per-action memory in index order: log1p N_f(next_a), log1p N_att(next_a), log1p bumped(key,a) for a = 0..5 (18), state memory (2)] -> 128 -> 128 -> 6 outputs (unshared per-action heads). Tests whether the gain comes from action-centric weight sharing.
- Sharing hypothesis **refuted if** MAIN - A < +0.05 overall pooled, or MAIN fails to beat A on at least 2 of 3 seeds. Supported if MAIN - A >= +0.10.

**Run 3: Ablation B, no memory** (`agent_c2_B.py`, out `ablB.json`). MAIN with all memory features removed (counts, tried/bumped, state memory, attempt one-hot, t_in_attempt; F = 29 dims) and beta = 0. Tests whether per-flight and across-retry memory matters for long horizons.
- Memory hypothesis **refuted if** MAIN - B < +0.05 on pooled L6-L10 Success@3 (a Markov DQN suffices).

Order: Run 1 first, then 2 and 3 (they may run concurrently only if total procs <= 9 and CPU use stays within 12 cores). A run that crashes before finishing, fixed and rerun, does not count; state it. Write `workspace/r1/c2/RESULTS.md` with tables, per-seed numbers, timings, ablation deltas with each refutation criterion evaluated literally, exact deviations from this METHOD, and compliance flags. Do not tune hyper-parameters on val between runs beyond bug fixes: report exactly what was run.

## 10. Brief for the worker (copy)
Implement `workspace/r1/c2/agent_c2.py` (and the two ablation variants via a flag or copies) following Sections 2-6: (1) stage-1 learners (per-action logistic bump model on [z, z^8], per-action mean compass-delta regression) with the snapshot/stabilisation rule; (2) per-action attention features from the frozen learned weights and learned opp/lat relations from Delta; (3) learned-odometry count memory per slot (reset on new_flight, kept across attempts, N_att reset on new_attempt); (4) shared 41->128->128->1 Q, n=10 double DQN, gamma 0.98, replay 100k float16, 4 grad steps of batch 512 per batched step in train, 1 per 4 in eval, eps schedule, novelty beta 0.05, curriculum; (5) logging of snapshot step, Delta residuals, per-action attention face, timings. Watch: n-step windows across terminal flags, the one-step pipeline delay for bootstrap features, discarding transitions whose next_obs is a new flight, the 128 -> 256 batch switch, and never interpreting a ray index, face index or action index by hand. Run MAIN, then A, then B as specified, evaluate the refutation criteria literally, write RESULTS.md. Max 3 harness runs of <= 15 min each plus declared tiny smoke tests.

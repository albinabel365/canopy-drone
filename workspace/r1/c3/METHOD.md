# R1 / C3 METHOD: Experience graph + frontier planning across attempts ("EGF")

## 0. Summary
Three learned parts plus one episodic memory.
(L1) A shared MLP trunk with per-action heads predicts, from raw obs, P(bump | obs, a) and E[progress | obs, a].
(L2) A learned odometry table D[a] (one 3-vector per motor), fitted by regression of the compass-offset change on the
action, gives a position key by dead-reckoning over non-bump steps.
(M) Per flight, a graph of experienced nodes (keys) and experienced edges (key, a) -> key' (bump outcomes included) is kept
ACROSS the 3 attempts (start key is always 0, canopy identical).
(P) Action choice = best untried action at the current node (learned scores); when none is acceptable, travel along
experienced edges to the best-scoring frontier (node, untried action). No ray direction is ever used. No action is named by a human.

## 1. Harness facts used (verified in harness/env.py)
- A non-bump step moves exactly 1 voxel; a bump leaves the position unchanged (bump bit obs[154] is exact).
- reward = (d_prev - d_new) - 1*bump - 0.02 + 5*reached; d is Euclidean distance to goal.
- obs[150:153] = unit vector to goal in the compass frame, obs[153] = min(d/32, 1). Goal offset g = u*32*obs[153] is exact when
  obs[153] < 1; otherwise only the direction is known.
- Retry: same start, canopy, goal; `info['new_attempt']`. New canopy: `info['new_flight']`. Slots: 128 train rows / 256 eval rows.
- One seed = one wiring, constant in the run. So D[a] is learned once and transfers to every canopy and species (body property).

## 2. Components

### 2.1 Learned predictor net (L1), PyTorch CPU
- Input obs (155). Trunk Linear(155,128)-ReLU-Linear(128,128)-ReLU. Heads: bump logits (6), progress (6). Head k = action k
  (which motor is which is learned, never named).
- Loss on the action actually taken: BCE(bump_logit[a], bump') + Huber(prog[a], r_prog), weights 1:1, with
  r_prog = r - c0 - c1*bump' - 5*reached (progress component only, see 2.3). bump' = next_obs[154].
- Replay: ring buffer 120k transitions (obs float16). Update every 16 batch-steps, 4 minibatches of 2048, Adam lr 1e-3 -> 3e-4
  cosine. Continues in eval (continual learning). Cost: well under 1 min per seed.

### 2.2 Learned odometry D (L2)
- Data: transitions with bump'=0, obs[153]<1 and next_obs[153]<1. dg = g' - g.
- D[a] = running mean of dg per action (sums + counts). K[a] = round(D[a]) once count[a] >= 25 and per-action residual std < 0.2;
  until all 6 are valid the agent is in warm-up mode.
- Key p = sum of K[a_t] over non-bump steps since attempt start. New attempt -> p=0. Bumps never change p. Works when the compass
  is saturated (g never used for the key after K is known).
- Re-estimate every 16 batch-steps; if any K changes, flush graphs (should not happen after warm-up; log it).
- Compliance: K is a fitted parameter of a learned forward model (action -> state change). It decides nothing.

### 2.3 Progress decomposition (L3)
- Running least squares r ~ c0 + c1*bump' on non-reached transitions gives c0 ~ -0.02, c1 ~ -1 FROM DATA (not hard-coded). The residual is the
  progress in metres. prog(node) = sum of residuals along the first-visit path (immune to compass saturation).

### 2.4 Experience graph (M), per row
- node: {prog, pred_prog[6], pred_bump[6] (cached from the net at first visit), tried[6] in {None, next_key, BLOCKED}}.
- Cleared at new_flight, KEPT at new_attempt. Cap 4000 nodes. A bump marks (node,a) BLOCKED permanently (static canopy).

### 2.5 Policy (P)
1. Warm-up (first ~3000 train row-steps or until D valid): random untried action at the node.
2. Else U = untried actions at the node with cached P_bump < tau_b. If U nonempty choose argmax_{a in U} pred_prog[a] - beta*P_bump[a]
   (ties within 0.05: random).
3. Else FRONTIER SELECTION: BFS over flown edges gives path length L(n). For all (n,a) untried (P_bump >= tau_b allowed, penalised):
       F(n,a) = prog(n) + pred_prog[n,a] - beta*P_bump[n,a] - lambda*L(n)
   Pick argmax, follow the recorded edge labels to n, execute a. Replan on arrival or if a plan edge bumps.
4. No frontier left: pick the least-tried action (count-based), i.e. reset exploration.
Hyper-parameters: tau_b=0.35, beta=1.0 (the environment's own collision price), lambda=0.05. Not tuned on L10; the plan has no sweeps.
- Retry: new attempt starts at key 0 with the full graph; step 3 jumps to the best frontier instead of repeating the failed route.
- Descents / dead-end rooms: an exit that needs "down" is just a frontier with low predicted progress; it is reached when better
  frontiers are exhausted. No "go down" rule exists.

### 2.6 Curriculum / continual learning
agent.curriculum: weights [3,3,2,1,1,1,1,1,1,1] for the first 60k train steps (learn D and predictors in easy canopies), then None.
Updates continue in eval. The policy is the planner over learned predictors, so "training" = fitting L1-L3 (good by ~100k steps).
Graphs are per flight and never carried between flights.

## 3. Why graph search is allowed
RULES.md allows "search or planning over learned models" and "episodic memory of raw observations"; rule 3 forbids maps built from
known ray directions. EGF's graph (i) is built from transitions the drone itself executed, (ii) is keyed by a learned forward model
fitted by regression on its own compass changes, (iii) never reads which ray/face points where, (iv) every action-deciding quantity
(P_bump, pred_prog, K) is fitted from experience, (v) BFS runs only on edges physically flown. Residual audit risks (stated openly):
K=round(D) and BFS are hand-written algorithms (but wiring-free); tau_b/beta/lambda are scalar hyper-parameters; untried-first is
count-based novelty (allowed). If the auditor rejects BFS-over-experience the fallback is a learned value over graph features
(not this round).

## 4. Pseudocode
```
act(obs, info):
  for i in rows:
     if info.new_flight[i]:  G[i]=Graph(); p[i]=0; progsum[i]=0; plan[i]=[]
     elif info.new_attempt[i]: p[i]=0; progsum[i]=0; plan[i]=[]
  q = net(obs)   # batched: pb=sigmoid(bump_logit), pp=prog
  for i in rows (active):
     n = G[i].get_or_create(p[i], prog=progsum[i], pb=q.pb[i], pp=q.pp[i])   # cache at first visit
     if plan[i]: a = plan[i].pop(0)
     elif warmup or not D_valid: a = random untried(n)
     else:
        U = [a for a in untried(n) if n.pb[a] < tau_b]
        if U: a = argmax_{a in U} n.pp[a] - beta*n.pb[a]
        else:
           L = bfs(G[i], n); (m,a0) = argmax F(m,a); plan[i] = path_actions(n->m); a = plan[i].pop(0) if plan[i] else a0
  return a
observe(obs,a,r,nobs,info):
  replay.push(obs,a,nobs[154],r); update D sums; update c0,c1
  for i in rows: if bump: G[i].mark(n,a,BLOCKED); plan[i]=[]
                 else:  p[i]+=K[a]; G[i].mark(n,a,key=p[i]); progsum[i]+= r-c0
  every 16 batch-steps: update_net(); update_D()
```
Worker notes: handle padding rows (active_before False); handle batch change train 128 -> eval 256 (re-init per-row state, keep nets, D, replay);
use g only if obs[153]<1; vectorise net calls; plain dict graphs; replan only when needed.

## 5. Compute estimate
Net inference ~1-2 ms per batch step (~5 s train, ~10 s eval); updates ~15 s; graph Python ~15-30 us per row-step (~9 s train, up to ~30 s eval);
BFS ~1 ms per frontier selection (<=10% of steps, worst ~100 s); env ~35 s. Expected 3-6 min per seed, ~6 min per run with 3 procs. Under the 15 min cap.

## 6. EXPERIMENT PLAN (worker; 3 harness runs max; each `--procs 3 --threads 1`, val, seeds 0 1 2, 300k)
Smoke test first (not a counted run): `--budget 20000 --n_per_level 2 --seeds 0 --levels 1 2 10`.
Report for every run: overall and per-level Success@3, first-attempt success vs Success@3 (value of retries), collisions/flight, attempts/flight,
train/eval seconds, per-level mean +- sd over 3 seeds. Agent logs: step at which D became valid, K matrix, P_bump AUC on a held-out replay slice,
odometry mismatch rate (K[a] vs observed dg when valid; should be 0), mean graph size, fraction of steps travelling vs exploring.
Failure analysis at L10 for Run A: failed flights split into graph-exhausted / timeout while exploring / timeout while travelling.

### Run A (MAIN): EGF as above.
Refuted if overall Success@3 < 0.45 (less than ~2.3x PPO's 19.2%), or L10 < 0.30, or Success@3 minus first-attempt success < 5 points at L8-L10
(retries not useful), or collisions/flight > 6.6 (PPO). Success claim bar: overall >= 0.88 and L10 >= 0.65.

### Run B (Ablation A): graph reset at every new attempt (flag RESET_ON_ATTEMPT=1; all else identical). Tests cross-attempt memory.
Supported if Success@3(A) - Success@3(B) >= 8 points at L8-L10 and first-attempt success matches Run A within 2 points.
Refuted if the difference is < 3 points at L8-L10.

### Run C (Ablation B): frontier score without learned progress: F = -lambda*L(n) - beta*P_bump (nearest frontier); local choice = argmin P_bump among untried, random ties.
Supported if A - C >= 10 points overall (or clearly fewer steps/attempts); refuted if C >= A - 2 points at L10.

Rules for the worker: no tuning of lambda/tau_b/beta on val results (one pass). Bug fixes (crashes, key drift) and a re-run of A are allowed if disclosed.

## 7. Risks to watch
1. Dead-reckoning must be exact: log mismatch rate; any nonzero value after warm-up means K is wrong.
2. L10 attempt limit (~584 steps) may be too short for DFS-like exploration; the exploring-timeout fraction is the key diagnostic.
3. P_bump head should reach AUC > 0.9 by ~100k steps; report it.
4. Compass is saturated at the start of hard levels: harmless for the key, but the net sees only u there; note it in the analysis.

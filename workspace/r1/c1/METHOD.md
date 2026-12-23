# R1 / C1 METHOD: learned one-step reward + bump model, count-based episodic novelty ("LWM-DFS")

## 0. Thesis and the three design risks I corrected from the directive
Thesis: everything an RL critic would have to discover through long credit chains is replaced by (i) dense self-supervised
one-step predictors (what does action a do to me?), and (ii) an episodic memory of where I have already been in THIS
flight, shared across the 3 attempts. Action choice = argmax of a score built from learned predictors + memory. No value
function, no gamma, no policy gradient.

Risks found while reading harness/env.py (public harness code; I use only obs/reward/info at run time):
1. Compass is clipped: obs[153] = min(d/32,1). "unit vec x dist x 32" is wrong when d>=32, so the position key must NOT depend
   on it alone -> dead reckoning with a LEARNED per-action displacement table, re-anchored by the compass when unclipped.
2. A bounded novelty bonus beta/sqrt(1+N) can be out-weighed by a sustained progress gradient: the drone stays in a dead-end
   pocket because leaving costs -1 progress per step. Escape needs a penalty that GROWS without bound with revisits
   (as in LRTA*/visit-count DFS). Main run therefore uses -beta*log(1+N); the bounded form beta/sqrt(1+N) is a tuning toggle (sec 6).
   Both are count-based novelty, i.e. allowed, direction-free tables of experienced counts.
3. A bump into (cell, a) must be remembered even if the learned bump model is still unsure; otherwise the drone re-bumps the same
   leaf. This is episodic memory of experienced outcomes (allowed), kept as a count table, not an if-rule on observations.

## 1. Inputs / what is learned (all from own experience)
obs (155): depth d[0:150], compass unit u[150:153] (compass frame), dist c=obs[153], bump b=obs[154] (bump of the PREVIOUS command).
Body facts are NEVER given: action->motion, action->camera face, compass frame are absorbed by the learned tables/nets below.

Learned components (torch, tiny, CPU, trained on a shared replay buffer of (obs, a, reward, next_obs) tuples):
- M_bump: MLP 150 -> 128 -> 128 -> 6 (ReLU). Head a = logit P(bump | depth, a). BCE on the head of the taken action,
  label = next_obs[154]. Report AUC. Input depth only; the first layer learns which rays matter for which motor.
- M_prog: MLP 4 -> 32 -> 6, input [u, c]. Head a predicts (reward + 0.02) on NON-bump steps (the env progress term); MSE on the taken head.
  It learns "motor a changes goal distance by about -(Delta_a . u)". No depth input.
- Delta table D (6x3, compass-frame voxel displacement per motor): running mean of (offset_next - offset), offset = u*c*32,
  on non-bump steps where both c<0.9 (unclipped). Frame is a signed permutation (env.Wiring), so learned columns should be ~ +-e_i.
  The worker REPORTS D after training (diagnostic only; never fed back as a rule).
- Position estimate p (per row): p=0 at new_attempt/new_flight (start is identical every attempt); p <- p + (1-b_next)*D[a] each step;
  when both the stored start offset and the current offset are unclipped, overwrite p = off_start - off_now (exact re-anchor).
  Key = tuple(round(p)). Before D is learned keys are junk but harmless (counts reset per flight); first 3,000 steps are pure random.
- Counts (episodic memory; reset on new_flight, KEPT across new_attempt), dicts per row:
  N_cell[key] visits; N_sa[(key,a)] tries; B_sa[(key,a)] observed bumps.

## 2. Action scoring and selection
For each row and action a:
  p_b(a)  = sigmoid(M_bump(depth)[a]);  p_b'(a) = 1 if B_sa[(key,a)]>0 else p_b(a)       (episodic override)
  nxt(a)  = round(p + D[a]) if p_b'<0.5 else key (stays put)
  S(a) = (1-p_b') * prog_hat(a) - lam_c * p_b' - 0.02 - beta*log(1+N_cell[nxt(a)]) - beta2*log(1+N_sa[(key,a)])
lam_c = learned scalar = running mean of -(reward) on bump steps (about 1; not hand-set). beta2 = 0.3*beta. beta main default 1.0.
Selection: softmax(S/T); T anneals 1.0 -> 0.1 over the first 60k steps, then fixed 0.1 in train AND eval. No previous-action input.
Why this is a systematic DFS: take the best-progress action until it bumps (remembered) or the cell is revisited; visit penalties then shift the
argmax to unvisited neighbours, including "away from goal" ones and DOWN, exactly when everything toward the goal is exhausted. All direction
knowledge lives in learned weights/tables.

## 3. Update rule, continual learning, curriculum
- Replay: ring buffer of 200k transitions (depth float16), stored per transition (robust to batch change 128 -> 256).
  Every 8 batched env steps do 2 gradient steps of batch 2048 per net (Adam, lr 1e-3 bump, 3e-3 prog). Updates continue in eval
  (continual learning). D updated online every step (np.add.at running mean).
- Compute estimate: nets ~0.1 ms/forward for 256 rows; python dict ops dominate (~3-5k per step, ~1.5 ms). Train 300k/128 = 2.35k batched steps
  (~60-90 s); eval up to ~11k batched steps (~120-200 s). Per seed well under 15 min with 3 procs/1 thread. If bump AUC is low, raise to 4 updates.
- Curriculum (allowed mechanism): first 50k steps weights [1,1,1,1,.3,.3,.2,.2,.2,.2]; afterwards w_L = 0.3 + (1 - success_rate_L) for levels with >=8
  recent flights, else 1.0.

## 4. Hyper-parameters
beta 1.0 (tune {0.5,1,2}), beta2 0.3*beta, T 1.0->0.1 by 60k, warm-up 3k random steps, replay 200k, 2 updates / 8 steps, batch 2048,
lr 1e-3 / 3e-3, bump net 128x128, prog net 32, key=round(p), counts persist across attempts.

## 5. THE MAJOR RULE audit (keep this table in the code header)
- M_bump, M_prog, D: fitted by SGD / running means on own experience; which motor goes where lives only in weights.
- Position estimate/keys: lattice index from the LEARNED D; no known axes; "round" is a quantiser, not geometry from rays.
- Counts/B_sa: stored outcomes of own actions; only arithmetic is a direction-free visit penalty.
- Score S: sum of learned predictions and visit penalties. NO if-then rule on depth/compass, no BFS/A*, no obstacle maps from rays, no oracle, no secrets.
- Flag for the auditor: `p_b'=1 if B_sa>0` looks rule-like but is a read-out of the experienced outcome of that exact action in that cell (episodic memory).
  If objected, replace with a blend p_b' = (B + k*p_b)/(N_sa + k), k=1 (still direction-free). Ablation A keeps it, so novelty is separated cleanly.
- Not used: any known Delta, any "up/down/toward" coded as a direction. Goal-seeking enters ONLY via prog_hat(a), regressed from reward.
- Anticipated criticism: log-count penalty is a designed exploration bonus. Answer: count-based novelty is explicitly allowed.

## 6. EXPERIMENT PLAN (at most 3 harness runs; each: --seeds 0 1 2 --split val --budget 300000 --procs 3 --threads 1)
Debug/tuning (not counted as runs, disclosed verbatim): smoke tests with --budget <=60000 --seeds 0 --levels 3 6 9 --n_per_level 4, each < 3 min,
max 6 of them. The beta sweep {0.5,1,2} and log-vs-sqrt form are decided ONLY this way (pick best mean Success@3; record all numbers).
RUN 1 MAIN (lwm_dfs.py, chosen beta). Also log: bump AUC on held-out latest 5k transitions and prog R^2 at steps 10k,25k,50k,100k,200k,300k;
  D table; mean visited cells/flight; fraction of rows re-anchored; key-collision rate.
RUN 2 ABLATION A: identical code, beta=beta2=0 (greedy on learned reward; B_sa override kept). Measures memory's contribution at L8-L10.
RUN 3 ABLATION B: counts reset at each new_attempt (not only per flight). Tests the retry-memory claim.
Switches by env var / constructor flag. Report per run: overall + per-level Success@3, collisions/flight, attempts, first-attempt success, clean rate,
efficiency, seed spread, train/eval sec.
Early abort: if seed-0 bump AUC < 0.85 at 50k steps, record and stop (a finding by itself).

## 7. Refutation criteria (pre-stated)
REFUTED if any: MAIN overall Success@3 < 0.45; MAIN L8-L10 mean < 0.15; ablation A within 0.05 of MAIN on L8-L10 (memory adds nothing);
MAIN collisions/flight >= 6.6 (PPO). SUPPORTED if overall >= 0.70, L8-L10 >= 0.40 and A is >= 0.15 below MAIN at L8-L10. Pre-registered goal
remains 0.88 overall / 0.65 at L10; between is a partial result. Ablation B supports the retry-memory claim if it loses >= 0.05 overall vs MAIN or has
equal first-attempt success but lower Success@3.
Likely failure modes to diagnose and state, not hide: (a) open regions where visit penalty makes the drone orbit (visited cells/flight vs oracle length),
(b) descent dead ends deeper than the penalty can push out (try beta up in smoke tests only), (c) early bump-model false negatives -> collisions
(report collisions by training phase), (d) clipped-compass dead-reckoning drift (re-anchor fraction, key collisions).

## 8. Brief for the worker
Implement canopy/workspace/r1/c1/lwm_dfs.py with make_agent(obs_dim,n_actions,seed) exactly as above: batched torch nets, numpy scoring, python dicts
for counts per row; reset counts on new_flight, keep on new_attempt (ablation B resets); per-row state re-initialised when batch size changes (128->256) but
nets/replay/D persist. Rows with active_before=False are padding: skip them in replay and counts. Treat flight_done/attempt_failed rows as terminal
(next_obs belongs to a new flight: do not use it for D or p). Never read cache*/canopy_secret, never use another split, never edit harness. Smoke tests first, then Runs 1-3,
then write RESULTS.md with all tables, D table, learning-speed curves and a rule-compliance paragraph.

### Pseudocode
```
act(obs, info):
  reset rows with new_flight (counts, p=0, off_start) / new_attempt (p=0, off_start)
  if steps < 3000: return random actions
  pb = sigmoid(M_bump(depth)); pb2 = where(B_sa[key,a]>0, 1, pb)
  prog = M_prog([u,c]); nxt = round(p + D[a]) where pb2<0.5 else key
  S = (1-pb2)*prog - lam_c*pb2 - 0.02 - beta*log1p(N_cell[nxt]) - beta2*log1p(N_sa[key,a])
  a = sample softmax(S/T); N_sa[key,a]++ ; return a
observe(obs,a,r,nobs,info):
  store transitions; if not terminal: update D, lam_c, p (+= (1-bump)*D[a]; re-anchor), N_cell[new key]++, B_sa if bump
  every 8 steps: 2 Adam steps on M_bump (BCE) and M_prog (MSE on non-bump)
```

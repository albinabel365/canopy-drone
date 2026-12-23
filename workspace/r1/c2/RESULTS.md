# r1/c2 RESULTS (val, dev wirings 0,1,2, 300k steps, 3 seeds)
Files: agent.py (MAIN; variants via agent_A.py / agent_B.py wrappers), main.json/ablA.json/ablB.json (+ .log), diag_<variant>_s<seed>.json.
Runs: 1 tiny smoke (seed 0, 30k, n_per_level 2, levels 1-3, plus a 20k-class check: declared, no claims), MAIN, A, B (A and B ran concurrently). No crashes/reruns.

## MAIN: Success@3 per level (pooled over 3 seeds)
L1 1.000, L2 1.000, L3 1.000, L4 0.975, L5 0.950, L6 0.898, L7 0.479, L8 0.087, L9 0.002, L10 0.000. **Overall 0.639**.
Per seed overall: 0.637 / 0.637 / 0.643 (tight). Collisions/flight 11.90 (PPO 6.6), attempts 1.81, first-attempt success per level: 0.998 0.996 0.973 0.902 0.860 0.744 0.271 0.037 0 0 (mean 0.578). Clean-flight rate ~0 beyond L3.
Collisions by level: 1.6 2.9 4.2 7.3 11.2 16.4 21.8 19.4 16.3 17.8. Pooled L8-L10 = 0.030.
Train sec 431/470/428, eval sec 270/268/264 (about 12 min per run total). Replay grad steps ~5.8-6.2k per seed.
Snapshot: step 10,112 on all 3 seeds (criteria met, not the 40k cap): Brier skill 0.59-0.62 at snapshot (0.68-0.77 final), attention cosine 0.99, Delta residual 1e-6 (Delta_a are exact unit vectors), cos(Delta_a, Delta_opp)=-1.0, opp is an involution on every seed (seed 0,1: [3,4,5,0,1,2]; seed 2: [5,2,1,4,3,0], so wiring differs). Top attention face per action differs by seed/action (not consistent across actions, e.g. seed0 [3,4,3,2,4,5]); NOT verified against ground truth wiring (not allowed to read it). Odometry revisit rate (fraction of moves landing in already-visited key) 0.57-0.61.
Learning curve (train success per 25k bin, seed 0): .54 .35 .47 .71 .81 .59 .54 .68 .71 .54 .57 (curriculum shifts mix toward hard levels, so not monotone).

## Ablations (Success@3)
| run | overall (seeds) | L6-L10 | L8-10 | collisions | train/eval s |
|---|---|---|---|---|---|
| MAIN | 0.639 (.637 .637 .643) | 0.293 | 0.030 | 11.90 | 443/267 |
| A unshared heads, raw obs, index-aligned memory | **0.694** (.676 .693 .713) | 0.393 | 0.095 | 4.80 | 217/131 |
| B no memory, beta=0 (F=31) | 0.179 (.131 .188 .217) | 0.000 | 0.000 | 5.95 | 433/292 |
A per level: 1.0 .99 1.0 1.0 .98 .97 .71 .27 .02 0. B per level: .75 .55 .32 .14 .02 0 0 0 0 0.

## Pre-declared criteria, evaluated literally
- MAIN supported (overall>=0.45 AND L8-10>=0.15 AND collisions<6.6): overall 0.639 OK; L8-10 0.030 FAIL; collisions 11.9 FAIL -> NOT supported.
- MAIN refuted if overall<0.25 (no) OR L8-10<0.05 (**YES, 0.030**) OR cap hit on >=2 seeds (no) -> **refuted by the L8-10 clause** (although overall is 3.3x PPO).
- Sharing: MAIN - A = -0.055 overall (<+0.05) and MAIN beats A on 0 of 3 seeds -> **sharing hypothesis refuted** (unshared A is better, with fewer collisions and half the compute).
- Memory: MAIN - B on L6-L10 = 0.293 - 0.000 = +0.293 >= +0.05 -> **memory hypothesis supported (strongly)**. Caveat: B is also below PPO (0.179 vs 0.192) even at L1-L3 (0.75/0.55/0.32 vs PPO 42/42/38 at L1-3 it is better at L1-2, worse at L3), so without memory the shared 31-dim Q is weak; no extra diagnosis done.
- Level-10 Success@3 is 0.000 for all three runs (stop bar L10>=0.65, overall>=0.88 not met by far).

## Deviations from METHOD.md (all declared)
1. Train grad steps per batched step: 2 instead of 4 (METHOD sec.7 fallback; smoke projected >13 min with 4 at ~57 ms/step). Applied to MAIN, A, B equally. Eval: 1 per 4 as specified.
2. F for B is 31 (41 minus memory 4, state memory 2, attempt 4), METHOD said 29; arithmetic inconsistency in METHOD, I dropped exactly the listed blocks.
3. Held-out set for Brier skill = newest min(5000, max(200, 10% of stage-1 buffer)) samples; trained on older ones. Stage-1 L1 coefficient applied as 1e-4 * sum|w|.
4. Attention built from the z^8 weights w2 only (as written); epsilon after snapshot decays linearly from 1.0 at snapshot step to 0.1 at 100k.
5. Variant A input = raw obs + attempt one-hot + t/600 + log1p N_f(next_a), N_att(next_a), bumped(key,a) per action index (18, plus I also included N_att... exactly: lnf, lna, lbm) + 2 state-memory = 179 dims; its Q has 6 outputs.
6. Learning only starts after the snapshot (10k); pre-snapshot policy is uniform random, transitions before it are not stored in replay.
7. Smoke runs: 2 (first 30k-step smoke on levels 1-3; the early command-length failure was not a run).
## Compliance flags
No hand mapping from obs to actions; no ray/face/action index interpreted by hand (face indices only logged for diagnostics, after learning). Fixed priors to declare: z^8 basis, kappa {20,6,2}, opp(a)=argmin cos(Delta) (assumes motors come in opposite pairs; held in 3/3 seeds), rounding of odometry to integer keys, novelty bonus 0.05, curriculum gate rule. Did not read caches/secret, did not edit harness/, split val only, budget 300k.
## Raw observations
- Self-supervised body learning is fast and clean: wiring decoded (exact Delta, opp pairing) within ~10k steps.
- Memory is what carries performance (B collapses) but the shared action-centric features did not help over raw-obs unshared heads; MAIN's collisions are high (11.9), rising with level while A's are 4.8: the shared features may be giving over-confident "go" values near walls (bump features alone not sufficient) - hypothesis only.
- Both MAIN and A stall at L8+ (dead-end rooms, descent requirement); L10 never solved.

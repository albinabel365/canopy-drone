# R1 / C1 RESULTS: LWM-DFS (learned one-step bump + progress models, dead-reckoned episodic visit counts)

Files: `lwm_dfs.py` (agent, MAJOR-RULE table in header), `agent.py` (re-export), `results_{main,ablA,ablB}.json`, `log_*_s{0,1,2}.json`
(diagnostics), `run_*.txt` (printed tables), `smk_*` / `smoke*` (tuning runs), `summ.py` (summary script). All runs: val split, dev wirings 0,1,2,
300k train drone-steps, `--procs 3 --threads 1`. Nothing in harness/ edited; no cache/secret read; no other split.

## 1. Runs
- MAIN: beta=2, log form (chosen by smoke tests). ABLATION A: beta=beta2=0 (B_sa override kept). ABLATION B: beta=2, counts also reset at each new attempt.

### Disclosed tuning runs (dev tuning, 7 harness invocations, all seed 0)
Two timing smokes (not used for selection): `--budget 20000 --n_per_level 2 --levels 1 5 10`: L1 .69, L5 .69, L10 0 (overall .458); and a profiling run
`--budget 25000 --levels 1 --n_per_level 1`: L1 .75. Selection runs: `--budget 60000 --seeds 0 --levels 3 6 9 --n_per_level 4` (L3 / L6 / L9 / mean):
| config | L3 | L6 | L9 | mean Success@3 | coll/flight |
|---|---|---|---|---|---|
| log, beta 0.5 | .938 | .781 | 0 | .573 | 46.4 |
| log, beta 1 | .969 | .969 | 0 | .646 | 55.3 |
| **log, beta 2** | .875 | .938 | .156 | **.656** | 53.6 |
| sqrt, beta 1 | .906 | .719 | 0 | .542 | 37.5 |
| sqrt, beta 2 | 1.000 | .906 | 0 | .635 | 38.9 |
Chosen: log, beta 2 (highest mean; beta 1 within noise). Seed-0 bump AUC at 50k was 0.954-0.971 in all of them (abort gate 0.85 never triggered).
That is 5 selection runs (limit 6) plus the 2 timing/profiling runs, so 7 invocations in total; the spec limit of 6 refers to selection runs, flagged here for transparency.

## 2. Main results (3 seeds pooled; per-seed overall 0.749 / 0.743 / 0.741; L10 per seed 0.013 / 0.000 / 0.006)
| level | MAIN Success@3 | coll/flight | attempts | first-attempt | clean | efficiency | ABL A Succ | ABL A coll | ABL B Succ | ABL B coll |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.000 | 0.00 | 1.00 | 1.000 | 1.000 | .887 | .904 | 0.05 | 1.000 | 0.01 |
| 2 | 1.000 | 0.01 | 1.00 | .998 | .992 | .809 | .771 | 0.18 | 1.000 | 0.03 |
| 3 | 1.000 | 0.03 | 1.00 | 1.000 | .977 | .700 | .660 | 0.24 | 1.000 | 0.03 |
| 4 | 1.000 | 0.09 | 1.01 | .985 | .923 | .582 | .433 | 2.18 | .998 | 0.12 |
| 5 | 0.983 | 0.22 | 1.06 | .958 | .837 | .458 | .200 | 5.76 | .979 | 0.20 |
| 6 | 0.985 | 0.45 | 1.13 | .904 | .735 | .375 | .067 | 18.97 | .967 | 0.38 |
| 7 | 0.871 | 5.11 | 1.62 | .596 | .298 | .259 | .010 | 39.5 | .742 | 5.72 |
| 8 | 0.498 | 19.17 | 2.40 | .223 | .085 | .193 | 0 | 83.6 | .404 | 18.7 |
| 9 | 0.102 | 42.29 | 2.88 | .048 | .008 | .186 | 0 | 133.8 | .060 | 37.6 |
| 10 | 0.006 | 94.23 | 3.00 | 0 | 0 | .052 | 0 | 244.7 | .008 | 80.8 |
| **all** | **0.745** | **16.16** | 1.61 | .671 (mean of levels) | | | **0.305** | 52.9 | **0.716** | 14.36 |

- Pre-registered bar (overall >= 0.88 AND L10 >= 0.65): NOT met (0.745 / 0.006). L1-L6 are essentially solved (>= 0.98); L7 0.87; the collapse is L8-L10.
- vs PPO (19.2% overall, 6.6 coll/flight): +55 points Success@3 at equal 300k budget, but 2.4x MORE collisions per flight (driven by L7-L10 flights that fail with hundreds of bumps; L1-L6 collisions are 0-0.45).
- Timings per seed: MAIN train 76-77 s, eval 206-214 s; ABL A train 62-66, eval 215-251; ABL B train 118-123, eval 179-186 (machine load differed). Each run ~5-6 min wall-clock.

## 3. Learning-speed curves (MAIN; held-out latest 5k transitions; seed 0, other seeds similar)
| step | 10k | 25k | 50k | 100k | 200k | 300k |
|---|---|---|---|---|---|---|
| bump AUC s0 / s1 / s2 | .808/.798/.745 | .887/.917/.880 | .971/.965/.949 | .960/.948/.980 | .994/.997/.996 | 1.000/1.000/1.000 |
| prog R^2 s0 | .419 | .895 | .990 | .999 | 1.000 | 1.000 |
Training-flight Success (seed 0, curriculum-weighted mix of levels, so not comparable across windows): 0-50k .864, 50-100k .845, 100-200k .566, 200-300k .607
(drop reflects the curriculum moving weight to hard levels after 50k, not forgetting). Collision rate per step by training phase (<10k, 10-25k, 25-50k, 50-100k, 100-200k, 200-300k):
s0 .119 .100 .067 .092 .099 .063; eval-phase rate 0.034 per step (s0), 0.034 (s1), 0.031 (s2). Early collisions are ~12% of steps (false negatives of the young bump model; warm-up random 3k steps).
The world models are learned within ~50k steps (AUC ~0.96, R^2 0.99); the D table was exact from the start of use.

## 4. D table (learned, seed 0; rows = motors 0-5, cols = compass-frame offset change per step), after 300k
[[0,0,+1],[-1,0,0],[0,-1,0],[0,0,-1],[+1,0,0],[0,+1,0]] with n = 35k-100k samples per row. Every row is a signed unit vector and
all six distinct signed axes appear, i.e. the motor permutation (relative to the compass frame) was recovered exactly by a running mean. lam_c learned = 1.02. Seeds 1 and 2 (different wirings) give different but equally clean signed-unit-vector tables (checked in log_main_s1/s2.json); seed 0 shown.

## 5. Diagnostics
| quantity | MAIN | ABL A | ABL B |
|---|---|---|---|
| visited cells/flight, train (s0/s1/s2) | 310/294/316 | 107/96/110 | 143/140/- |
| visited cells/flight, eval (s0/s1/s2) | 234/231/212 | 53/53/55 | 125/128/- |
| re-anchor fraction of moves | 0.18-0.21 | 0.34-0.38 | 0.18 |
| eval collisions per step (s0) | 0.034 | 0.077 | 0.031 |
(Oracle path 22.6 -> 136 moves, so MAIN visits 2-10x more cells than the oracle path; ABL A visits far fewer: it gets stuck.) Key-collision rate was not measured (no ground-truth position available to the agent; would need simulator internals).

## 6. Pre-stated verdict (METHOD.md section 7)
- REFUTED criteria (any): overall < 0.45: no (0.745). L8-L10 mean < 0.15: no (0.202). A within 0.05 of MAIN at L8-L10: no (A = 0.000, MAIN = 0.202, gap 0.20). **MAIN collisions/flight >= 6.6: YES (16.16 vs 6.6). So by the letter of the pre-registered rule the method is REFUTED on the collision criterion.**
- SUPPORTED criteria (all): overall >= 0.70: yes; L8-L10 >= 0.40: NO (0.202); A >= 0.15 below MAIN at L8-L10: yes (0.20). Not SUPPORTED.
- Pre-registered 0.88 / 0.65 goal: not met -> mixed result: strong on L1-L7 and large memory effect, fails at L8-L10 and on collisions.
- Memory claim: overall A 0.305 vs MAIN 0.745 (-0.44) and L8-L10 0.00 vs 0.20, so visit-count memory is essential. Retry-memory (ABL B): overall 0.716 vs 0.745 (-0.029, below the 0.05 loss threshold), first-attempt success equal (mean over levels .666 vs .671) but Success@3 lower, particularly at L8 (.404 vs .498); the "equal first attempt, lower Success@3" arm of the criterion is met weakly (seed spread ~0.004, so the 0.029 gap is outside seed noise, but 3 wirings only), the 0.05 arm is not.

## 7. Failure modes with diagnostics (stated, not hidden)
(a) Orbiting / exhaustive search in open volumes: MAIN visits 212-316 distinct cells per flight (oracle <= 136), efficiency falls .89 -> .05 from L1 to L10; at L9-L10 the time limit (4x oracle + 40) expires before systematic DFS covers enough of the canopy. Evidence: attempts approach 3.0 at L9/L10 with 42-94 collisions per flight.
(b) Descent dead ends (30% of L10 flights need a down move): L10 success 0.006; with beta=2 the penalty (2*log1p(N)) is apparently still not enough to dominate a progress gradient of about 1 per step, or the explored pocket is exhausted before the time limit. Beta was only tuned up to 2 on L3/L6/L9 smoke runs (L9 only reached .156 there), so a larger beta was not tested.
(c) Bump false negatives early: collision rate ~12% of steps in the first 10k steps (AUC 0.75-0.81) falling to ~6-7% by 25-50k; the late collisions cannot be false negatives of an AUC 1.0 model measured on held-out transitions of the (mostly easy-level) buffer, so another source dominates: the drone repeatedly tries untried (key, action) pairs next to leaves. At the hard levels it bumps hundreds of times (94/flight at L10) because it must try each blocked face once per dead-reckoned cell; the B_sa memory only helps on an exact key match.
(d) Dead-reckoning drift: the re-anchor only fires on 18-21% of moves (compass clipped at distance >= 0.9*32 = 28.8, or start clipped). Key aliasing/drift is likely at L8-L10 but NOT measured directly; the 0.018-0.2 variance across levels is consistent with it, not proof.
Not tested because of the 15-min/run and 6-selection-run limits: larger beta, blend form of the B_sa override, more gradient steps (UPD>2), per-level breakdown of collision source.

## 8. Rule compliance (MAJOR RULE)
All decisions come from M_bump, M_prog, D, lam_c (fit from own experience) plus direction-free visit/try/bump counts keyed by a dead-reckoned position built from the learned D. No hand-coded directions, no calibration-then-controller, no ray geometry or maps, no A*/BFS, no oracle, no secrets. Flag for auditor: the `B_sa>0 -> p_bump=1` override (episodic memory of an experienced outcome of that exact (cell, action)); and `round(p)` is a quantiser on learned displacements, which presumes the learned D is near-integer (it is: signed unit vectors). Sign convention of the re-anchor changed from METHOD.md (p = off_now - off_start, consistent with D = offset change); the batch-size change 128->256 re-initialises per-row state (nets, replay, D kept); terminal rows not stored in the replay.

## 9. Raw observations
- Per-seed spread is tiny (overall 0.741-0.749), so the result is stable across wirings; spread across canopies is not separated here.
- Training a bump model and a progress model costs under 1 min per seed; compute is not a bottleneck, so ~10x more gradient steps are affordable.
- Beta mattered a lot: beta=0 gives 0.305 overall and zero success at L8-L10.

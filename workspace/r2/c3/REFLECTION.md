# R2 / C3 REFLECTION: retry resumption by loop-erased replay (B0 + collision-pricing fix)

## Verdict
MAIN val Success@3 0.785 overall (seeds .790/.783/.783), L10 0.046, 2.32 collisions/flight. Best compliant agent so far (PPO 0.192; r1/c1 B0 0.745; r2/c2 0.710). Stop bar (0.88 / 0.65) NOT met. Per level: 1 1 1 .996 .979 .981 .900 .662 .287 .046.
Pre-registered tests: H_resume SUPPORTED (L8-10 pooled MAIN .332 vs off .203, +.129, same sign on 3/3 seeds). H_target SUPPORTED (MAIN vs random target +.085). Point predictions: L8 .662 (<.70), L9 .287 (<.30), L10 .046 (<.15) all missed, narrowly at L8/L9; only the "conditional attempts 2-3 >= .25" prediction was met (.265 vs .124 off).

## Code audit
- agent.py (398 lines) implements METHOD: cell records (best loop-erased length, attempt/index into own action list, G, stored depth), target score U = z(G) + w_n*min(n_open/3,1) - w_l*len/L_prev, loop-erased replay of the drone's own action indices, abort on bump or key mismatch, then the B0 scorer. Modes main/randtarget/off differ only in `_select` (off skips it; randtarget picks a random candidate). Replay is disabled for the first 3000 random steps. I found no bug.
- Replay detail checked: loop erasure by key equality uses a stack plus dict; when a shorter loop-erased path to a cell is found, ce[0..2] are updated together, so the stored (attempt, prefix) pair stays consistent. During replay Nsa/Ncell are not incremented, so replay does not inflate visit penalties (intended).
- THE MAJOR RULE: no ray/face/action-index interpretation, no if-then on depth or compass, no map/BFS/A*. Replay plays back action indices the drone itself executed; nothing is named up/left. Compliant in letter. Flags for the auditor, highest risk first: (1) loop erasure and the rint(p) lattice quantiser presume D near-integer (true here, wiring-free); (2) the B_sa -> pb'=1 override (episodic memory); (3) hand constants (w_n, w_l, 0.5 threshold, beta, 3000 warm-up, 0.9 re-anchor). The replay is the same operation as replaying a stored trajectory.
- Selection hygiene: 2 of 4 smokes, seed 0, levels 3/6/9, never L10; w_n and w_l untuned; decision rules applied mechanically; val used for reporting only.

## Mechanism
1. Body learning is not the bottleneck (all tracks agree). D is an exact signed permutation in all 9 runs, bump AUC .997+ at 300k. L1-L6 are .98-1.00 on unseen canopies against PPO .14-.42. Generalisation across random wirings and canopies at low difficulty is solved by learning the body quickly and keeping the policy wiring-free.
2. Memory converts partial observability (exit hidden behind a third leaf) into a quasi-Markov problem: dead-reckoned position plus per-flight counts. That is B0's contribution (beta 0 gave ~0.3 overall in r1/c1).
3. New here: retries become continuations. Without resumption a failed attempt restarts at the start and spends its budget re-walking the solved prefix under Gumbel noise. Replay to a high-value frontier cell lifts the conditional success of attempts 2-3 at L8-10 from .124 to .265 (L9 .06 -> .26). Random-target resumption already gives +.044 over off (about a third of the +.129), and informed target choice (G plus open-neighbour count) adds +.085 (about two thirds), so the target signal is real.
4. Replay is safe: 0 aborts in 3036 replays, no collision increase, because the route succeeded before and D is exact.
5. Why L8-L10 still fail: first-attempt success is flat at ~.09 for all three arms at L8-10 (L9 .033, L10 .004). Resumption only helps after a failure, and at L10 the conditional rate is .042 with ~3 attempts and 11 collisions/flight. Replay length is ~0.17 of the longest observed attempt, so return cost is not the limit. The wall is exploration efficiency inside one attempt (136-move detours, 30% descent-required dead-end rooms): resumption happens only at attempt boundaries, so an attempt that enters a dead-end room spends the rest of its budget there.
6. 98% of attempt-1 collisions are type (c): the bump model said free and was wrong in novel cells. Whether this costs success is unproven: r2/c2 cut collisions 16 -> 2.8 with the pricing fix without raising success.
7. Descent: M_prog learns progress as closing the compass offset, which is negative-then-positive in rooms that require going down; the count term (beta 2) pushes against it. Which bias loses at L10 is NOT measured (info has no level or needs_descent field). This is a hypothesis.

## Caveats
- Per-level replay stats and the L10 descent split are not derivable; conditional values are derived from rounded pooled numbers.
- CPU shared, timings noisy.
- Seeds vary by <.02 overall; effects of +.129 and +.085 are many times that, so the sign and rough size are trusted. Flights are clustered by canopy and CIs are by seed only, so they are optimistic.
- R3 (off) is B0 + pricing fix run fresh: the correct control (r1/c1 B0 differs).

## Comparison with other tracks
r1/c1 (B0, .745, 16 coll/flight): same engine without the pricing fix or resumption. r1/c2 (DQN + odometry, .64-.69) and r1/c3 (graph + BFS frontier, .468): all share fast body learning and a memory active ingredient, none solves L8+. r2/c2 (multi-scale counts + learned escape value, .710): the pricing fix explained its collision drop; the added components did not help. Only resumption raised L8-L9 materially (+.15 / +.19 over off).

## Proposal for the principal researcher (round 3)
Diagnosis: single-attempt search efficiency at L8-L10 is the wall; resumption helps only at attempt boundaries and three attempts are not enough at L10.
1. Within-attempt Go-Explore (priority): trigger replay when no new cell has been visited for K steps (K derived from the attempt's own cell-discovery rate, not hand-tuned) and jump along the loop-erased route to the best-U frontier. Prediction: first-attempt L8 .24 -> .40, L9 .03 -> .15. Falsifier: L8-10 first-attempt < .12.
2. Dead-room closure: when every cell visited since the last frontier has n_open = 0, mark them saturated (persistent count penalty across attempts). Learned from own visit records; no map.
3. Calibrated bump model for novel cells (3-head ensemble, disagreement as risk uplift and n_open uncertainty). Low prior, test only after 1.
4. Descent diagnostic (agent-side, no harness edit): proxy-split L10 flights by whether the first-attempt best compass progress went negative, to test progress-bias vs count-bias before spending a round on it.
5. Combine 1+2 only if 1 is positive alone; keep randtarget and off as controls. Realistic expectation 0.83-0.86 overall, L10 ~.2. If L10 stays below .4, the honest paper framing is "about 4x PPO, bar not met".

best_agent_path = c:/Work/claude_code/medium_articles/canopy/workspace/r2/c3/agent.py (C3_MODE=main): val overall 0.785, L10 0.046, 2.32 collisions/flight.

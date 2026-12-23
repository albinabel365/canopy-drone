# COMPLIANCE (R3/C1, agent.py)

## New in R3/C1 (METHOD section 5)
| component | what it is | learned from own experience? | hand-coded direction / geometry? |
|---|---|---|---|
| O (150-128-128-96) | P(line of k motor-steps along motor a is free) from depth | yes: masked BCE on hindsight labels from own visits and bumps | no: which rays inform which motor/offset is learned; ray directions never used; motors are indices, never "up/left" |
| labels | visited set, bump set (episodic memory), keys | yes: outcomes of own moves; keys from learned D | no ray-to-map conversion; no A*/BFS |
| offsets k*D[a] | multiples of the LEARNED displacement table, rint quantiser | D learned (exact signed units recovered); quantiser disclosed (inherited) | no axes or 6-direction structure assumed |
| SEEN set | cells on O's predicted-free prefix | derived from learned O + learned D | Rule 3: not depth-rays-to-3D-map from known ray directions; it records learned predictions at lattice offsets and is read only through a count penalty (planning over a learned model is on the allowed list) |
| action bonus V(a) | expected count of unvisited, unseen predicted-free cells along motor a | learned O + experienced sets | no if-then on observations; a weighted term in the score |
| U extra term | same count at a candidate cell from its stored depth | same | no |
| gate (AUC, valve) | measured quality of O on held-out flights | yes: from own data | thresholds 0.85/0.80/0.15 are hand constants (disclosed); they gate use, never choose a direction |
| fallback R2 | no SEEN table, no marking | - | removes the only "memory of predictions" structure for the auditor |
| inherited from B1 | B_sa override, rint key, loop-erased replay | as in r2/c3 COMPLIANCE.md | disclosed there |

Hand constants disclosed: K=8, tau 0.8, w_seen 0.5, beta_v 1.0, w_u 1.0, gate values, emission caps, held-out 1/10.

Implementation note (disclosed): marks written at a cell's first visit are applied AFTER that call's scoring, so a cell's own freshly predicted lines are not counted as SEEN when scoring its own actions (see RESULTS Deviations). Shadow marks are always computed for logging; they affect decisions only when the gate is open (and valve ok, MARK=1).
Logging-only: fid, fsteps, d0, flight tuples. No new information beyond obs/reward/info is read.

## B1 (r2/c3) table, inherited unchanged

Table from lwm_dfs.py (unchanged components):
| component | what it is | learned from own experience? | hand-coded direction / geometry? |
|---|---|---|---|
| M_bump (150-128-128-6) | P(bump given depth, action), BCE on taken head | yes, SGD on replay | no |
| M_prog (4-32-6) | E[reward+0.02 given compass, action] on non-bump steps | yes | no |
| D (6x3) | running mean of compass-offset change per action | yes, running mean | no (signed-permutation structure not assumed) |
| lam_c | running mean of -reward on bump steps | yes | no |
| p, key=round(p) | dead reckoning with learned D, compass re-anchor | learned D only; round = quantiser | no axes known; no ray geometry |
| N_cell, N_sa, B_sa | counts of own visits/tries/bumps | yes | no |
| score S, Gumbel softmax | learned predictions plus direction-free penalties; collision price lam*pb*(1+beta*log1p(Nmax)) | - | no if-then on depth/compass; no map/A*/BFS |
| curriculum | level weights from own recent success | - | no |

New in C3:
| component | what it is | learned? | hand-coded direction / geometry? |
|---|---|---|---|
| Cell records | per cell: best loop-erased length, attempt/index into own action list, G (sum of reward+0.02 on non-bump steps), depth at first visit | own transitions | no |
| target score U | z(G) + 1.0*min(n_open/3,1) - 1.0*best_len/L_prev; n_open from M_bump on stored depth, N_sa, B_sa, N_cell | learned bump model + experienced counts + reward-derived G | no; w_n, w_l, the 0.5 threshold and z-scoring are hand-set and untuned |
| replay | plays back the loop-erased list of the drone's own successful action indices; aborts on bump or key mismatch; then B0 scorer | recorded own path | no action interpreted; no BFS/A*/planner |

FLAGS FOR AUDITOR: B_sa override (inherited); loop erasure by key equality (a stack and a dict, not a graph search); key quantiser (inherited). Logging-only variable d0 (start goal distance) is recorded but never used for decisions.

## Section 2.5 (why allowed)
Rule 3 forbids hand-written geometry and planning: depth-to-map conversion from known ray directions, or A*/BFS/potential fields over maps. Loop-erased replay is neither. It holds no geometry and searches no graph: it plays back a list of action indices the drone itself executed and that succeeded, after deleting the sub-sequence between two visits of the same dead-reckoned key (the drone's own record says that sub-sequence ended where it began). It is the same operation as replaying a stored trajectory from episodic memory. No action index is interpreted (nothing is called up/left), nothing is inferred about unvisited space, and no hand rule maps an observation to an action (Rule 1): the replay is a read-out of a recorded list by position. Rule 2: D is the learned running mean and no calibration hands control to a hand controller. Rules 4, 5: only obs/reward/info; no demonstrations (the recorded path is the agent's own).
Hand-written parts, disclosed: loop erasure by key equality, the key=round(p) quantiser (inherited from B0), constants w_n, w_l, 0.5 threshold, z-scoring, and the B_sa override (inherited).

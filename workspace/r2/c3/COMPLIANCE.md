# COMPLIANCE (R2/C3, agent.py)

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

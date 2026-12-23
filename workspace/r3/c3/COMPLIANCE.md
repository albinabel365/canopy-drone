# COMPLIANCE.md: MAJOR-RULE table for B1 (r3/c3 agent.py), for the independent auditor
Flags added this round only remove parts (ABL_*), restrict the training curriculum (CURR_MAXLEVEL), perturb sensor inputs in eval (EVAL_DEPTH_NOISE) or log (JSONL). None adds a decision rule.
Defaults are verified identical to r2/c3 (smoke i; R0 reproduces 0.785).

| component | what it does | learned from own experience? | hand-coded direction/geometry? | auditor flag |
|---|---|---|---|---|
| M_bump MLP | P(bump) per motor from raw 150 depth values | yes (BCE on own bumps) | no; no ray direction used, net finds which rays matter per motor | none |
| M_prog MLP | progress per motor from compass | yes (MSE on own reward) | no | none |
| D odometry | running mean of own compass-offset change per motor | yes | no; signed-permutation structure not assumed (it emerges: exact permutation in all 3 seeds) | none |
| rint lattice key | rounds dead-reckoned position to a cell id | uses learned D; quantiser | implicit unit-voxel step size; no axes known | FLAG: hand-set discretisation, a memory index not a controller |
| B_sa override | pb=1 where this (cell, motor) bumped before | read-out of experienced outcome | no | FLAG: episodic memory, not an observation rule; not ablated |
| visit counts | count-based novelty in S | yes | no | none (allowed: count-based novelty); ablated by R1 |
| loop-erased replay | replays own recorded action indices to a visited cell | yes (own action list, loop erasure by key equality) | no map, BFS/A*, or action meaning | FLAG: scripted retry; argue read-out of episodic memory |
| target score U | z(G) + open actions - best_len/L_prev | G = experienced reward sum | w_n = w_l = 1 hand-set | FLAG: hand-set constants |
| hand-set constants | beta=2, beta2=0.6, T 1.0->0.1 over 60k, curriculum weights, 3k random steps, lr, batch, replay cap, thresholds 0.5/0.9 | no | not directions | FLAG list; tuned on val L1-9 in earlier rounds (none on L10); not tuned this round |
| probes (this round) | noise perturbs depth inputs only (separate RNG seed+777, eval only); ablation flags only remove parts; JSONL logging reads internal agent state (n_open_final, disc_last100), never feeds back into actions, uses no RNG | - | none added | none |
| level information | the agent never sees the level; the JSONL has no level field; level enters only through the post-hoc join in analysis.py | - | - | none |

Statement: no component reads ray-index geometry, uses a face/action name, or maps observation -> action by hand rule; the observation -> action map is Gumbel-argmax over S built from learned heads and the agent's own counts. harness/ untouched; no canopy_secret or cache read; val split only.

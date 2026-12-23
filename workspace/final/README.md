# Final evaluation package

Candidate: workspace/r3/c1/agent.py (R3/C1 occupancy-model agent). No local modules are imported (only numpy, torch, scipy), so no import fixes were needed.

| file | what it is |
|---|---|
| agent.py | Final candidate: byte-identical agent code, plus a 5-line header pinning OCC_ON=1 OCC_MARK=0 OCC_BONUS=1 OCC_SHUF=0 C3_MODE=main (no shell env needed) |
| ablation_no_occupancy_bonus.py | OCC_ON=0: learned occupancy model O and its action/target bonus off; reproduces B1 |
| ablation_shuffled_depth_vision_control.py | OCC_SHUF=1: O is fed another drone's depth at inference; tests whether the bonus gain is a vision effect |
| ablation_no_retry_resumption.py | C3_MODE=off: loop-erased replay to the best frontier across attempts off |
| smoke_<name>.json | 20k-budget smoke outputs (levels 1,5; 1 flight/level/seed 0), val split only; wiring check, not results |

Ablation files are thin wrappers: they set the env switches, strip the pinning header from agent.py, and exec the remaining identical source, so the only difference from the final agent is the single switch named in each header.

Smoke (all ran to completion; tiny n, not evidence): overall Success rate 0.44 (final), 0.44 (no_occ), 0.44 (shuf), 0.38 (no_retry); collisions differ between variants, confirming the switches take effect.

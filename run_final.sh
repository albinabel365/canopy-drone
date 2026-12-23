#!/bin/bash
# Single pre-registered final evaluation. 5 fresh wirings (100-104) per method.
export CANOPY_FINAL=1
F=workspace/final
mkdir -p results/final
run() { python final_eval.py "$1" "$2" "$3" >> results/final/log_$1.txt 2>&1; }
date > results/final/started.txt
run candidate $F/agent.py 300000 & run ppo3m baselines/ppo_agent.py 3000000 & wait
run ppo300k baselines/ppo_agent.py 300000 & run ablation_no_occupancy_bonus $F/ablation_no_occupancy_bonus.py 300000 & wait
run ablation_shuffled_depth $F/ablation_shuffled_depth_vision_control.py 300000 & run ablation_no_retry_resumption $F/ablation_no_retry_resumption.py 300000 & wait
run random baselines/random_agent.py 0 & run oracle oracle 0 & wait
date > results/final/finished.txt

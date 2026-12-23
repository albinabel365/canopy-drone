#!/bin/bash
cd c:/Work/claude_code/medium_articles/canopy
for eta in 0.75 1.5 3; do
  (C2_SCALES=123 C2_E=1 C2_ETA=$eta C2_LOG=workspace/r2/c2/smk_eta${eta}_log python -m harness.run --agent workspace/r2/c2/agent.py --seeds 0 --budget 60000 --split val --levels 3 6 9 --n_per_level 4 --procs 1 --threads 1 --out workspace/r2/c2/smk_eta${eta}.json > workspace/r2/c2/smk_eta${eta}.txt 2>&1) &
done
wait
echo done

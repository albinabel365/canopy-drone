#!/bin/bash
# usage: smoke.sh name beta form
cd c:/Work/claude_code/medium_articles/canopy
LWM_BETA=$2 LWM_FORM=$3 LWM_LOG=workspace/r1/c1/smk_$1 python -m harness.run --agent workspace/r1/c1/agent.py --seeds 0 --budget 60000 --n_per_level 4 --levels 3 6 9 --procs 1 --threads 1 --out workspace/r1/c1/smk_$1.json > workspace/r1/c1/smk_$1.txt 2>&1

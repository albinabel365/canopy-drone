#!/bin/bash
# usage: smoke.sh name   (env LWM_* set by caller)
cd c:/Work/claude_code/medium_articles/canopy
LWM_LOG=workspace/r2/c1/smk_$1 python -m harness.run --agent workspace/r2/c1/agent.py --seeds 0 --budget 60000 --n_per_level 4 --levels 3 6 9 --procs 1 --threads 1 --out workspace/r2/c1/smk_$1.json > workspace/r2/c1/smk_$1.txt 2>&1

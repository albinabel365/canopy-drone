#!/bin/bash
# usage: full.sh name   (env LWM_* set by caller)
cd c:/Work/claude_code/medium_articles/canopy
LWM_LOG=workspace/r1/c1/log_$1 python -m harness.run --agent workspace/r1/c1/agent.py --seeds 0 1 2 --budget 300000 --split val --procs 3 --threads 1 --out workspace/r1/c1/results_$1.json > workspace/r1/c1/run_$1.txt 2>&1

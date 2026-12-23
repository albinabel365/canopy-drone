#!/bin/bash
cd c:/Work/claude_code/medium_articles/canopy
LWM_LOG=workspace/r2/c1/log_$1 python -m harness.run --agent workspace/r2/c1/agent.py --seeds 0 1 2 --budget 300000 --split val --procs 3 --threads 1 --out workspace/r2/c1/results_$1.json > workspace/r2/c1/run_$1.txt 2>&1

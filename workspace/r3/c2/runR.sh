#!/bin/bash
# usage: runR.sh NAME  (env flags passed through)
cd c:/Work/claude_code/medium_articles/canopy
N=$1
C3_MODE=main C2_LOG=workspace/r3/c2/log_$N LWM_LOG=workspace/r3/c2/lwm_$N python -m harness.run --agent workspace/r3/c2/agent.py --seeds 0 1 2 --budget 300000 --split val --procs 3 --threads 1 --out workspace/r3/c2/run_$N.json > workspace/r3/c2/run_$N.txt 2>&1

#!/bin/bash
# usage: runR.sh NAME SCALES E SHUF
cd c:/Work/claude_code/medium_articles/canopy
NAME=$1
export C2_SCALES=$2 C2_E=$3 C2_SHUF=$4 C2_ETA=1.5 C2_LOG=workspace/r2/c2/log_$NAME
python -m harness.run --agent workspace/r2/c2/agent.py --seeds 0 1 2 --budget 300000 --split val --procs 3 --threads 1 --out workspace/r2/c2/results_$NAME.json > workspace/r2/c2/run_$NAME.txt 2>&1
echo finished >> workspace/r2/c2/run_$NAME.txt

#!/bin/bash
cd c:/Work/claude_code/medium_articles/canopy
run() { # name budget [ENV=...]
  n=$1; b=$2; shift 2
  date +%s > workspace/r3/c3/t_$n.start
  env "$@" LWM_LOG=workspace/r3/c3/log_$n python -m harness.run --agent workspace/r3/c3/agent.py --seeds 0 1 2 --budget $b --split val --procs 3 --threads 1 --out workspace/r3/c3/run_$n.json > workspace/r3/c3/run_$n.txt 2>&1
  date +%s > workspace/r3/c3/t_$n.end
}
run R0 300000 X=1
run R1 300000 ABL_MEMORY=1
run R2 300000 ABL_PRICING=1
run R3 300000 CURR_MAXLEVEL=7
run R4 100000 X=1
run R5 300000 EVAL_DEPTH_NOISE=1

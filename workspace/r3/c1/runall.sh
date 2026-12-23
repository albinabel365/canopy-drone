#!/bin/bash
cd c:/Work/claude_code/medium_articles/canopy
W=workspace/r3/c1
run() { name=$1; shift
  env "$@" OCC_LOG=$W/log_$name python -m harness.run --agent $W/agent.py --seeds 0 1 2 --budget 300000 --split val --procs 3 --threads 1 --out $W/run_$name.json > $W/run_$name.txt 2>&1
}
run MAIN OCC_ON=1 OCC_MARK=1 OCC_BONUS=1
run NOMARK OCC_ON=1 OCC_MARK=0 OCC_BONUS=1
run SHUF OCC_ON=1 OCC_MARK=1 OCC_BONUS=1 OCC_SHUF=1

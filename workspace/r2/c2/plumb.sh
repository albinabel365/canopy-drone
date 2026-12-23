#!/bin/bash
cd c:/Work/claude_code/medium_articles/canopy
cat workspace/r2/c2/body.py >> workspace/r2/c2/agent.py
export C2_LOG=workspace/r2/c2/plumb_log
time python -m harness.run --agent workspace/r2/c2/agent.py --seeds 0 --budget 20000 --n_per_level 2 --levels 1 5 --procs 1 --threads 1 --out workspace/r2/c2/plumb.json 2>&1 | tail -25

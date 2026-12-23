#!/bin/bash
cd c:/Work/claude_code/medium_articles/canopy
for pair in "main:main" "randtarget:randtarget" "off:off"; do
  m=${pair%%:*}; n=${pair##*:}
  C3_MODE=$m LWM_LOG=workspace/r2/c3/log_$n python -m harness.run --agent workspace/r2/c3/agent.py --seeds 0 1 2 --budget 300000 --split val --procs 3 --threads 1 --out workspace/r2/c3/run_$n.json > workspace/r2/c3/run_$n.txt 2>&1
done

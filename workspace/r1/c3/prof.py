import cProfile, pstats, sys
sys.argv=['x']
from harness import run
import importlib.util
a=run.load_agent('workspace/r1/c3/agent.py',0)
import torch; torch.set_num_threads(1)
run.train(a,20000,0)
cProfile.run("run.evaluate(a,'val',0,2,levels=[10])",'prof.out')
pstats.Stats('prof.out').sort_stats('cumtime').print_stats(14)

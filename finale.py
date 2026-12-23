"""Finale (demonstration only, no claims): 252 drones, one shared freshly trained brain (wiring 100),
fly through a wide secret-species forest; each goal is one pixel of "HAPPY NEW YEAR / 2027"."""
import json, os, sys
import numpy as np
os.environ["CANOPY_FINAL"] = "1"
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "..", "canopy_secret"))
import torch
torch.set_num_threads(4)
from harness.run import load_agent, train, _loop
from harness.canopy import sample_flights, PAD
from harness.env import DroneBatch, Wiring
from ood import build_finale

SEED = 100
OUT = os.path.join(ROOT, "results", "finale")
os.makedirs(OUT, exist_ok=True)

can, goals = build_finale()
fl_path = os.path.join(OUT, "flights.npz")
if os.path.exists(fl_path):
    z = np.load(fl_path); fl = {k: z[k] for k in z.files}
else:
    fl = sample_flights(can, np.random.default_rng(2027), len(goals), goals=goals, margin=1)
    np.savez(fl_path, **fl)
print("flights ready", len(goals), "oracle mean", fl["oracle"].mean())

agent = load_agent(os.path.join(ROOT, "workspace", "final", "agent.py"), SEED)
curve, used = train(agent, 300_000, SEED)
print("trained", used)
agent.phase = "eval"
served = [False]


def src(slot):
    if served[0]:
        return None
    served[0] = True
    return can, fl


env = DroneBatch(Wiring(SEED), 1, len(goals), src, None)
trace = [env.pos.copy() - PAD]
attempt = [env.attempt.copy()]
obs, info = env.observe(), env.info()
while env.active.any():
    a = agent.act(obs, info)
    r, sinfo = env.step(a)
    nobs, ninfo = env.observe(), env.info()
    full = dict(sinfo); full.update(new_flight=ninfo["new_flight"], new_attempt=ninfo["new_attempt"],
                                    active=ninfo["active"], slot=ninfo["slot"])
    agent.observe(obs, a, r, nobs, full)
    obs, info = nobs, ninfo
    trace.append(env.pos.copy() - PAD); attempt.append(env.attempt.copy())
rec = env.records
np.savez_compressed(os.path.join(OUT, "trace.npz"), trace=np.array(trace, np.int16), attempt=np.array(attempt, np.int8),
                    core=np.packbits(can.core.ravel()), shape=np.array(can.core.shape), z_top=can.z_top,
                    start=fl["start"], goal=fl["goal"])
succ = np.mean([r["success"] for r in rec])
summ = dict(drones=len(rec), success=float(succ), first_attempt=float(np.mean([r["success"] and r["attempts"] == 1 for r in rec])),
            collisions=float(np.mean([r["collisions"] for r in rec])), steps=len(trace), oracle_mean=float(fl["oracle"].mean()))
json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print(summ)

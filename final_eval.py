"""Single pre-registered final evaluation (PI only). Needs CANOPY_FINAL=1.

For each method x fresh wiring (100..104): train once (budget per method), snapshot the agent,
then evaluate the snapshot on TEST (40 canopies/level) and, from the same snapshot, on OOD (20/level).
Usage: python final_eval.py <name> <agent.py|oracle> <budget> [seeds...]
"""
import copy, json, os, sys, time
import multiprocessing as mp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness.run import load_agent, train, summarize, ListSource, fixed_list, DRONES_PER, _loop
from harness.canopy import seed_from
from harness.env import DroneBatch, Wiring

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "final")
N_TEST, N_OOD = 40, 20


class TaggedSource(ListSource):
    """Same canopies and order as the harness ListSource; tags each canopy so analysis can resample canopies."""
    def __call__(self, slot):
        out = super().__call__(slot)
        if out is not None:
            out[0].kind = f"{self.split}#{self.k - 1}"
        return out


def evaluate_tagged(agent, split, seed, n):
    agent.phase = "eval"
    src = TaggedSource(split, fixed_list(split, n), seed_from("order", split, seed))
    env = DroneBatch(Wiring(seed), 32, DRONES_PER, src, np.random.default_rng(seed))
    _loop(agent, env)
    return env.records


def oracle_eval(split, seed, n):
    from baselines.oracle import Oracle
    w = Wiring(seed)
    src = TaggedSource(split, fixed_list(split, n), seed_from("order", split, seed))
    env = DroneBatch(w, 32, DRONES_PER, src, None)
    o = Oracle(env)
    while env.active.any():
        env.observe(); env.step(o.act(None, None))
    return env.records


def job(args):
    name, path, budget, seed = args
    import torch
    torch.set_num_threads(1)
    t0 = time.time()
    res = dict(name=name, seed=seed, budget=budget)
    if path == "oracle":
        res["test"] = oracle_eval("test", seed, N_TEST)
        res["ood"] = oracle_eval("ood", seed, N_OOD)
        res["curve"] = []
    else:
        agent = load_agent(path, seed)
        curve, used = train(agent, budget, seed) if budget > 0 else ([], 0)
        res["curve"], res["train_steps"] = curve, used
        snap = copy.deepcopy(agent)
        res["test"] = evaluate_tagged(agent, "test", seed, N_TEST)
        res["ood"] = evaluate_tagged(snap, "ood", seed, N_OOD)
    res["sec"] = time.time() - t0
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{name}_s{seed}.json"), "w") as f:
        json.dump(res, f)
    s, o = summarize(res["test"])["all"], summarize(res["ood"])["all"]
    return f"{name} seed {seed}: test {s['success']:.3f} ood {o['success']:.3f} ({res['sec']/60:.1f} min)"


if __name__ == "__main__":
    assert os.environ.get("CANOPY_FINAL") == "1"
    name, path, budget = sys.argv[1], sys.argv[2], int(sys.argv[3])
    seeds = [int(x) for x in sys.argv[4:]] or [100, 101, 102, 103, 104]
    os.environ["CANOPY_BASELINE"] = "1"
    with mp.get_context("spawn").Pool(len(seeds)) as p:
        for line in p.imap_unordered(job, [(name, path, budget, s) for s in seeds]):
            print(line, flush=True)

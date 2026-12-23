"""Training + evaluation runner (FROZEN harness file - do not edit).

The harness owns the loop. An agent only ever sees observations, rewards and flags.

Agent module contract (a .py file exposing `make_agent(obs_dim, n_actions, seed)`):
    agent.phase                      # set by harness: 'train' or 'eval'
    agent.act(obs, info) -> int array (N,)
        obs  float32 (N, 155); info: new_flight, new_attempt, active (bool arrays), slot (int array)
    agent.observe(obs, actions, rewards, next_obs, info)
        info adds: collided, reached, attempt_failed, flight_done, active_before, and the
        next step's new_flight/new_attempt/active.  Rows with active_before=False are padding.
        If flight_done or attempt_failed is True for a row, next_obs for that row belongs to
        a NEW flight/attempt: treat the transition as terminal.
    optional agent.curriculum(stats) -> list of 10 level weights (or None for uniform)
        stats: dict level -> (n_recent_flights, recent_success_rate) from training flights
    optional agent.end_training()

Usage:
    python -m harness.run --agent path/agent.py --seeds 0 1 2 --budget 300000 --split val --out res.json
Splits: val (development), test / ood / finale (FINAL ONLY: needs env CANOPY_FINAL=1).
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from collections import defaultdict, deque

import numpy as np

from .canopy import build_standard, sample_flights, seed_from
from .env import DroneBatch, Wiring, OBS_DIM, N_ACTIONS

HERE = os.path.dirname(os.path.abspath(__file__))
SECRET = os.path.abspath(os.path.join(HERE, "..", "..", "canopy_secret"))
LEVELS = list(range(1, 11))
DRONES_PER = 8


def load_agent(path, seed):
    spec = importlib.util.spec_from_file_location(f"agent_mod_{seed}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    spec.loader.exec_module(mod)
    return mod.make_agent(OBS_DIM, N_ACTIONS, seed)


# ---------------------------------------------------------------- canopy sources
def _final_guard(split):
    if os.environ.get("CANOPY_FINAL") != "1":
        raise PermissionError(f"split '{split}' is reserved for the single final evaluation")


def fixed_list(split, n_per_level, levels=LEVELS):
    """Deterministic list of (level, canopy_seed, flight_seed) for a fixed split."""
    if split == "val":
        tag = ("val",)
    elif split in ("test", "ood"):
        _final_guard(split)
        salt = open(os.path.join(SECRET, "test_salt.txt")).read().strip()
        tag = (split, salt)
    else:
        raise ValueError(split)
    out = []
    for lv in levels:
        for i in range(n_per_level):
            out.append((lv, seed_from(*tag, lv, i), seed_from(*tag, "flights", lv, i)))
    return out


CACHE = os.path.abspath(os.path.join(HERE, "..", "cache"))
TRAIN_POOL = 150   # pre-built training canopies per level


def build(split, level, cseed):
    if split in ("ood", "finale"):
        sys.path.insert(0, SECRET)
        import ood  # noqa: secret generator, not visible during development
        return ood.build_ood(level, cseed)
    return build_standard(level, cseed)


def get_canopy(split, level, cseed, fseed, drones_per=DRONES_PER):
    """Build (or load from cache) a canopy and its verified flights."""
    from .canopy import Canopy
    root = SECRET if split in ("test", "ood") else CACHE
    d = os.path.join(root, "cache_" + split)
    f = os.path.join(d, f"{level}_{cseed}_{fseed}.npz")
    if os.path.exists(f):
        z = np.load(f)
        core = np.unpackbits(z["core"])[: np.prod(z["shape"])].reshape(z["shape"]).astype(bool)
        can = Canopy(core, int(z["n_layers"]), int(z["level"]), kind=str(z["kind"]), sky=int(z["sky"]))
        fl = dict(start=z["start"], goal=z["goal"], oracle=z["oracle"], needs_descent=z["needs_descent"])
        return can, fl
    can = build(split, level, cseed)
    fl = sample_flights(can, np.random.default_rng(fseed), drones_per)
    os.makedirs(d, exist_ok=True)
    np.savez_compressed(f, core=np.packbits(can.core.ravel()), shape=np.array(can.core.shape), n_layers=can.n_layers,
                        level=can.level, kind=can.kind, sky=can.sky, **fl)
    return can, fl


class ListSource:
    def __init__(self, split, items, order_seed, drones_per=DRONES_PER):
        rng = np.random.default_rng(order_seed)
        self.items = [items[i] for i in rng.permutation(len(items))]
        self.split = split
        self.k = 0
        self.drones_per = drones_per

    def __call__(self, slot):
        if self.k >= len(self.items):
            return None
        lv, cs, fs = self.items[self.k]
        self.k += 1
        return get_canopy(self.split, lv, cs, fs)


class TrainSource:
    def __init__(self, run_seed, agent, env_ref):
        self.run_seed = run_seed
        self.agent = agent
        self.k = 0
        self.env_ref = env_ref
        self.recent = defaultdict(lambda: deque(maxlen=40))
        self.rng = np.random.default_rng(seed_from("trainlevels", run_seed))

    def stats(self):
        return {lv: (len(self.recent[lv]), float(np.mean(self.recent[lv])) if self.recent[lv] else 0.0) for lv in LEVELS}

    def __call__(self, slot):
        w = None
        if hasattr(self.agent, "curriculum"):
            w = self.agent.curriculum(self.stats())
        if w is None:
            w = np.ones(10)
        w = np.clip(np.asarray(w, float), 0, None)
        w = w / w.sum() if w.sum() > 0 else np.ones(10) / 10
        lv = int(self.rng.choice(LEVELS, p=w))
        j = int(self.rng.integers(TRAIN_POOL))       # draw from the pre-built training pool
        self.k += 1
        return get_canopy("train", lv, seed_from("train", lv, j), seed_from("trainflights", lv, j))


def _loop(agent, env, budget=None, on_records=None):
    obs, info = env.observe(), env.info()
    n_rec = 0
    while env.active.any():
        if budget is not None and env.total_steps >= budget:
            break
        a = agent.act(obs, info)
        r, sinfo = env.step(a)
        nobs, ninfo = env.observe(), env.info()
        full = dict(sinfo)
        full.update(new_flight=ninfo["new_flight"], new_attempt=ninfo["new_attempt"],
                    active=ninfo["active"], slot=ninfo["slot"])
        agent.observe(obs, a, r, nobs, full)
        obs, info = nobs, ninfo
        if on_records is not None and len(env.records) > n_rec:
            on_records(env.records[n_rec:], env.total_steps)
            n_rec = len(env.records)


def train(agent, budget, run_seed, n_slots=16):
    wiring = Wiring(run_seed)
    agent.phase = "train"
    src = TrainSource(run_seed, agent, None)
    env = DroneBatch(wiring, n_slots, DRONES_PER, src, np.random.default_rng(run_seed))
    curve = []

    def on_rec(recs, steps):
        for r in recs:
            src.recent[r["level"]].append(r["success"])
            curve.append(dict(step=steps, level=r["level"], success=r["success"], collisions=r["collisions"],
                              attempts=r["attempts"]))

    _loop(agent, env, budget=budget, on_records=on_rec)
    if hasattr(agent, "end_training"):
        agent.end_training()
    return curve, env.total_steps


def evaluate(agent, split, run_seed, n_per_level, n_slots=32, levels=LEVELS):
    wiring = Wiring(run_seed)
    agent.phase = "eval"
    items = fixed_list(split, n_per_level, levels)
    src = ListSource(split, items, seed_from("order", split, run_seed))
    env = DroneBatch(wiring, n_slots, DRONES_PER, src, np.random.default_rng(run_seed))
    _loop(agent, env)
    return env.records, env.total_steps


def summarize(records):
    by = defaultdict(list)
    for r in records:
        by[r["level"]].append(r)
    out = {}
    for lv in sorted(by):
        rs = by[lv]
        succ = np.array([r["success"] for r in rs])
        out[lv] = dict(
            n=len(rs),
            success=float(succ.mean()),
            first_attempt_success=float(np.mean([r["success"] and r["attempts"] == 1 for r in rs])),
            clean=float(np.mean([r["success"] and r["attempts"] == 1 and r["collisions"] == 0 for r in rs])),
            collisions=float(np.mean([r["collisions"] for r in rs])),
            first_attempt_collisions=float(np.mean([r["first_attempt_collisions"] for r in rs])),
            attempts=float(np.mean([r["attempts"] for r in rs])),
            efficiency=float(np.mean([r["oracle"] / r["steps"] for r in rs if r["success"]])) if succ.any() else 0.0,
            needs_descent=float(np.mean([r["needs_descent"] for r in rs])),
        )
    allr = records
    out["all"] = dict(n=len(allr), success=float(np.mean([r["success"] for r in allr])),
                      collisions=float(np.mean([r["collisions"] for r in allr])),
                      attempts=float(np.mean([r["attempts"] for r in allr])))
    return out


def run_one(args_tuple):
    agent_path, seed, budget, split, n_per_level, threads, levels = args_tuple
    try:
        import torch
        torch.set_num_threads(threads)
    except ImportError:
        pass
    t0 = time.time()
    agent = load_agent(agent_path, seed)
    curve, used = train(agent, budget, seed) if budget > 0 else ([], 0)
    t1 = time.time()
    recs, eval_steps = evaluate(agent, split, seed, n_per_level, levels=levels)
    t2 = time.time()
    return dict(seed=seed, train_steps=used, eval_steps=eval_steps, train_sec=t1 - t0, eval_sec=t2 - t1,
                summary=summarize(recs), records=recs, curve=curve)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--budget", type=int, default=300_000)
    ap.add_argument("--split", default="val")
    ap.add_argument("--n_per_level", type=int, default=20)
    ap.add_argument("--levels", type=int, nargs="+", default=LEVELS)
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.budget > 300_000 and os.environ.get("CANOPY_BASELINE") != "1":
        raise SystemExit("training budget is capped at 300,000 drone-steps")
    jobs = [(a.agent, s, a.budget, a.split, a.n_per_level, a.threads, a.levels) for s in a.seeds]
    if a.procs > 1 and len(jobs) > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(min(a.procs, len(jobs))) as pool:
            res = pool.map(run_one, jobs)
    else:
        res = [run_one(j) for j in jobs]
    agg = defaultdict(list)
    for r in res:
        for lv, s in r["summary"].items():
            agg[lv].append(s)
    pooled = {str(lv): {k: float(np.mean([s[k] for s in ss])) for k in ss[0]} for lv, ss in agg.items()}
    out = dict(agent=a.agent, split=a.split, budget=a.budget, seeds=a.seeds, pooled=pooled, runs=res)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f)
    print("level  success  first_att  clean  collisions  attempts  efficiency")
    for lv in [str(l) for l in a.levels] + ["all"]:
        p = pooled[lv]
        print(f"{lv:>5}  {p['success']:.3f}    {p.get('first_attempt_success', float('nan')):.3f}     "
              f"{p.get('clean', float('nan')):.3f}  {p['collisions']:9.2f}  {p['attempts']:.2f}      "
              f"{p.get('efficiency', float('nan')):.3f}")
    print("train_sec", [round(r["train_sec"]) for r in res], "eval_sec", [round(r["eval_sec"]) for r in res])


if __name__ == "__main__":
    main()

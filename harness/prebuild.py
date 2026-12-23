"""Pre-build canopy caches in parallel: python -m harness.prebuild train|val [n]"""
import sys, multiprocessing as mp
from .run import get_canopy, fixed_list, TRAIN_POOL, LEVELS
from .canopy import seed_from

def _job(t):
    split, lv, cs, fs = t
    get_canopy(split, lv, cs, fs)
    return 1

if __name__ == "__main__":
    split = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    if split == "train":
        jobs = [("train", lv, seed_from("train", lv, j), seed_from("trainflights", lv, j)) for lv in LEVELS for j in range(TRAIN_POOL)]
    else:
        jobs = [(split, lv, cs, fs) for lv, cs, fs in fixed_list(split, n)]
    jobs.sort(key=lambda t: -t[1])
    with mp.get_context("spawn").Pool(11) as p:
        print(sum(p.imap_unordered(_job, jobs, chunksize=2)), "built")

import json, os
import numpy as np
os.chdir("c:/Work/claude_code/medium_articles/canopy/workspace/r2/c2")
RUNS = ["R2", "R1", "R3"]
A = {}
for name in RUNS:
    p = f"results_{name}.json"
    if not os.path.exists(p):
        continue
    d = json.load(open(p))
    A[name] = d
    print("=====", name, "seeds", d["seeds"], "train_sec", [round(r["train_sec"]) for r in d["runs"]],
          "eval_sec", [round(r["eval_sec"]) for r in d["runs"]])
    print("lvl  succ  coll  att  first  clean  | per-seed succ")
    for lv in [str(i) for i in range(1, 11)] + ["all"]:
        p_ = d["pooled"][lv]
        ps = [r["summary"][lv]["success"] for r in d["runs"]]
        print(f"{lv:>3} {p_['success']:.3f} {p_['collisions']:7.2f} {p_['attempts']:.2f} {p_.get('first_attempt_success', float('nan')):.3f} "
              f"{p_.get('clean', float('nan')):.3f} | " + " ".join(f"{x:.3f}" for x in ps))
    # join with agent logs
    allj = []
    nm = 0; nt = 0
    for r in d["runs"]:
        s = r["seed"]
        lg = json.load(open(f"log_{name}_s{s}.json"))
        ev = [f for f in lg["flights"] if f[0] == "eval"]
        rec = r["records"]
        n = min(len(ev), len(rec))
        match = sum(1 for i in range(n) if ev[i][2] == rec[i]["steps"] and ev[i][3] == bool(rec[i]["success"]))
        print(f"  seed {s}: agent eval flights {len(ev)}, records {len(rec)}, match {match}/{n}")
        nm += match; nt += max(len(rec), len(ev))
        for i in range(n):
            allj.append(dict(seed=s, level=rec[i]["level"], nd=bool(rec[i]["needs_descent"]), succ=bool(rec[i]["success"]),
                             cells=ev[i][1], steps=ev[i][2], regd=ev[i][4], rega=ev[i][5], sd=ev[i][6], md=ev[i][7], map_=ev[i][8]))
        print("  E R2 checkpoints:", [(c["step"], None if c["e_r2"] is None else round(c["e_r2"], 3)) for c in lg["checkpoints"]],
              "final", lg.get("r2E_final"), "eta_frac train/eval", round(lg["eta_frac_train"], 3), round(lg["eta_frac_eval"], 3))
        print("  eval coll/step", lg["eval_bumps"] / max(1, lg["eval_steps"]))
    print("  JOIN match fraction:", nm / max(1, nt))
    A[name + "_j"] = allj
    # cells per flight
    for lv in (8, 9, 10):
        J = [j for j in allj if j["level"] == lv]
        s = [j["cells"] for j in J if j["succ"]]; f = [j["cells"] for j in J if not j["succ"]]
        print(f"  L{lv} cells/flight all {np.mean([j['cells'] for j in J]):.0f} succ {np.mean(s) if s else float('nan'):.0f} (n={len(s)}) fail {np.mean(f) if f else float('nan'):.0f} (n={len(f)})")
    J = [j for j in allj if j["level"] in (8, 9)]
    print(f"  L8-9 cells/flight mean {np.mean([j['cells'] for j in J]):.0f}")
    # sign check on L1
    J1 = [j for j in allj if j["level"] == 1]
    drop = np.array([j["sd"] - j["md"] for j in J1]); mp = np.array([j["map_"] for j in J1])
    print(f"  sign check L1: corr(max axis progress, distance drop)={np.corrcoef(drop, mp)[0,1]:.3f}, mean drop {drop.mean():.1f}, mean axis prog {mp.mean():.1f}")
    # L10 excursion
    J = [j for j in allj if j["level"] == 10]
    ex = np.array([(j["regd"] >= 3) or (j["rega"] >= 3) for j in J]); su = np.array([j["succ"] for j in J]); nd = np.array([j["nd"] for j in J])
    print(f"  L10: n={len(J)} excursion frac {ex.mean():.3f}; success w/ exc {su[ex].mean() if ex.any() else float('nan'):.3f} (n={ex.sum()}), w/o {su[~ex].mean() if (~ex).any() else float('nan'):.3f}")
    for lab, m in (("needs_descent", nd), ("no descent", ~nd)):
        print(f"  L10 {lab}: n={m.sum()} success {su[m].mean():.3f} cells {np.mean([j['cells'] for j, mm in zip(J, m) if mm]):.0f} excursion {ex[m].mean():.3f}")
    # clean / coll per flight all
    print("  overall coll/flight", d["pooled"]["all"]["collisions"])

# bootstrap diffs
rng = np.random.default_rng(0)
def boot(a, b, lvls):
    xa = [(j["seed"], j["succ"]) for j in A[a + "_j"] if j["level"] in lvls]
    xb = [(j["seed"], j["succ"]) for j in A[b + "_j"] if j["level"] in lvls]
    ya = np.array([x[1] for x in xa], float); yb = np.array([x[1] for x in xb], float)
    ds = [rng.choice(ya, len(ya)).mean() - rng.choice(yb, len(yb)).mean() for _ in range(2000)]
    return ya.mean() - yb.mean(), np.percentile(ds, [2.5, 97.5])
for a, b in (("R2", "R1"), ("R2", "R3")):
    if a + "_j" in A and b + "_j" in A:
        for lv in ([8], [9], [8, 9]):
            print(a, "-", b, "levels", lv, boot(a, b, lv))

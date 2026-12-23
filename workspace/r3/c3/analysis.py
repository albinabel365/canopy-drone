"""R3/C3 analysis (style of r2/c2/analyze.py). Joins agent eval flights (JSONL) to harness records in order.
Join accepted only if >= 99.5% of (steps, success) pairs match. NOTE: records carry NO canopy id, so canopy-clustered CIs are
impossible; flight-level percentile bootstrap CIs below are optimistic (8 drones share a canopy). No canopy ids are invented.
Usage: python workspace/r3/c3/analysis.py > workspace/r3/c3/analysis_out.txt
"""
import json, os
import numpy as np

D = "c:/Work/claude_code/medium_articles/canopy/workspace/r3/c3"
R2 = "c:/Work/claude_code/medium_articles/canopy/workspace/r2/c3"
NAMES = ["R0", "R1", "R2", "R3", "R4", "R5"]
DESC = {"R0": "B1 re-run 300k", "R1": "ABL_MEMORY", "R2": "ABL_PRICING", "R3": "CURR_MAXLEVEL=7", "R4": "budget 100k", "R5": "EVAL_DEPTH_NOISE"}
rng = np.random.default_rng(12345)
NB = 2000
A = {}


def load(path):
    return json.load(open(path))


def join(name, d):
    out = []; nm = nt = 0; info = []
    for r in d["runs"]:
        s = r["seed"]; rec = r["records"]
        fn = f"{D}/log_{name}_s{s}.jsonl"
        ev = [json.loads(l) for l in open(fn)] if os.path.exists(fn) else []
        ev = [e for e in ev if e["phase"] == "eval"]
        n = min(len(ev), len(rec))
        m = sum(1 for i in range(n) if ev[i]["steps"] == rec[i]["steps"] and ev[i]["reached"] == bool(rec[i]["success"]))
        info.append((s, len(ev), len(rec), m)); nm += m; nt += max(len(ev), len(rec))
        for i in range(n):
            e = ev[i]; q = rec[i]
            out.append(dict(seed=s, i=i, level=q["level"], nd=bool(q["needs_descent"]), succ=bool(q["success"]), att=q["attempts"],
                            coll=q["collisions"], c1=q["first_attempt_collisions"], steps=q["steps"], cells=e["cells_visited"],
                            disc=e["disc_last100"], nopen=e.get("n_open_final"), replays=e["replays"], aborts=e["replay_aborts"]))
    frac = nm / max(1, nt)
    return out, frac, info


def flights_of(d):  # no join needed: from harness records only
    out = []
    for r in d["runs"]:
        for i, q in enumerate(r["records"]):
            out.append(dict(seed=r["seed"], i=i, level=q["level"], nd=bool(q["needs_descent"]), succ=bool(q["success"]), att=q["attempts"],
                            coll=q["collisions"], c1=q["first_attempt_collisions"]))
    return out


for n in NAMES:
    p = f"{D}/run_{n}.json"
    if os.path.exists(p):
        d = load(p)
        j, frac, info = join(n, d)
        A[n] = dict(d=d, F=flights_of(d), J=j, frac=frac, info=info)
ref = {}
for nm_, f in (("r2main", "run_main.json"), ("r2off", "run_off.json")):
    if os.path.exists(f"{R2}/{f}"):
        d = load(f"{R2}/{f}"); ref[nm_] = dict(d=d, F=flights_of(d))


def rate(F, lv=None, key="succ", nd=None):
    x = [f[key] for f in F if (lv is None or f["level"] in lv) and (nd is None or f["nd"] == nd)]
    return float(np.mean(x)) if x else float("nan")


def seed_rates(F, lv=None, key="succ"):
    return [rate([f for f in F if f["seed"] == s], lv, key) for s in sorted({f["seed"] for f in F})]


def paired(Fa, Fb, lv):
    """variant a minus reference b: per-seed, mean, min, max, sign consistency, paired bootstrap on flight index (same fixed flight list per seed)."""
    sa = seed_rates(Fa, lv); sb = seed_rates(Fb, lv)
    ds = np.array(sa) - np.array(sb)
    # records are in completion order, which differs between runs, so flights cannot be paired by index: use an UNPAIRED
    # flight-level bootstrap (resample each run's flights within seed and level, difference of pooled rates). Conservative vs a paired test.
    def groups(F):
        g = {}
        for f in F:
            if f["level"] in lv:
                g.setdefault((f["seed"], f["level"]), []).append(f["succ"])
        return {k: np.array(v, float) for k, v in g.items()}
    ga, gb = groups(Fa), groups(Fb)
    na = sum(len(v) for v in ga.values()); nb = sum(len(v) for v in gb.values())
    bs = [sum(v[rng.integers(0, len(v), len(v))].sum() for v in ga.values()) / na - sum(v[rng.integers(0, len(v), len(v))].sum() for v in gb.values()) / nb for _ in range(NB)]
    ci = tuple(np.percentile(bs, [2.5, 97.5]))
    return float(ds.mean()), float(ds.min()), float(ds.max()), bool(np.all(ds < 0) or np.all(ds > 0)), ci


def boot_ci(F, lv):
    """stratified-by-level, within-seed flight bootstrap of pooled success."""
    groups = {}
    for f in F:
        if f["level"] in lv:
            groups.setdefault((f["seed"], f["level"]), []).append(f["succ"])
    ar = {k: np.array(v, float) for k, v in groups.items()}
    tot_n = sum(len(v) for v in ar.values())
    bs = [sum(v[rng.integers(0, len(v), len(v))].sum() for v in ar.values()) / tot_n for _ in range(NB)]
    return tuple(np.percentile(bs, [2.5, 97.5]))


L = lambda a, b: list(range(a, b + 1))
out = []
P = out.append
for n, a in A.items():
    d = a["d"]
    P(f"===== {n} ({DESC[n]}) seeds {d['seeds']} budget {d['budget']}")
    P("wall-clock train_sec " + str([round(r["train_sec"]) for r in d["runs"]]) + " eval_sec " + str([round(r["eval_sec"]) for r in d["runs"]]))
    P("JOIN per seed (seed, agent eval flights, records, matching (steps,success)): " + str(a["info"]) + f"  match fraction {a['frac']:.4f}  ->  {'ACCEPTED' if a['frac'] >= 0.995 else 'REJECTED'}")
    P("lvl  succ [95% flight-bootstrap CI]  first  coll  att  | per-seed succ")
    for lv in [str(i) for i in range(1, 11)] + ["all"]:
        p_ = d["pooled"][lv]
        ps = [r["summary"][lv]["success"] for r in d["runs"]]
        ci = boot_ci(a["F"], L(1, 10) if lv == "all" else [int(lv)])
        P(f"{lv:>3} {p_['success']:.3f} [{ci[0]:.3f},{ci[1]:.3f}] {p_.get('first_attempt_success', float('nan')):.3f} {p_['collisions']:6.2f} {p_['attempts']:.2f} | " + " ".join(f"{x:.3f}" for x in ps))
    F = a["F"]
    P(f"  L1-5 {rate(F, L(1,5)):.3f}  L1-7 {rate(F, L(1,7)):.3f}  L6-10 {rate(F, L(6,10)):.3f}  L8-10 {rate(F, L(8,10)):.3f}")
    P("  L10 needs-descent split: " + "; ".join(f"{lab} n={sum(1 for f in F if f['level']==10 and f['nd']==v)} success {rate(F,[10],nd=v):.3f}" for lab, v in (("needs_descent", True), ("no_descent", False))))
    if a["frac"] >= 0.995:
        J = a["J"]
        P("  failure-type split (failed flights; discovering = new cells in last 100 steps of final attempt):")
        for lab, lv, nd in (("L1-7", L(1, 7), None), ("L8-10", L(8, 10), None), ("L10 needs_descent", [10], True), ("L10 no_descent", [10], False)):
            fl = [j for j in J if j["level"] in lv and (nd is None or j["nd"] == nd) and not j["succ"]]
            nd_ = sum(1 for j in fl if j["disc"] >= 1)
            P(f"    {lab}: failed n={len(fl)} discovering {nd_} ({nd_/max(1,len(fl)):.2f}) saturated {len(fl)-nd_}; mean n_open_final {np.mean([j['nopen'] for j in fl if j['nopen'] is not None]) if fl else float('nan'):.1f}")
        for lv in (8, 9, 10):
            Jl = [j for j in J if j["level"] == lv]
            P(f"    L{lv} mean cells/flight {np.mean([j['cells'] for j in Jl]):.0f}, replays/flight {np.mean([j['replays'] for j in Jl]):.2f}, aborts/flight {np.mean([j['aborts'] for j in Jl]):.2f}")
    # learning curve from agent log
    for r in d["runs"]:
        fn = f"{D}/log_{n}_s{r['seed']}.json"
        if os.path.exists(fn):
            lg = json.load(open(fn))
            P(f"  seed {r['seed']} checkpoints (step, bump_auc, prog_r2): " + str([(c["step"], None if c["bump_auc"] is None else round(c["bump_auc"], 3), None if c["prog_r2"] is None else round(c["prog_r2"], 3)) for c in lg["checkpoints"]]) + " D=" + str(lg["D"]) if n == "R0" else "")
    P("")

# paired differences and verdicts
V = []
def drop(a, b, lv):
    return rate(b, lv) - rate(a, lv)
if "R0" in A:
    R0 = A["R0"]["F"]
    P("===== PAIRED DIFFERENCES vs R0 (variant - R0), per-seed mean [min,max], sign-consistent, unpaired flight-bootstrap 95% CI of pooled difference")
    for n in NAMES[1:]:
        if n in A:
            for lab, lv in (("all", L(1, 10)), ("L1-7", L(1, 7)), ("L6-10", L(6, 10)), ("L8-10", L(8, 10)), ("L10", [10])):
                m, lo, hi, sc, ci = paired(A[n]["F"], R0, lv)
                P(f"  {n} {lab:6}: {m:+.3f} [{lo:+.3f},{hi:+.3f}] sign-consistent={sc} CI [{ci[0]:+.3f},{ci[1]:+.3f}]")
            P(f"  {n} collisions/flight {A[n]['d']['pooled']['all']['collisions']:.2f} vs R0 {A['R0']['d']['pooled']['all']['collisions']:.2f}")
    if "R4" in A:
        P("===== 100k as % of 300k (success) per level")
        for lv in range(1, 11):
            a = rate(A["R4"]["F"], [lv]); b = rate(R0, [lv]); P(f"  L{lv}: 100k {a:.3f} / 300k {b:.3f} = {100*a/b if b > 0 else float('nan'):.0f}%")
        P(f"  overall ratio {rate(A['R4']['F'])/rate(R0):.3f}")
    if "R3" in A:
        P("===== extrapolation L8-10: R0 (full curriculum) vs R3 (levels 8-10 never trained)")
        for lv in (8, 9, 10):
            P(f"  L{lv}: R0 {rate(R0,[lv]):.3f}  R3 {rate(A['R3']['F'],[lv]):.3f}  coll R0 {np.mean([f['coll'] for f in R0 if f['level']==lv]):.1f} R3 {np.mean([f['coll'] for f in A['R3']['F'] if f['level']==lv]):.1f}")
    P("===== PRE-DECLARED PREDICTIONS (thresholds applied mechanically)")
    def row(c, rule, val, ok):
        V.append((c, rule, val, "PASS" if ok else "FAIL"))
    if "R1" in A:
        v = drop(A["R1"]["F"], R0, L(6, 10)); row("(a1) visit memory", "L6-10 drop >= 0.10", f"drop {v:+.3f}", v >= 0.10)
    if "R2" in A:
        v = drop(A["R2"]["F"], R0, L(6, 10)); row("(a2) pricing (directive)", "L6-10 drop >= 0.10", f"drop {v:+.3f}", v >= 0.10)
        c0 = A["R0"]["d"]["pooled"]["all"]["collisions"]; c2 = A["R2"]["d"]["pooled"]["all"]["collisions"]
        ds = rate(A["R2"]["F"]) - rate(R0)
        row("(a2') pricing proper", "coll/flight >= 2x AND |overall change| <= 0.02", f"coll x{c2/c0:.2f}, overall change {ds:+.3f}", c2 >= 2 * c0 and abs(ds) <= 0.02)
    if "r2off" in ref:
        F0 = ref["r2off"]["F"]
        v = drop(F0, R0, L(6, 10)); row("(a3) retry resumption (r2/c3 run_off)", "L6-10 drop >= 0.10", f"L6-10 drop {v:+.3f}; L8-10 drop {drop(F0, R0, L(8,10)):+.3f}", v >= 0.10)
    if "R3" in A:
        loss = drop(A["R3"]["F"], R0, L(8, 10)); ch = rate(A["R3"]["F"], L(1, 7)) - rate(R0, L(1, 7))
        row("(b) extrapolation", "L8-10 loss <= 0.05 AND |L1-7 change| <= 0.02", f"L8-10 loss {loss:+.3f}; L1-7 change {ch:+.3f}", loss <= 0.05 and abs(ch) <= 0.02)
    if "R4" in A:
        r = rate(A["R4"]["F"]) / rate(R0); row("(c) quick learning", "overall(100k) >= 0.95 x overall(300k)", f"ratio {r:.3f}", r >= 0.95)
    if "R5" in A:
        v = drop(A["R5"]["F"], R0, L(1, 10)); row("(d) visual shift", "overall drop <= 0.05", f"drop {v:+.3f}; L6-10 drop {drop(A['R5']['F'], R0, L(6,10)):+.3f}; coll/flight {A['R5']['d']['pooled']['all']['collisions']:.2f} vs {A['R0']['d']['pooled']['all']['collisions']:.2f}", v <= 0.05)
    if A["R0"]["frac"] >= 0.995:
        J = A["R0"]["J"]
        fl = [j for j in J if j["level"] >= 8 and not j["succ"]]
        fd = sum(1 for j in fl if j["disc"] >= 1) / max(1, len(fl))
        f_nd = 1 - rate([j for j in J if j["level"] == 10], [10], nd=True) if False else None
        Fn = [f for f in R0 if f["level"] == 10]
        fr_nd = 1 - rate(Fn, [10], nd=True); fr_nn = 1 - rate(Fn, [10], nd=False)
        row("(e) failures = search timeouts", ">= 70% discovering AND |fail(nd)-fail(no nd)| <= 0.10", f"discovering {fd:.2f} (n={len(fl)}); fail nd {fr_nd:.3f} vs no-nd {fr_nn:.3f}", fd >= 0.70 and abs(fr_nd - fr_nn) <= 0.10)
    else:
        V.append(("(e) failures = search timeouts", "", "join rejected (<99.5% match)", "NOT EVALUABLE"))
    if "r2main" in ref:
        a = rate(R0); b = rate(ref["r2main"]["F"]); row("repro vs r2/c3 run_main", "|overall diff| <= 0.01", f"R0 {a:.3f} vs r2 {b:.3f}", abs(a - b) <= 0.01)
    P("| claim | rule | measured | verdict |"); P("|---|---|---|---|")
    for v in V:
        P("| " + " | ".join(v) + " |")
    P("")
    P(f"Stop bar (val, pre-registered): overall >= 0.88 AND L10 >= 0.65 -> R0 overall {rate(R0):.3f}, L10 {rate(R0,[10]):.3f}")
print("\n".join(out))

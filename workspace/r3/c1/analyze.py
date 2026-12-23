"""R3/C1 analysis (adapted from r2/c2/analyze.py). Joins agent eval flight tuples to harness records in eval completion order.
Join accepted per seed only if 1600/1600 (steps, success) match. Records carry no canopy id: bootstraps are over flights
(optimistic, 8 drones share a canopy). Flight order differs between runs, so differences are unpaired by flight; per-seed
differences use per-seed rates on the same fixed flight set. B1 reference: r2/c3/run_main.json (outcomes) and r3/c3 R0 (cells).
"""
import json, os
import numpy as np

W = "c:/Work/claude_code/medium_articles/canopy/workspace/r3/c1"
R2C3 = "c:/Work/claude_code/medium_articles/canopy/workspace/r2/c3"
R3C3 = "c:/Work/claude_code/medium_articles/canopy/workspace/r3/c3"
RUNS = [("MAIN", "MAIN"), ("NOMARK", "NOMARK"), ("SHUF", "SHUF")]
rng = np.random.default_rng(0)
A = {}


def recs_of(d):
    out = []
    for r in d["runs"]:
        for i, q in enumerate(r["records"]):
            out.append(dict(seed=r["seed"], i=i, level=q["level"], nd=bool(q["needs_descent"]), succ=bool(q["success"]), att=q["attempts"],
                            coll=q["collisions"], c1=q["first_attempt_collisions"], steps=q["steps"], first=bool(q["success"] and q["attempts"] == 1),
                            cells=None, cells_all=None))
    return out


def join_occ(name, d):
    F = recs_of(d); nm = nt = 0; info = []
    for r in d["runs"]:
        s = r["seed"]; lg = json.load(open(f"{W}/log_{name}_s{s}.json"))
        ev = [f for f in lg["flights"] if f[0] == "eval"]; rec = r["records"]
        n = min(len(ev), len(rec))
        m = sum(1 for i in range(n) if ev[i][2] == rec[i]["steps"] and ev[i][3] == bool(rec[i]["success"]))
        info.append((s, len(ev), len(rec), m)); nm += m; nt += max(len(ev), len(rec))
        ok = (m == len(rec) == len(ev))
        if ok:
            for i in range(n):
                f = [x for x in F if x["seed"] == s and x["i"] == i][0] if False else None
            base = [k for k, x in enumerate(F) if x["seed"] == s][0]
            for i in range(n):
                F[base + i]["cells"] = ev[i][1]; F[base + i]["cells_all"] = ev[i][8]
    return F, nm / max(1, nt), info


def join_b1():
    d = json.load(open(f"{R3C3}/run_R0.json")); F = recs_of(d); nm = nt = 0
    for r in d["runs"]:
        s = r["seed"]; fn = f"{R3C3}/log_R0_s{s}.jsonl"
        ev = [json.loads(l) for l in open(fn)]; ev = [e for e in ev if e["phase"] == "eval"]; rec = r["records"]
        n = min(len(ev), len(rec))
        m = sum(1 for i in range(n) if ev[i]["steps"] == rec[i]["steps"] and ev[i]["reached"] == bool(rec[i]["success"]))
        nm += m; nt += max(len(ev), len(rec))
        base = [k for k, x in enumerate(F) if x["seed"] == s][0]
        for i in range(n):
            F[base + i]["cells"] = ev[i]["cells_visited"]
    return F, nm / max(1, nt), d


def rate(F, lv=None, key="succ", nd=None):
    x = [f[key] for f in F if (lv is None or f["level"] in lv) and (nd is None or f["nd"] == nd)]
    return float(np.mean(x)) if x else float("nan")


def seed_rates(F, lv=None, key="succ"):
    return [rate([f for f in F if f["seed"] == s], lv, key) for s in sorted({f["seed"] for f in F})]


def diff(Fa, Fb, lv, key="succ"):
    sa = np.array(seed_rates(Fa, lv, key)); sb = np.array(seed_rates(Fb, lv, key)); ds = sa - sb
    ya = np.array([f[key] for f in Fa if f["level"] in lv], float); yb = np.array([f[key] for f in Fb if f["level"] in lv], float)
    bs = [rng.choice(ya, len(ya)).mean() - rng.choice(yb, len(yb)).mean() for _ in range(2000)]
    return ds.mean(), ds.tolist(), np.percentile(bs, [2.5, 97.5]).tolist()


# B1
b1d = json.load(open(f"{R2C3}/run_main.json")); B1 = recs_of(b1d)
B1c, fr_b1, b1r0 = join_b1()
print(f"B1 (r2/c3 run_main) overall {b1d['pooled']['all']['success']:.4f} coll {b1d['pooled']['all']['collisions']:.2f}; r3/c3 R0 re-run join {fr_b1:.4f} overall {b1r0['pooled']['all']['success']:.4f}")
for name, tag in RUNS:
    p = f"{W}/run_{name}.json"
    if not os.path.exists(p):
        continue
    d = json.load(open(p)); F, fr, info = join_occ(name, d); A[name] = dict(d=d, F=F)
    print(f"\n===== {name}  train_sec {[round(r['train_sec']) for r in d['runs']]} eval_sec {[round(r['eval_sec']) for r in d['runs']]}")
    print("join (seed, agent eval flights, records, matched):", info, " overall join fraction", round(fr, 4))
    print("lvl  succ  first  att   coll  cells(MAIN-run) | cellsB1(R0) | per-seed succ")
    for lv in range(1, 11):
        L = [lv]; Fl = [f for f in F if f["level"] == lv]; Fb = [f for f in B1c if f["level"] == lv]
        cm = np.mean([f["cells"] for f in Fl if f["cells"] is not None]) if fr == 1 else float("nan")
        cb = np.mean([f["cells"] for f in Fb if f["cells"] is not None])
        print(f"{lv:>3} {rate(F, L):.3f} {rate(F, L, 'first'):.3f} {rate(F, L, 'att'):.2f} {rate(F, L, 'coll'):6.2f} {cm:7.0f} | {cb:7.0f} | "
              + " ".join(f"{x:.3f}" for x in seed_rates(F, L)))
    print(f"all {rate(F):.3f} first {rate(F, key='first'):.3f} att {rate(F, key='att'):.2f} coll {rate(F, key='coll'):.2f} | per-seed", [round(x, 3) for x in seed_rates(F)])
    L8 = [8, 9, 10]
    print(f"L8-10 pooled succ {rate(F, L8):.3f} per-seed {[round(x, 3) for x in seed_rates(F, L8)]}; first {rate(F, L8, 'first'):.3f}; coll L8-10 {rate(F, L8, 'coll'):.2f}")
    if fr == 1:
        cm = np.mean([f["cells"] for f in F if f["level"] in L8]); cb = np.mean([f["cells"] for f in B1c if f["level"] in L8])
        print(f"cells/flight L8-10: this {cm:.0f} vs B1(R0) {cb:.0f} ({(cm / cb - 1) * 100:+.1f}%); all-level {np.mean([f['cells'] for f in F]):.1f} vs B1 {np.mean([f['cells'] for f in B1c]):.1f}; (r2/c3 log visited_eval B1 = 176.2)")
    J10 = [f for f in F if f["level"] == 10]
    for lab, nd in (("needs_descent", True), ("no descent", False)):
        x = [f for f in J10 if f["nd"] == nd]
        print(f"L10 {lab}: n={len(x)} succ {np.mean([f['succ'] for f in x]):.3f}  (B1: {rate([f for f in B1 if f['level'] == 10], nd=nd):.3f})")
    # agent logs
    for r in d["runs"]:
        s = r["seed"]; lg = json.load(open(f"{W}/log_{name}_s{s}.json")); o = lg["occ"]
        print(f"-- seed {s}: bump checkpoints", [(c['step'], None if c['bump_auc'] is None else round(c['bump_auc'], 3), None if c['prog_r2'] is None else round(c['prog_r2'], 3)) for c in lg["checkpoints"]], " D", np.round(lg["D"], 2).tolist(), "Dn", [int(x) for x in lg["Dn"]])
        gs = o["gate_steps"]
        for ph in ("train", "eval"):
            tot = sum(gs[ph]); mf = max(1, o["mflights"][ph])
            print(f"   {ph}: gate-open frac {gs[ph][1] / max(1, tot):.3f}  marks/flight {o['marks'][ph][0] / mf:.0f} (flights {o['mflights'][ph]})")
        conf = np.array(o["conf"]); cg = np.array(o["conf_gate"])
        tc = conf.sum((0, 2)); print(f"   marks resolved: confirmed {tc[0]} contradicted {tc[1]} frac {tc[1] / max(1, tc.sum()):.3f}; by gate closed/open", [(int(a), int(b), round(b / max(1, a + b), 3)) for a, b in cg.tolist()],
                                      " by k (conf,contra,frac):", [(int(conf[:, 0, k].sum()), int(conf[:, 1, k].sum()), round(conf[:, 1, k].sum() / max(1, conf[:, :, k].sum()), 3)) for k in range(8)])
        print(f"   incons (VIS&BLK) {o['incons']}  flights emitted {o['flights_emitted']} rows train/held {o['rows_train']}/{o['rows_held']}  ring {o['osize']}/{o['hsize']}  gate_open_end {o['gate_open']} valve_ok {o['valve_ok']}")
        print("   held-out C-head AUC per k (k=1..8) | P-head AUC | gate g  [phase step]")
        ck = o["ckpts"]; ek = [c for c in ck if c["phase"] == "eval"]
        keep = [c for c in ck if c["phase"] == "train"] + ek[::8] + ek[-1:]
        for c in keep:
            q = c["q"]
            if q is None:
                print(f"   [{c['phase']} {c['step']}] no held-out yet"); continue
            f = lambda x: "  -  " if x[0] is None else f"{x[0]:.3f}"
            print(f"   [{c['phase']} {c['step']}] C: " + " ".join(f(x) for x in q[1]) + " | P: " + " ".join(f(x) for x in q[0]) + f" | g {c['gate'] if c['gate'] is None else round(c['gate'], 3)} open {c['gate_open']} contra {None if c['contra_frac'] is None else round(c['contra_frac'], 3)}")
        if s == 0:
            last = o["ckpts"][-1]["q"]
            print("   per-k held-out label counts (C head, npos/nneg) final:", [(x[2], x[3]) for x in last[1]] if last else None)
            print("   per-k held-out label counts (P head, npos/nneg) final:", [(x[2], x[3]) for x in last[0]] if last else None)

# decisions
if "MAIN" in A:
    print("\n===== PAIRED DIFFERENCES (L8-10 pooled unless noted): mean per-seed diff, per-seed diffs, flight-bootstrap 95% CI (optimistic)")
    L8 = [8, 9, 10]
    for other, lab in (("B1", B1), ("NOMARK", A.get("NOMARK", {}).get("F")), ("SHUF", A.get("SHUF", {}).get("F"))):
        if other is None or lab is None:
            continue
        m, ds, ci = diff(A["MAIN"]["F"], lab, L8)
        print(f"MAIN - {other}: L8-10 {m:+.3f} per-seed {[round(x, 3) for x in ds]} CI {np.round(ci, 3).tolist()}")
        m, ds, ci = diff(A["MAIN"]["F"], lab, list(range(1, 11)))
        print(f"MAIN - {other}: overall {m:+.3f} per-seed {[round(x, 3) for x in ds]}")
        for lv in (8, 9, 10):
            m, ds, ci = diff(A["MAIN"]["F"], lab, [lv]); print(f"    L{lv} {m:+.3f} per-seed {[round(x, 3) for x in ds]}")
    if "NOMARK" in A:
        m, ds, ci = diff(A["NOMARK"]["F"], B1, [8, 9, 10]); print(f"NOMARK - B1: L8-10 {m:+.3f} per-seed {[round(x, 3) for x in ds]}")
    M = A["MAIN"]["F"]; coll = np.mean([f["coll"] for f in M])
    ov = rate(M); l810 = rate(M, [8, 9, 10]); b810 = rate(B1, [8, 9, 10])
    dmb = l810 - b810
    dsd = np.array(seed_rates(M, [8, 9, 10])) - np.array(seed_rates(B1, [8, 9, 10]))
    dmr = None
    if "SHUF" in A:
        dmr = l810 - rate(A["SHUF"]["F"], [8, 9, 10])
    print(f"\nMAIN-B1 L8-10 {dmb:+.3f}, same sign 3/3: {bool((dsd > 0).all())}; MAIN-SHUF {dmr}; coll/flight {coll:.2f}; overall {ov:.3f}")
    sup = dmb >= 0.08 and bool((dsd > 0).all()) and dmr is not None and dmr >= 0.05
    ref = dmb < 0.03 or coll > 3 or ov < 0.775 or (dmr is not None and dmr < 0.02)
    print("VERDICT:", "SUPPORTED" if sup else ("REFUTED" if ref else "INCONCLUSIVE"))
    # point predictions
    print("L8 >= .75:", rate(M, [8]), " L9 >= .40:", rate(M, [9]), " L10 >= .10:", rate(M, [10]), " overall >= .81:", ov, " coll <= 2.5:", coll,
          " L8-10 first >= .18:", rate(M, [8, 9, 10], 'first'))
    print(f"stop bar (0.88 / 0.65): overall {ov:.3f} L10 {rate(M, [10]):.3f}")

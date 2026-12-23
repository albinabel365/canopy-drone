import json, os, sys
import numpy as np
os.chdir("c:/Work/claude_code/medium_articles/canopy/workspace/r3/c2")
RUNS = {"B1": ("../../r2/c3/run_main.json", None), "R1": ("run_R1.json", "log_R1"), "R2": ("run_R2.json", "log_R2"), "R3": ("run_R3.json", "log_R3")}
A = {}
out = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)

for name, (rf, lg) in RUNS.items():
    if not os.path.exists(rf):
        continue
    d = json.load(open(rf)); J = []
    nm = 0; nt = 0
    for r in d["runs"]:
        s = r["seed"]; rec = r["records"]
        ev = None
        if lg:
            ev = [json.loads(l) for l in open(f"{lg}_s{s}.jsonl")]; ev = [e for e in ev if e["phase"] == "eval"]
            n = min(len(ev), len(rec))
            m = sum(1 for i in range(n) if ev[i]["steps"] == rec[i]["steps"] and ev[i]["reached"] == bool(rec[i]["success"]))
            nm += m; nt += max(len(ev), len(rec))
        for i, x in enumerate(rec):
            j = dict(seed=s, level=x["level"], succ=bool(x["success"]), att=x["attempts"], coll=x["collisions"], nd=bool(x["needs_descent"]),
                     first=bool(x["success"]) and x["attempts"] == 1, steps=x["steps"])
            if ev is not None and i < len(ev):
                j["ev"] = ev[i]
            J.append(j)
    A[name] = dict(d=d, J=J)
    if lg:
        P(f"== {name} join match fraction {nm}/{nt} = {nm/max(1,nt):.4f}; train_sec {[round(r['train_sec']) for r in d['runs']]} eval_sec {[round(r['eval_sec']) for r in d['runs']]}")

def sel(name, lv=None, seed=None, nd=None):
    return [j for j in A[name]["J"] if (lv is None or j["level"] in lv) and (seed is None or j["seed"] == seed) and (nd is None or j["nd"] == nd)]
def m(L, k): return float(np.mean([j[k] for j in L])) if L else float("nan")

P("\n### Table 1: per-level Success@3 (pooled over seeds 0,1,2)")
P("level | " + " | ".join(A.keys()))
for lv in list(range(1, 11)) + ["8-10", "all"]:
    L = {"8-10": [8, 9, 10], "all": list(range(1, 11))}.get(lv, [lv])
    P(f"{lv} | " + " | ".join(f"{m(sel(n, L), 'succ'):.3f}" for n in A))
P("\n### Table 2: first-attempt success (derived: success & attempts==1)")
for lv in list(range(1, 11)) + ["8-10", "all"]:
    L = {"8-10": [8, 9, 10], "all": list(range(1, 11))}.get(lv, [lv])
    P(f"{lv} | " + " | ".join(f"{m(sel(n, L), 'first'):.3f}" for n in A))
P("\n### Table 3: collisions/flight | attempts/flight")
for lv in list(range(1, 11)) + ["8-10", "all"]:
    L = {"8-10": [8, 9, 10], "all": list(range(1, 11))}.get(lv, [lv])
    P(f"{lv} | " + " | ".join(f"{m(sel(n, L), 'coll'):.2f}/{m(sel(n, L), 'att'):.2f}" for n in A))
P("\n### Table 4: per-seed L8-10 pooled Success@3 and overall")
for n in A:
    P(n, "L8-10:", [round(m(sel(n, [8, 9, 10], s), "succ"), 3) for s in (0, 1, 2)], "overall:", [round(m(sel(n, None, s), "succ"), 3) for s in (0, 1, 2)],
      "L10 per seed:", [round(m(sel(n, [10], s), "succ"), 3) for s in (0, 1, 2)])
P("\n### Table 5: L10 split by needs_descent")
for n in A:
    P(n, "needs_descent n=%d succ %.3f | no descent n=%d succ %.3f" % (len(sel(n, [10], nd=True)), m(sel(n, [10], nd=True), "succ"), len(sel(n, [10], nd=False)), m(sel(n, [10], nd=False), "succ")))

P("\n### Table 6: C2 trigger statistics per level (eval), per flight / per attempt")
for n in ("R1", "R2", "R3"):
    if n not in A: continue
    P(f"-- {n}")
    P("lvl | events/att | fired/att | supp/att | no_route/flt | cells/flt | replay len mean/med | abort rate | arrival rate | frac jump windows >=1 new | frac stay windows >=1 new | closures/flt | mass/flt | reprobe/flt | censored frac")
    for lv in list(range(1, 11)) + ["8-10"]:
        L = {"8-10": [8, 9, 10]}.get(lv, [lv]); E = [j["ev"] for j in sel(n, L) if "ev" in j]
        if not E: continue
        att = sum(e["attempts"] for e in E)
        rl = [x for e in E for x in e["routes"] if x > 0]
        jw = [w for e in E for w in e["wins"] if w[0] == "jump"]; sw = [w for e in E for w in e["wins"] if w[0] == "stay"]
        nj = sum(e["n_fired"] for e in E); ab = sum(e["aborts"] for e in E); ar = sum(e["arrivals"] for e in E)
        cl = [c for e in E for c in e["closures"]]; cens = sum(len(e["cens"]) for e in E)
        nw = len(jw) + len(sw) + cens
        P(f"{lv} | {sum(e['n_events'] for e in E)/att:.3f} | {nj/att:.3f} | {sum(e['n_supp'] for e in E)/att:.3f} | {sum(e['n_no_route'] for e in E)/len(E):.3f} | "
          f"{np.mean([e['cells'] for e in E]):.0f} | {np.mean(rl) if rl else float('nan'):.0f}/{np.median(rl) if rl else float('nan'):.0f} | "
          f"{ab/max(1,ab+ar):.3f} | {ar/max(1,ab+ar):.3f} | {np.mean([w[1] >= 1 for w in jw]) if jw else float('nan'):.3f} | {np.mean([w[1] >= 1 for w in sw]) if sw else float('nan'):.3f} | "
          f"{len(cl)/len(E):.2f} | {sum(c[1] for c in cl)/len(E):.1f} | {sum(e['reprobe'] for e in E)/len(E):.2f} | {cens/max(1,nw):.3f}")
P("\n### Table 7: learned scalar f, J/S EMAs (final, per seed), counters per phase")
for n in ("R1", "R2", "R3"):
    if n not in A: continue
    for s in (0, 1, 2):
        sm = json.load(open(f"log_{n}_s{s}_sum.json"))
        P(n, "seed", s, "f=%.3f J=%.2f S=%.2f nJ=%d nS=%d" % (sm["f"], sm["J"] or -1, sm["S"] or -1, sm["nJ"], sm["nS"]), json.dumps(sm["cnt"]))
P("\n### Table 8: eval triggers: fired per attempt on L8-10 (matching of R3 to R1) and across L1-6 (events per 100 steps)")
for n in ("R1", "R2", "R3"):
    if n not in A: continue
    for lab, L in (("L1-6", [1, 2, 3, 4, 5, 6]), ("L7", [7]), ("L8-10", [8, 9, 10])):
        E = [j["ev"] for j in sel(n, L) if "ev" in j]
        P(n, lab, "fired/attempt %.3f; events per 100 steps %.3f; mean steps %.0f" % (sum(e["n_fired"] for e in E) / sum(e["attempts"] for e in E),
          100 * sum(e["n_events"] for e in E) / sum(e["steps"] for e in E), np.mean([e["steps"] for e in E])))

rng = np.random.default_rng(0)
def boot(a, b, L):
    ya = np.array([j["succ"] for j in sel(a, L)], float); yb = np.array([j["succ"] for j in sel(b, L)], float)
    ds = [rng.choice(ya, len(ya)).mean() - rng.choice(yb, len(yb)).mean() for _ in range(2000)]
    return ya.mean() - yb.mean(), np.percentile(ds, [2.5, 97.5])
P("\n### Table 9: differences on L8-10 pooled (flight bootstrap 95% CI; flights treated as independent, optimistic)")
for a, b in (("R1", "B1"), ("R1", "R3"), ("R1", "R2"), ("R2", "B1"), ("R3", "B1")):
    if a in A and b in A:
        dd, ci = boot(a, b, [8, 9, 10]); P(f"{a}-{b}: {dd:+.3f} CI [{ci[0]:+.3f},{ci[1]:+.3f}]")
        P("   per-seed:", [round(m(sel(a, [8, 9, 10], s), "succ") - m(sel(b, [8, 9, 10], s), "succ"), 3) for s in (0, 1, 2)])

P("\n### Decision rules")
if all(k in A for k in ("B1", "R1", "R2", "R3")):
    f = lambda n, L, k="succ": m(sel(n, L), k)
    H = [8, 9, 10]
    d_b1 = f("R1", H) - f("B1", H); d_r3 = f("R1", H) - f("R3", H); d_r2 = f("R1", H) - f("R2", H)
    sg = all((m(sel("R1", H, s), "succ") - m(sel("B1", H, s), "succ")) > 0 for s in (0, 1, 2))
    E = [j["ev"] for j in sel("R1") if "ev" in j]
    ab = sum(e["aborts"] for e in E); ar = sum(e["arrivals"] for e in E); abr = ab / max(1, ab + ar)
    fa = f("R1", H, "first")
    P(f"MAIN-B1 L8-10 = {d_b1:+.3f}; same sign 3/3 seeds = {sg}; first-attempt L8-10 = {fa:.3f}; MAIN-R3 = {d_r3:+.3f}; MAIN-R2 = {d_r2:+.3f}; abort rate (eval, c2 jumps) = {abr:.4f}")
    sup = d_b1 >= 0.08 and sg and fa >= 0.18 and d_r3 >= 0.04
    ref = d_b1 < 0.03 or abr > 0.10
    P("H_C2:", "SUPPORTED" if sup else ("REFUTED" if ref else "INCONCLUSIVE"))
    P("CLOSURE JUSTIFIED (MAIN-R2 >= 0.03):", "SUPPORTED" if d_r2 >= 0.03 else ("REFUTED (not supported; |diff|<=0.02 -> simpler R2)" if d_r2 < 0.03 else "INCONCLUSIVE"))
    P("Stall detection matters (MAIN-R3 >= 0.04):", "SUPPORTED" if d_r3 >= 0.04 else "REFUTED")
    P(f"Selection safety: overall R1 {f('R1', None):.3f} >= B1-0.01 = {f('B1', None) - 0.01:.3f}: {f('R1', None) >= f('B1', None) - 0.01}; coll/flight {f('R1', None, 'coll'):.2f} <= 4: {f('R1', None, 'coll') <= 4}; <=2.5: {f('R1', None, 'coll') <= 2.5}")
    P(f"Point predictions: L8 first-attempt {f('R1', [8], 'first'):.3f} >= .40: {f('R1', [8], 'first') >= .40}; L9 first {f('R1', [9], 'first'):.3f} >= .15: {f('R1', [9], 'first') >= .15}; L10 {f('R1', [10]):.3f} >= .10: {f('R1', [10]) >= .10}; L8-10 pooled {f('R1', H):.3f} >= .41: {f('R1', H) >= .41}")
    P(f"Stop bar: overall {f('R1', None):.3f} >= .88 and L10 {f('R1', [10]):.3f} >= .65: {f('R1', None) >= .88 and f('R1', [10]) >= .65}")
    P(f"L7 R1 {f('R1',[7]):.3f} vs B1 {f('B1',[7]):.3f} (failure mode iv)")
    P("Failure-mode (vi): suppressed vs fired window outcome means: " + "; ".join(
        f"{n}: J={np.mean([w[1] for j in sel(n) if 'ev' in j for w in j['ev']['wins'] if w[0]=='jump']):.2f} S={np.mean([w[1] for j in sel(n) if 'ev' in j for w in j['ev']['wins'] if w[0]=='stay']):.2f}" for n in ("R1", "R2", "R3")))
open("analysis_out.txt", "w").write("\n".join(out))

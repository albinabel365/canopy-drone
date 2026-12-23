import json, numpy as np, os
H = os.path.dirname(os.path.abspath(__file__))
out = []
fb = {}
for name, tag in [("A", "A"), ("B", "B"), ("C", "C")]:
    p = f"{H}/run{name}.json"
    if not os.path.exists(p):
        continue
    d = json.load(open(p))
    out.append(f"\n## Run {name}\n")
    out.append("| level | Success@3 mean | sd(seeds) | first-attempt | collisions/flight | attempts/flight |\n|---|---|---|---|---|---|")
    S = {}
    for r in d["runs"]:
        for lv, s in r["summary"].items():
            S.setdefault(lv, []).append(s)
    for lv in [str(i) for i in range(1, 11)] + ["all"]:
        ss = S[lv]
        g = lambda k: np.array([s.get(k, np.nan) for s in ss])
        out.append(f"| {lv} | {g('success').mean():.3f} | {g('success').std(ddof=1):.3f} | {np.nanmean(g('first_attempt_success')):.3f} | {g('collisions').mean():.2f} | {g('attempts').mean():.2f} |")
    out.append("\ntimings train/eval sec per seed: " + str([(round(r['train_sec']), round(r['eval_sec'])) for r in d["runs"]]))
    out.append("\nDiagnostics per seed:")
    for r in d["runs"]:
        L = json.load(open(f"{H}/logs/{tag}_s{r['seed']}.json"))
        out.append(f"- seed {r['seed']}: D_valid_step={L['D_valid_step']} (row-steps), K_changes={L['K_changes']}, odo_mismatch={L['odo_mismatch_rate']}, "
                   f"checked={L['odo_checked']}, AUC_final={L['auc_final']}, c0={L['c0']:.3f}, c1={L['c1']:.3f}, mean_graph train/eval={L['mean_graph_size']['train']:.0f}/{L['mean_graph_size']['eval']:.0f}, "
                   f"travel_frac train/eval={L['travel_frac']['train']:.3f}/{L['travel_frac']['eval']:.3f}")
    # L10 failure breakdown (align flight_log with records, both in completion order)
    cnt = {}
    for r in d["runs"]:
        L = json.load(open(f"{H}/logs/{tag}_s{r['seed']}.json"))
        fl = L["flight_log"]; rec = r["records"]
        if len(fl) != len(rec):
            out.append(f"- WARNING seed {r['seed']}: flight_log {len(fl)} vs records {len(rec)} (log dump may be truncated)")
        for f_, rc in zip(fl, rec):
            if rc["level"] == 10 and (f_ == "success") == rc["success"]:
                cnt[f_] = cnt.get(f_, 0) + 1
    out.append(f"\nL10 flight outcomes (all seeds pooled): {cnt}")
print("\n".join(out))

"""Pre-registered analysis of the final evaluation: hierarchical bootstrap + criteria C1-C5 + figures."""
import glob, json, os, re
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
FIN = os.path.join(ROOT, "results", "final")
DIA = os.path.join(ROOT, "diagrams")
B = 10_000
rng = np.random.default_rng(2027)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"candidate": "#257de0", "ppo300k": "#f47230", "ppo3m": "#00b894", "random": "#9c9c9c", "oracle": "#191919"}
LABEL = {"candidate": "AI-invented learner (300k)", "ppo300k": "PPO (300k)", "ppo3m": "PPO, 10× experience (3M)",
         "random": "Random", "oracle": "Oracle (knows the map)"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2})


def load():
    data = defaultdict(dict)
    for f in glob.glob(os.path.join(FIN, "*_s*.json")):
        m = re.match(r"(.+)_s(\d+)\.json", os.path.basename(f))
        data[m.group(1)][int(m.group(2))] = json.load(open(f))
    return data


def table(recs):
    """canopy-level arrays: dict level -> (n_canopies, 8) arrays of success / collisions / attempts."""
    by = defaultdict(lambda: defaultdict(list))
    for r in recs:
        by[r["level"]][r["kind"]].append(r)
    out = {}
    for lv, cans in by.items():
        keys = sorted(cans)
        out[lv] = dict(keys=keys,
                       succ=np.array([np.mean([r["success"] for r in cans[k]]) for k in keys]),
                       coll=np.array([np.mean([r["collisions"] for r in cans[k]]) for k in keys]),
                       att=np.array([np.mean([r["attempts"] for r in cans[k]]) for k in keys]),
                       first=np.array([np.mean([r["success"] and r["attempts"] == 1 for r in cans[k]]) for k in keys]),
                       clean=np.array([np.mean([r["success"] and r["attempts"] == 1 and r["collisions"] == 0 for r in cans[k]]) for k in keys]))
    return out


def boot(tabs_by_seed, metric, levels, other=None):
    """Hierarchical bootstrap (vectorised): resample wirings, then canopies within each level, independently per
    resampled wiring slot; equal weight per level. If `other` is given, the same canopy draws are used for both
    methods (paired difference on identical canopies and wirings)."""
    seeds = sorted(tabs_by_seed)
    S = len(seeds)
    pt = []
    for s in seeds:
        v = np.mean([tabs_by_seed[s][l][metric].mean() for l in levels])
        if other is not None:
            v -= np.mean([other[s][l][metric].mean() for l in levels])
        pt.append(v)
    G = np.zeros((S, B, S))                       # G[seed, rep, slot]: bootstrap mean for that seed in that slot
    for si, s in enumerate(seeds):
        acc = np.zeros((B, S))
        for l in levels:
            a = tabs_by_seed[s][l][metric]
            idx = rng.integers(0, len(a), (B, S, len(a)))
            v = a[idx].mean(-1)
            if other is not None:
                v = v - other[s][l][metric][idx].mean(-1)
            acc += v
        G[si] = acc / len(levels)
    pick = rng.integers(0, S, (B, S))
    reps = G[pick, np.arange(B)[:, None], np.arange(S)[None, :]].mean(1)
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return dict(est=float(np.mean(pt)), lo=float(lo), hi=float(hi))


def main():
    data = load()
    methods = [m for m in ["candidate", "ppo300k", "ppo3m", "random", "oracle"] if m in data] + \
              sorted(m for m in data if m.startswith("ablation"))
    L = list(range(1, 11))
    tabs = {split: {m: {s: table(data[m][s][split]) for s in data[m]} for m in methods} for split in ["test", "ood"]}
    S = dict(methods={}, criteria={}, per_wiring={})
    for m in methods:
        S["methods"][m] = {}
        for split in ["test", "ood"]:
            t = tabs[split][m]
            S["methods"][m][split] = dict(
                success=boot(t, "succ", L), success_L10=boot(t, "succ", [10]),
                collisions=boot(t, "coll", L), attempts=boot(t, "att", L),
                first=boot(t, "first", L), clean=boot(t, "clean", L),
                per_level={l: float(np.mean([t[s][l]["succ"].mean() for s in t])) for l in L},
                per_level_coll={l: float(np.mean([t[s][l]["coll"].mean() for s in t])) for l in L},
                eval_steps=float(np.mean([sum(r["steps"] for r in data[m][s][split]) for s in data[m]])),
                train_steps=float(np.mean([data[m][s].get("train_steps", 0) for s in data[m]])),
                per_wiring={int(s): float(np.mean([t[s][l]["succ"].mean() for l in L])) for s in t})
        print(m, "test", round(S["methods"][m]["test"]["success"]["est"], 3), "ood", round(S["methods"][m]["ood"]["success"]["est"], 3))
    if "candidate" in methods:
        c = S["methods"]["candidate"]
        T, O = tabs["test"], tabs["ood"]
        gap = np.array([np.mean([T["candidate"][s][l]["succ"].mean() for l in L]) - np.mean([O["candidate"][s][l]["succ"].mean() for l in L]) for s in T["candidate"]])
        d300 = boot(T["candidate"], "succ", L, T["ppo300k"]) if "ppo300k" in T else None
        d3m = boot(T["candidate"], "succ", L, T["ppo3m"]) if "ppo3m" in T else None
        dcol = boot(T["candidate"], "coll", L, T["ppo300k"]) if "ppo300k" in T else None
        pw = {s: float(np.mean([T["candidate"][s][l]["succ"].mean() for l in L])) for s in T["candidate"]}
        S["per_wiring"] = pw
        S["diffs"] = dict(vs_ppo300k=d300, vs_ppo3m=d3m, coll_vs_ppo300k=dcol, test_minus_ood=float(gap.mean()))
        S["criteria"] = {
            "C1 test >= 0.85 overall and >= 0.60 at L10": bool(c["test"]["success"]["est"] >= 0.85 and c["test"]["success_L10"]["est"] >= 0.60),
            "C2 OOD >= 0.75 and test-OOD <= 0.10": bool(c["ood"]["success"]["est"] >= 0.75 and gap.mean() <= 0.10),
            "C3 > PPO-300k (CI>0) and vs PPO-3M CI lo > -0.02": bool(d300 and d3m and d300["lo"] > 0 and d3m["lo"] > -0.02),
            "C4 collisions vs PPO-300k CI hi < +1.0": bool(dcol and dcol["hi"] < 1.0),
            "C5 every wiring >= 0.75": bool(min(pw.values()) >= 0.75),
        }
        for k, v in S["criteria"].items():
            print(("PASS " if v else "FAIL ") + k)
        print("diffs", json.dumps(S["diffs"], indent=1))
        print("per wiring", pw)
    json.dump(S, open(os.path.join(FIN, "summary.json"), "w"), indent=1)
    figures(data, S, methods, L)


def figures(data, S, methods, L):
    main_m = [m for m in ["oracle", "candidate", "ppo3m", "ppo300k", "random"] if m in methods]
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
    for ax, split, title in [(axs[0], "test", "Unseen canopies, fresh wirings (test)"),
                             (axs[1], "ood", "A forest species it has never seen (OOD)")]:
        for m in main_m:
            y = [100 * S["methods"][m][split]["per_level"][l] for l in L]
            ax.plot(L, y, color=COL[m], lw=2.4 if m == "candidate" else 1.8, ls="--" if m == "oracle" else "-",
                    marker="o", ms=5)
            ax.text(10.2, y[-1], LABEL[m] if split == "ood" else "", color=INK, fontsize=9, va="center")
        ax.set_xticks(L); ax.set_xlabel("level"); ax.set_title(title, color=INK)
        ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.set_xlim(0.7, 12.8)
    axs[0].set_ylabel("flights reaching the goal within 3 attempts (%)")
    fig.suptitle("Success by level (mean of 5 freshly wired drones)", color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(DIA, "cn_08_success_by_level.png"), dpi=150); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    bars = [m for m in ["candidate", "ppo3m", "ppo300k", "random"] if m in methods]
    for ax, key, title in [(axs[0], "collisions", "Collisions per flight (test, all levels)"),
                           (axs[1], "attempts", "Attempts used per flight (1 = no retry)")]:
        for i, m in enumerate(bars):
            v = S["methods"][m]["test"][key]
            ax.bar(i, v["est"], color=COL[m], width=0.62)
            ax.errorbar(i, v["est"], yerr=[[v["est"] - v["lo"]], [v["hi"] - v["est"]]], color=INK, capsize=4)
            ax.text(i, v["hi"], f"{v['est']:.1f}" if key == "collisions" else f"{v['est']:.2f}", ha="center", va="bottom", color=INK)
        ax.set_xticks(range(len(bars))); ax.set_xticklabels([LABEL[m].replace(" (", "\n(") for m in bars], fontsize=9)
        ax.set_title(title, color=INK); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(os.path.join(DIA, "cn_09_collisions_attempts.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.8))
    for m in [x for x in ["candidate", "ppo3m", "ppo300k"] if x in methods]:
        pts = []
        for s, d in data[m].items():
            for r in d.get("curve", []):
                pts.append((r["step"], r["success"]))
        if not pts:
            continue
        pts.sort(); st = np.array([p[0] for p in pts]); sc = np.array([p[1] for p in pts], float)
        edges = np.unique(np.r_[np.geomspace(5e3, st.max(), 40)])
        mid, val = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            k = (st >= a) & (st < b)
            if k.sum() > 20:
                mid.append(np.sqrt(a * b)); val.append(100 * sc[k].mean())
        ax.plot(mid, val, color=COL[m], lw=2.2, label=LABEL[m])
    ax.axvline(3e5, color=INK2, ls=":", lw=1); ax.text(3.1e5, 3, "300k budget", color=INK2, fontsize=9)
    ax.set_xscale("log"); ax.set_xlabel("training experience (drone-steps, log scale)")
    ax.set_ylabel("training flights succeeding (%)"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("Learning speed: success of training flights (all levels mixed) as experience accumulates", color=INK)
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(os.path.join(DIA, "cn_10_learning_curves.png"), dpi=150); plt.close(fig)

    abl = [m for m in methods if m.startswith("ablation")]
    if abl:
        fig, ax = plt.subplots(figsize=(11, 4.6))
        order = ["candidate"] + abl
        for i, m in enumerate(order):
            for j, (split, hatch) in enumerate([("test", None), ("ood", "//")]):
                v = S["methods"][m][split]["success"]
                ax.bar(i + (j - 0.5) * 0.36, 100 * v["est"], width=0.34, color=COL["candidate"] if m == "candidate" else "#9c9c9c",
                       hatch=hatch, edgecolor="white")
                ax.text(i + (j - 0.5) * 0.36, 100 * v["est"] + 1, f"{100 * v['est']:.0f}", ha="center", fontsize=9, color=INK)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(["full learner"] + [m.replace("ablation_", "without\n").replace("_", " ") for m in abl], fontsize=9)
        ax.set_ylabel("Success@3 (%)  · solid = test, hatched = OOD"); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
        ax.set_title("What each part is worth: switch one component off, retrain, re-test", color=INK)
        fig.tight_layout(); fig.savefig(os.path.join(DIA, "cn_11_ablations.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()

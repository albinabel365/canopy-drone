"""Result figures from results/final (summary.json + raw curves). Replaces analysis.figures layouts."""
import glob, json, os, re
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIN = os.path.join(ROOT, "results", "final"); DIA = os.path.join(ROOT, "diagrams")
S = json.load(open(os.path.join(FIN, "summary.json")))
AD = json.load(open(os.path.join(FIN, "ablation_diffs.json")))
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"candidate": "#257de0", "ppo300k": "#f47230", "ppo3m": "#00b894", "random": "#9c9c9c", "oracle": "#191919"}
LABEL = {"candidate": "AI-invented learner (300k steps)", "ppo300k": "PPO (300k steps)", "ppo3m": "PPO, 10× experience (3M steps)",
         "random": "Random buttons", "oracle": "Oracle (knows the map)"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
L = list(range(1, 11))
M = S["methods"]


def success_by_level():
    order = ["oracle", "candidate", "ppo3m", "ppo300k", "random"]
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.6), sharey=True)
    for ax, split, title in [(axs[0], "test", "Unseen canopies, fresh wirings (test)"),
                             (axs[1], "ood", "A forest species no agent ever saw (OOD)")]:
        for m in order:
            y = [100 * M[m][split]["per_level"][str(l)] for l in L]
            ax.plot(L, y, color=COL[m], lw=2.6 if m == "candidate" else 1.8, ls="--" if m == "oracle" else "-",
                    marker="o", ms=5, label=LABEL[m])
        ax.set_xticks(L); ax.set_xlabel("level"); ax.set_title(title, color=INK)
        ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    axs[0].set_ylabel("flights reaching the goal within 3 attempts (%)")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, frameon=False, fontsize=10)
    fig.suptitle("Success by level, mean of 5 freshly wired drones (sealed test, run once)", color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(os.path.join(DIA, "cn_08_success_by_level.png"), dpi=150); plt.close(fig)


def learning_curves():
    curves = defaultdict(list)
    for f in glob.glob(os.path.join(FIN, "*_s*.json")):
        m = re.match(r"(.+)_s(\d+)\.json", os.path.basename(f)).group(1)
        if m in ("candidate", "ppo300k", "ppo3m"):
            curves[m] += [(r["step"], r["level"], r["success"]) for r in json.load(open(f))["curve"]]
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    for ax, (lo, hi) in zip(axs, [(1, 4), (5, 7)]):
        for m in ["candidate", "ppo3m", "ppo300k"]:
            pts = np.array([(s, ok) for s, lv, ok in curves[m] if lo <= lv <= hi], float)
            if len(pts) == 0:
                continue
            edges = np.geomspace(1e4, pts[:, 0].max() + 1, 22)
            x, y = [], []
            for a, b in zip(edges[:-1], edges[1:]):
                k = (pts[:, 0] >= a) & (pts[:, 0] < b)
                if k.sum() >= 15:
                    x.append(np.sqrt(a * b)); y.append(100 * pts[k, 1].mean())
            ax.plot(x, y, color=COL[m], lw=2.4 if m == "candidate" else 1.8, marker="o", ms=3, label=LABEL[m])
        ax.axvline(3e5, color=INK2, ls=":", lw=1); ax.text(3.2e5, 4, "300k", color=INK2, fontsize=9)
        ax.set_xscale("log"); ax.set_xlabel("practice so far (drone-steps, log scale)")
        ax.set_title(f"Training flights at levels {lo}–{hi}", color=INK)
        ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    axs[0].set_ylabel("training flights succeeding (%)")
    axs[0].legend(frameon=False, loc="center left", fontsize=10)
    fig.suptitle("How fast each learner gets good (5 wirings pooled; windows with ≥ 15 flights)", color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(DIA, "cn_10_learning_curves.png"), dpi=150); plt.close(fig)


def ablations():
    arms = [("ablation_no_retry_resumption", "no retry resumption"), ("ablation_no_occupancy_bonus", "no learned 'eyes' bonus"),
            ("ablation_shuffled_depth", "placebo eyes (another drone's camera)")]
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.4), sharex=True)
    for ax, split, title in [(axs[0], "test", "Unseen canopies (test)"), (axs[1], "ood", "Secret forest species (OOD)")]:
        for i, (m, lab) in enumerate(arms):
            for j, (band, mk, colr) in enumerate([("all", "o", INK), ("L8-10", "D", COL["candidate"])]):
                d = AD[f"{split}|{m}|{band}"]
                y = i + (j - 0.5) * 0.28
                ax.errorbar(100 * d["est"], y, xerr=[[100 * (d["est"] - d["lo"])], [100 * (d["hi"] - d["est"])]],
                            fmt=mk, color=colr, ms=7, capsize=3, lw=1.6, label=(["all levels", "levels 8–10"][j] if i == 0 else None))
        ax.axvline(0, color=INK2, lw=1)
        ax.set_yticks(range(len(arms))); ax.set_yticklabels([a[1] for a in arms] if split == "test" else [""] * 3)
        ax.invert_yaxis(); ax.set_title(title, color=INK)
        ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    axs[0].legend(frameon=False, loc="lower right")
    fig.supxlabel("points of success the component adds (full learner minus ablation), with 95% CI", color=INK, fontsize=11)
    fig.suptitle("What each part is worth: switch one component off, retrain from scratch, sit the same sealed exam", color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(DIA, "cn_11_ablations.png"), dpi=150); plt.close(fig)


def scorecard():
    c = M["candidate"]; d = S["diffs"]
    rows = [
        ("C1 Competence", "≥ 85% overall and ≥ 60% at level 10",
         f"{100 * c['test']['success']['est']:.1f}% overall; level 10 {100 * c['test']['success_L10']['est']:.1f}%", False),
        ("C2 Generalisation", "secret species ≥ 75%, drop ≤ 10 points",
         f"{100 * c['ood']['success']['est']:.1f}%; drop {100 * d['test_minus_ood']:.1f} points", True),
        ("C3 Quick learning", "beats PPO-300k; matches PPO-3M",
         f"+{100 * d['vs_ppo300k']['est']:.0f} pts vs 300k; +{100 * d['vs_ppo3m']['est']:.1f} pts vs 3M", True),
        ("C4 Care", "collisions ≤ PPO-300k (CI high < +1)",
         f"{c['test']['collisions']['est']:.1f} vs {M['ppo300k']['test']['collisions']['est']:.1f} per flight", True),
        ("C5 Any body", "each of 5 random wirings ≥ 75%",
         f"{100 * min(S['per_wiring'].values()):.1f}% to {100 * max(S['per_wiring'].values()):.1f}%", True),
        ("C6 It learns", "independent code audit passes", "no hand-coded directions found", True),
    ]
    fig, ax = plt.subplots(figsize=(13, 5.4)); ax.axis("off"); ax.set_xlim(0, 13); ax.set_ylim(0, 7)
    ax.text(0.1, 6.6, "Pre-registered criteria (written before the AI lab started)", fontsize=14, color=INK)
    for i, (name, bar, got, ok) in enumerate(rows):
        y = 5.6 - i * 0.92
        col = "#0f8a3c" if ok else "#d03b3b"
        ax.add_patch(FancyBboxPatch((0.1, y - 0.32), 12.8, 0.7, boxstyle="round,pad=0.02,rounding_size=0.1",
                                    fc="#f6f6f6", ec="none"))
        ax.text(0.35, y, "✔ PASS" if ok else "✘ FAIL", color=col, fontsize=12, weight="bold", va="center")
        ax.text(1.9, y, name, color=INK, fontsize=12, va="center", weight="bold")
        ax.text(4.6, y, bar, color=INK2, fontsize=10.5, va="center")
        ax.text(8.6, y, got, color=INK, fontsize=10.5, va="center")
    fig.savefig(os.path.join(DIA, "cn_12_scorecard.png"), dpi=150, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    for f in (success_by_level, learning_curves, ablations, scorecard):
        f(); print("done", f.__name__)

import os, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
INK, INK2, GRID, BLUE, GREY = "#191919", "#666666", "#e6e6e6", "#257de0", "#b5b5b5"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
# validation (dev wirings 0,1,2, 300k): (round, label, overall, L8-10 pooled) from workspace/r*/ lab notebooks
arms = [(1, "world model + memory", .745, .202), (1, "per-action DQN", .694, .097), (1, "shared DQN", .639, .032),
        (1, "experience graph", .468, .001),
        (2, "collision-price fix", .743, .194), (2, "+ vision progress", .728, .163), (2, "+ coarse novelty", .710, .143),
        (2, "+ retry resumption", .785, .332),
        (3, "+ occupancy bonus", .799, .383), (3, "+ in-attempt jumps", .787, .332), (3, "+ occupancy marks", .773, .282),
        (3, "marks, shuffled eyes", .781, .310)]
fig, axs = plt.subplots(1, 2, figsize=(14, 5.4))
for ax, j, title, refs in [(axs[0], 2, "All levels", [(0.192, "PPO 300k"), (0.596, "PPO 3M (10×)"), (0.88, "pre-registered bar")]),
                           (axs[1], 3, "Hardest levels 8–10", [(0.0, "PPO 300k and PPO 3M (10×): both ≈ 0")])]:
    for r in (1, 2, 3):
        rr = [a for a in arms if a[0] == r]; best = max(rr, key=lambda a: a[j])
        for k, a in enumerate(sorted(rr, key=lambda a: a[j])):
            x = r + (k - 1.5) * 0.09
            ax.scatter(x, 100 * a[j], s=70 if a is best else 40, color=BLUE if a is best else GREY, zorder=3,
                       edgecolor="white", linewidth=1.5)
        ax.text(r + 0.14, 100 * best[j] + (3.2 if j == 2 else 1.8), best[1], fontsize=9, color=INK, va="bottom", ha="center")
    for y, lab in refs:
        ax.axhline(100 * y, color=INK2, ls=":", lw=1)
        ax.text(0.55, 100 * y + 1.2, lab, fontsize=9, color=INK2)
    ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["round 1", "round 2", "round 3"]); ax.set_xlim(0.5, 4.1)
    ax.set_ylabel("validation success within 3 attempts (%)"); ax.set_title(title, color=INK)
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
axs[0].set_ylim(0, 100); axs[1].set_ylim(-2, 50)
fig.suptitle("Every experiment the AI team ran (grey) and the best of each round (blue), 300k steps", color=INK)
fig.tight_layout(); fig.savefig("diagrams/cn_07_rounds.png", dpi=150)

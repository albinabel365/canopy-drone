"""Render the finale: front view (x-z) of 252 drones spelling HAPPY NEW YEAR 2027 + an animated GIF."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F = os.path.join(ROOT, "results", "finale")
z = np.load(os.path.join(F, "trace.npz"))
trace, goal, start = z["trace"].astype(float), z["goal"], z["start"]
shape = tuple(z["shape"]); core = np.unpackbits(z["core"])[: np.prod(shape)].reshape(shape).astype(bool)
z_top = int(z["z_top"])
summ = json.load(open(os.path.join(F, "summary.json")))
final = trace[-1]
ok = (final == goal).all(1)
NAVY, GOLD, LEAF, GREY = "#0d1b2a", "#ffcf4a", "#2e7d32", "#7d8792"

dens = core[:, :, : z_top + 1].mean(1).T            # (z, x) leaf density, side projection
X, Z = shape[0], shape[2]


def base(ax):
    ax.set_facecolor(NAVY)
    ax.imshow(np.ma.masked_where(dens == 0, dens), origin="lower", cmap="Greens", vmin=0, vmax=0.9, alpha=0.85,
              extent=(-0.5, X - 0.5, -0.5, z_top + 0.5), aspect="auto")
    ax.set_xlim(-1, X); ax.set_ylim(-1, Z - 2); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


fig, ax = plt.subplots(figsize=(14, 7.6), facecolor=NAVY)
base(ax)
ax.scatter(final[ok, 0], final[ok, 2], s=46, color=GOLD, edgecolor="white", linewidth=0.4, zorder=3)
ax.scatter(final[~ok, 0], final[~ok, 2], s=22, color=GREY, zorder=3)
ax.text(X / 2, -3.2, f"{ok.sum()} of {len(ok)} drones reached their pixel  ·  grey = still searching when its 3 attempts ran out  ·  "
        "one freshly wired brain, 300k training steps, a forest species it had never seen",
        color="white", ha="center", fontsize=10)
ax.text(1, z_top + 1.5, "canopy (side view)", color="#9ccc9c", fontsize=9)
fig.savefig(os.path.join(ROOT, "diagrams", "cn_13_finale.png"), dpi=150, facecolor=NAVY, bbox_inches="tight")
plt.close(fig)

T = len(trace)
frames = list(np.unique(np.r_[np.linspace(0, min(T - 1, 400), 70), np.linspace(min(T - 1, 400), T - 1, 30)].astype(int)))
frames += [T - 1] * 15
fig, ax = plt.subplots(figsize=(10, 5.6), facecolor=NAVY)
base(ax)
sc = ax.scatter(trace[0, :, 0], trace[0, :, 2], s=16, color=GOLD, zorder=3)
title = ax.text(1, Z - 4, "", color="white", fontsize=11)


def upd(f):
    p = trace[f]
    sc.set_offsets(np.c_[p[:, 0], p[:, 2]])
    done = (p == goal).all(1)
    sc.set_color(np.where(done[:, None], np.array([[1, 0.81, 0.29, 1]]), np.array([[0.75, 0.8, 0.85, 0.9]])))
    title.set_text(f"step {f}   ·   {done.sum()} / {len(p)} home")
    return sc, title


anim = FuncAnimation(fig, upd, frames=frames, blit=False)
anim.save(os.path.join(ROOT, "diagrams", "cn_14_finale.gif"), writer=PillowWriter(fps=12), savefig_kwargs={"facecolor": NAVY})
print(summ, "gif frames", len(frames))

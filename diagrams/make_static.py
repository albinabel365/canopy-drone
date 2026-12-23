"""Static diagrams that do not depend on results (canopy renders, senses, wiring, ladder, team)."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from harness.run import get_canopy, fixed_list
from harness.canopy import PAD, Z_BASE, LAYER_GAP
from harness.env import DroneBatch, Wiring
OUT = os.path.join(ROOT, "diagrams")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, VIOLET, RED, GREEN = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647", "#008a17"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def path_of(can, s, g):
    d = can.bfs_from(g)
    p = np.array(s); pts = [p.copy()]
    MOV = np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]])
    while d[tuple(p)] > 0:
        for m in MOV:
            q = p + m
            if (q >= 0).all() and (q < d.shape).all() and 0 <= d[tuple(q)] < d[tuple(p)]:
                p = q; break
        pts.append(p.copy())
    return np.array(pts)


def canopy_render():
    fig = plt.figure(figsize=(15, 6.2))
    for k, lv in enumerate([2, 6, 10]):
        _, cs, fs = fixed_list("val", 20, [lv])[3]
        can, fl = get_canopy("val", lv, cs, fs)
        core = can.core[:, :, : can.z_top + 6].copy()
        cut = core.copy(); cut[:, 14:, :] = False          # cut-away: show the back half only
        leaf = np.zeros_like(cut)
        for j in range(can.n_layers):
            leaf[:, :, Z_BASE + LAYER_GAP * j] = True
        leaf &= cut
        twig = cut & ~leaf
        cut[:, :, can.z_top + 6 - 1:] = False
        colors = np.empty(cut.shape, dtype=object)
        greens = ["#2e7d32", "#43a047", "#66bb6a", "#388e3c"]
        for z in range(cut.shape[2]):
            colors[:, :, z] = greens[(z // 3) % 4]
        colors[twig] = "#8d6e63"
        ax = fig.add_subplot(1, 3, k + 1, projection="3d")
        ax.voxels(cut, facecolors=colors, edgecolor=(0, 0, 0, 0.08), linewidth=0.2)
        i = int(np.argmax(fl["oracle"]))
        pts = path_of(can, fl["start"][i], fl["goal"][i]) + 0.5
        ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=RED, lw=2.2, zorder=10)
        ax.scatter(*pts[0], color=INK, s=40); ax.scatter(*pts[-1], color="#f2a600", marker="*", s=220, edgecolor=INK)
        ax.set_box_aspect((24, 24, max(18, can.z_top + 6)))
        ax.view_init(elev=14, azim=-62)
        ax.set_axis_off()
        ax.set_title(f"Level {lv}: {can.n_layers} leaf layers\nshortest route {fl['oracle'][i]} moves", color=INK, fontsize=12)
    fig.suptitle("Three canopies, cut open. Red: the shortest route from the floor (dot) to the goal (star).", color=INK, fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "cn_02_canopies.png"), dpi=150)
    plt.close(fig)


def senses():
    lv = 6; _, cs, fs = fixed_list("val", 20, [lv])[1]
    can, fl = get_canopy("val", lv, cs, fs)
    flights = dict(start=fl["start"].copy(), goal=fl["goal"], oracle=fl["oracle"], needs_descent=fl["needs_descent"])
    pts = path_of(can, fl["start"][0], fl["goal"][0])
    flights["start"][0] = pts[len(pts) // 3]                 # put drone 0 inside the canopy
    w = Wiring(0)
    w.T_cam = np.eye(3, dtype=np.int64); w.T_cmp = np.eye(3, dtype=np.int64)   # identity, for a readable picture
    from harness.env import CAM_OFFS
    w.cam_world = CAM_OFFS
    env = DroneBatch(w, 1, 8, lambda s, c=[0]: (c.append(1) or (can, flights)) if len(c) < 2 else None, None)
    obs = env.observe()[0]
    depth = obs[:150].reshape(6, 5, 5)
    names = ["east (+x)", "west (−x)", "north (+y)", "south (−y)", "up (+z)", "down (−z)"]
    layout = {4: (0, 1), 2: (1, 0), 0: (1, 1), 3: (1, 2), 1: (1, 3), 5: (2, 1)}
    fig = plt.figure(figsize=(13, 6.4))
    for f, (r, c) in layout.items():
        ax = fig.add_axes([0.03 + c * 0.135, 0.66 - r * 0.29, 0.12, 0.25])
        ax.imshow(depth[f] * 8, cmap="Greys_r", vmin=0, vmax=8)
        for (i, j), v in np.ndenumerate(depth[f] * 8):
            ax.text(j, i, "·" if v >= 8 else f"{v:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if v < 4 else INK)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(names[f], fontsize=9, color=INK2)
    fig.text(0.03, 0.95, "1. Depth camera: 6 faces × 25 rays, range 8 (number = voxels to the nearest leaf, · = nothing)",
             fontsize=12, color=INK)
    ax = fig.add_axes([0.62, 0.40, 0.17, 0.42]); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color=INK2, lw=2))
    u = obs[150:153]
    ax.annotate("", xy=(u[0] * 0.9, u[2] * 0.9), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=3))
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2)
    ax.text(0, -1.45, f"2. Compass: direction to goal\n+ distance {obs[153] * 32:.0f} voxels", ha="center", fontsize=11, color=INK)
    ax = fig.add_axes([0.82, 0.48, 0.15, 0.3]); ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.15, 0.35), 0.7, 0.35, boxstyle="round,pad=0.05", color="#f2a600"))
    ax.text(0.5, 0.52, "BUMP", ha="center", va="center", fontsize=14, color=INK, weight="bold")
    ax.text(0.5, -0.02, "3. Bump sensor: 1 if the\nlast move hit something", ha="center", fontsize=11, color=INK)
    fig.text(0.62, 0.12, "That is all it gets: 155 numbers per step.\nNo map, no position, no 'up'.", fontsize=13, color=INK)
    fig.savefig(os.path.join(OUT, "cn_03_senses.png"), dpi=150)
    plt.close(fig)


def wiring():
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.2))
    dirs = {"up": (0, 1), "down": (0, -1), "left": (-1, 0), "right": (1, 0), "forward": (0.6, 0.45), "back": (-0.6, -0.45)}
    w = Wiring(3)
    world_names = ["right", "left", "forward", "back", "up", "down"]  # MOVES order: +x,-x,+y,-y,+z,-z
    for ax, title, mapping in [(axs[0], "What an engineer would wire", world_names),
                               (axs[1], "What every drone in this study gets\n(re-shuffled for each new drone)",
                                [world_names[i] for i in w.act_perm])]:
        ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.5, 1.5); ax.set_aspect("equal"); ax.axis("off")
        ax.add_patch(plt.Circle((0, 0), 0.18, color=INK))
        for btn, name in enumerate(mapping):
            dx, dy = dirs[name]
            ax.annotate("", xy=(dx * 1.1, dy * 1.1), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.2))
            ax.text(dx * 1.32, dy * 1.32, f"button {btn}", ha="center", va="center", fontsize=10, color=INK,
                    bbox=dict(boxstyle="round", fc="white", ec=GRID))
        ax.set_title(title, color=INK, fontsize=12)
    fig.text(0.5, 0.02, "The camera and the compass are also mounted at a random rotation or mirror image. 48 × 48 × 720 ≈ 1.7 million possible bodies.",
             ha="center", fontsize=11, color=INK2)
    fig.savefig(os.path.join(OUT, "cn_04_wiring.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def ladder():
    st = json.load(open(os.path.join(ROOT, "results", "level_stats_val.json")))
    lv = np.arange(1, 11)
    vals = [[st[str(l)]["oracle_len"] for l in lv], [st[str(l)]["detour"] for l in lv],
            [100 * st[str(l)]["needs_descent"] for l in lv]]
    titles = ["Shortest route (moves)", "Detour: shortest route ÷ straight line", "Flights that MUST fly down (%)"]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, v, t in zip(axs, vals, titles):
        ax.bar(lv, v, color=BLUE, width=0.7)
        ax.set_xticks(lv); ax.set_xlabel("level"); ax.set_title(t, color=INK, fontsize=12)
        ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
        for x, y in [(1, v[0]), (10, v[-1])]:
            ax.text(x, y, f"{y:.1f}" if y < 10 else f"{y:.0f}", ha="center", va="bottom", fontsize=10, color=INK)
    fig.suptitle("The ten levels (validation canopies, 160 flights per level)", color=INK, fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "cn_05_ladder.png"), dpi=150)
    plt.close(fig)


def box(ax, x, y, w, h, text, fc, tc="white", fs=11):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec="none"))
    ax.text(x, y, text, ha="center", va="center", color=tc, fontsize=fs)


def arrow(ax, a, b, color=INK2, text=None, rad=0.0, side=0.12):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, color=color, lw=1.6,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((a[0] + b[0]) / 2 + side, (a[1] + b[1]) / 2, text, fontsize=9, color=color, va="center")


def team():
    fig, ax = plt.subplots(figsize=(13, 7.2)); ax.set_xlim(0, 13); ax.set_ylim(0, 7.4); ax.axis("off")
    box(ax, 6.5, 6.4, 4.6, 0.9, "Principal researcher  ·  Claude Opus 5.5\nmeta-thinks over ALL tracks (System 2)", VIOLET)
    for i, x in enumerate([2.2, 6.5, 10.8]):
        box(ax, x, 4.0, 3.4, 0.9, f"Collaborator {i + 1} · Sonnet 5.5\ndesigns + reflects (System 2)", BLUE)
        box(ax, x, 1.5, 3.4, 0.9, f"Worker {i + 1} · Sonnet 5.5\ncodes + runs (System 1)", AQUA)
        arrow(ax, (6.5 - 0.9 + i * 0.9, 5.93), (x - 0.35, 4.47), VIOLET, "directive" if i == 0 else None, side=-0.9)
        arrow(ax, (x + 0.35, 4.47), (6.5 - 0.6 + i * 0.6 + 0.3, 5.93), BLUE, "proposal" if i == 2 else None, side=0.15)
        arrow(ax, (x - 0.5, 3.53), (x - 0.5, 1.97), BLUE, "METHOD.md", side=-1.3)
        arrow(ax, (x + 0.5, 1.97), (x + 0.5, 3.53), AQUA, "RESULTS.md", side=0.1)
    box(ax, 6.5, 0.35, 8.6, 0.5, "Frozen test bench: canopies · random wiring · 300k-step budget · validation split only", "#efefef", INK, 10)
    ax.text(0.2, 7.15, "One round = researcher → collaborators → workers → collaborators → researcher.  Up to 3 rounds.",
            fontsize=12, color=INK)
    ax.text(12.9, 5.3, "The test set stays sealed\nuntil one candidate is chosen\nand passes an independent audit",
            fontsize=10, color=INK2, ha="right")
    fig.savefig(os.path.join(OUT, "cn_06_team.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    for f in [team] if len(sys.argv) > 1 else [ladder, wiring, team, senses, canopy_render]:
        f(); print("done", f.__name__)

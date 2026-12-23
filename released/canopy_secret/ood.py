"""SECRET out-of-distribution canopy generator ("a different species of forest").

Never shown to the research agents. Differences from the standard generator:
  * footprint 32 x 32 instead of 24 x 24
  * leaves are long narrow fronds (1-2 wide, 5-13 long) instead of round/oval leaves
  * ~30% of fronds are tilted: they climb one voxel along their length (sloped leaves)
  * leaf layers are irregularly spaced (gap of 2, 3 or 4 voxels instead of always 3)
  * twig walls run diagonally instead of along the axes
Difficulty knobs (layers, coverage, stagger, cups, partitions) follow the same level ladder.
"""
import numpy as np
from harness.canopy import Canopy, level_params, seed_from, START_Z, Z_BASE

OOD_FOOT = 32
OOD_SKY = 6


def _frond(foot, rng):
    X, Y = foot
    cx, cy = rng.uniform(0, X), rng.uniform(0, Y)
    L, W = rng.uniform(5, 13), rng.uniform(0.6, 1.2)
    th = rng.uniform(0, np.pi)
    xs, ys = np.meshgrid(np.arange(X) + 0.5, np.arange(Y) + 0.5, indexing="ij")
    dx, dy = xs - cx, ys - cy
    u = np.cos(th) * dx + np.sin(th) * dy
    v = -np.sin(th) * dx + np.cos(th) * dy
    return (np.abs(u) <= L / 2) & (np.abs(v) <= W), u


def build_ood(level, seed, foot=(OOD_FOOT, OOD_FOOT), sky=OOD_SKY):
    prm = level_params(level)
    X, Y = foot
    for attempt in range(80):
        rng = np.random.default_rng(seed_from("ood", seed, attempt))
        nL = prm["n_layers"]
        gaps = rng.choice([2, 3, 4], size=nL - 1)
        zs = [Z_BASE] + list(Z_BASE + np.cumsum(gaps))
        z_top = int(zs[-1])
        Z = z_top + sky + 2
        occ = np.zeros((X, Y, Z), dtype=bool)
        occ[:, :, z_top + sky:] = True
        prev_open = None
        for k, z in enumerate(zs):
            layer = np.zeros((X, Y), bool)
            tilt = np.zeros((X, Y), bool)
            guard = 0
            while layer.mean() < prm["coverage"] and guard < 6000:
                guard += 1
                m, u = _frond((X, Y), rng)
                if prev_open is not None and prm["stagger"] > 0 and rng.random() < prm["stagger"]:
                    if not (m & prev_open).any():
                        continue                      # prefer fronds that cap a gap below
                if k < nL - 1 and rng.random() < 0.3 and gaps[k] >= 3:
                    up = m & (u > 0)                  # sloped frond: far half one voxel higher
                    tilt |= up
                    layer |= m & ~up
                    layer |= up                       # still counts as cover for the layer
                else:
                    layer |= m
            flat = layer & ~tilt
            occ[:, :, z] |= flat
            if k < nL - 1:
                occ[:, :, z + 1] |= tilt
            else:
                occ[:, :, z] |= tilt
            prev_open = ~layer
        for k in range(nL - 1):
            z0, z1 = zs[k] + 1, zs[k + 1]             # slab between layer k and k+1
            for _ in range(prm["twigs"]):             # diagonal twig walls
                L = rng.integers(*prm["twig_len"])
                x0, y0 = rng.integers(0, X), rng.integers(0, Y)
                sx, sy = rng.choice([-1, 1]), rng.choice([-1, 1])
                for t in range(L):
                    x, y = x0 + sx * t, y0 + sy * t
                    if 0 <= x < X and 0 <= y < Y:
                        occ[x, y, z0:z1] = True
                        if 0 <= x + sx < X:
                            occ[x + sx, y, z0:z1] = True   # 4-connected so it really blocks
            for _ in range(prm["cups"]):
                w, h = rng.integers(3, 6), rng.integers(3, 6)
                x0, y0 = rng.integers(1, X - w - 1), rng.integers(1, Y - h - 1)
                occ[x0:x0 + w, y0:y0 + h, z1] = True
                occ[x0:x0 + w, y0, z0:z1] = True; occ[x0:x0 + w, y0 + h - 1, z0:z1] = True
                occ[x0, y0:y0 + h, z0:z1] = True; occ[x0 + w - 1, y0:y0 + h, z0:z1] = True
                occ[x0 + 1:x0 + w - 1, y0 + 1:y0 + h - 1, z0:z1] = False
                occ[x0 + rng.integers(1, w - 1), y0 + rng.integers(1, h - 1), zs[k]] = False
            for _ in range(prm["partitions"]):
                c0 = rng.integers(4, min(X, Y) - 4)
                d0 = rng.integers(0, min(X, Y) - 2)
                door = rng.random() < 0.5
                if rng.random() < 0.5:
                    occ[c0, :, z0:z1] = True
                    if door:
                        occ[c0, d0:d0 + 2, z0:z1] = False
                else:
                    occ[:, c0, z0:z1] = True
                    if door:
                        occ[d0:d0 + 2, c0, z0:z1] = False
        can = Canopy(occ, nL, level, kind="ood", sky=sky, foot=(X, Y))
        can.z_top = z_top
        z_lo, _ = can.sky_cells()
        src = (X // 2, Y // 2, z_lo)
        if occ[src]:
            continue
        dist = can.bfs_from(src)
        if (dist[:, :, START_Z] >= 0).mean() >= 0.25:
            can.reject_count = attempt
            return can
    raise RuntimeError("could not build a solvable OOD canopy")


# ------------------------------------------------------------------ finale
FONT = {
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "W": ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    " ": ["00000"] * 7,
}


def text_pixels(lines, x_center, z_top_row, gap_rows=2):
    """Return (x, z) voxel pixels of the text, centred at x_center, first line's top row at z_top_row."""
    px = []
    for li, line in enumerate(lines):
        width = len(line) * 6 - 1
        x0 = x_center - width // 2
        ztop = z_top_row - li * (7 + gap_rows)
        for ci, ch in enumerate(line):
            for r, row in enumerate(FONT[ch]):
                for c, bit in enumerate(row):
                    if bit == "1":
                        px.append((x0 + ci * 6 + c, ztop - r))
    return px


def build_finale(level=8, seed=2027):
    X, Y = 96, 24
    can = build_ood(level, seed, foot=(X, Y), sky=24)
    z_lo = can.z_top + 4
    pix = text_pixels(["HAPPY NEW YEAR", "2027"], X // 2, z_lo + 16)
    goals = [(x, Y // 2, z) for x, z in pix]
    return can, goals

"""Procedural tree-canopy generator (FROZEN harness file - do not edit).

A canopy is a voxel world. Drones start on the forest floor, must climb through
`n_layers` leaf layers (plus vertical twig walls and dead-end "cups"), and reach a
goal voxel in the open sky above the canopy.

Every canopy is checked solvable by breadth-first search (BFS) on the 6-connected
voxel graph; unsolvable draws are rejected and redrawn from the next sub-seed.
"""
import hashlib
import numpy as np

FOOT = 24          # footprint (x, y) of a standard canopy
LAYER_GAP = 3      # vertical spacing of leaf layers
Z_BASE = 3         # z of the first leaf layer (z = 0..2 is the forest floor air)
START_Z = 1
SKY = 6            # free air above the top layer; goals live here
PAD = 9            # occupied padding so ray samples never index outside the array
MAX_LAYERS = 11
ZDIM = Z_BASE + LAYER_GAP * (MAX_LAYERS - 1) + SKY + 2   # common z size for batching

MOVES = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.int64)


def seed_from(*parts):
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:15], 16)


def level_params(level):
    """Difficulty ladder. Every knob gets harder as level goes 1 -> 10."""
    l = int(level)
    return dict(
        n_layers=l + 1,                                  # 2 .. 11 leaf layers
        coverage=0.50 + 0.045 * (l - 1),                 # 0.50 .. 0.905 of each layer is leaf
        leaf_r=(2.0, 4.0),
        stagger=float(np.clip((l - 2) / 4.0, 0.0, 1.0)),  # leaves preferentially cap the gaps below
        twigs=max(0, l - 3) * 3,                         # vertical twig walls per inter-layer slab
        twig_len=(3, 9),
        cups=max(0, l - 6) * 2,                          # dead-end pockets with a decoy gap per slab
        partitions=max(0, l - 6),                        # full-width walls splitting a slab into rooms
    )


class Canopy:
    """A padded voxel world. occ[x, y, z] True = solid. Coordinates below are UNPADDED."""

    def __init__(self, occ_core, n_layers, level, kind="standard", sky=SKY, foot=None):
        self.level = level
        self.kind = kind
        self.n_layers = n_layers
        X, Y, Z = occ_core.shape
        self.shape = (X, Y, Z)
        self.foot = foot if foot is not None else (X, Y)
        self.z_top = Z_BASE + LAYER_GAP * (n_layers - 1)
        self.sky = sky
        self.core = occ_core
        occ = np.ones((X + 2 * PAD, Y + 2 * PAD, Z + 2 * PAD), dtype=bool)
        occ[PAD:PAD + X, PAD:PAD + Y, PAD:PAD + Z] = occ_core
        self.occ = occ

    # ---------- search helpers (used only by the harness / oracle, never by agents) ----------
    def free(self):
        return ~self.core

    def bfs_from(self, src, allow_down=True):
        """Distance (in moves) from voxel src to every voxel; -1 = unreachable."""
        free = self.free()
        dist = np.full(free.shape, -1, dtype=np.int32)
        dist[tuple(src)] = 0
        frontier = np.zeros(free.shape, dtype=bool)
        frontier[tuple(src)] = True
        d = 0
        while frontier.any():
            d += 1
            nxt = np.zeros_like(frontier)
            nxt[1:, :, :] |= frontier[:-1, :, :]
            nxt[:-1, :, :] |= frontier[1:, :, :]
            nxt[:, 1:, :] |= frontier[:, :-1, :]
            nxt[:, :-1, :] |= frontier[:, 1:, :]
            nxt[:, :, 1:] |= frontier[:, :, :-1]          # moving up
            if allow_down:
                nxt[:, :, :-1] |= frontier[:, :, 1:]      # moving down
            nxt &= free & (dist < 0)
            dist[nxt] = d
            frontier = nxt
        return dist

    def sky_cells(self):
        z0, z1 = self.z_top + 3, min(self.z_top + self.sky - 1, self.shape[2] - 2)
        return z0, z1


def _ellipse_mask(foot, cx, cy, a, b, th):
    X, Y = foot
    xs, ys = np.meshgrid(np.arange(X) + 0.5, np.arange(Y) + 0.5, indexing="ij")
    dx, dy = xs - cx, ys - cy
    c, s = np.cos(th), np.sin(th)
    u, v = c * dx + s * dy, -s * dx + c * dy
    return (u / a) ** 2 + (v / b) ** 2 <= 1.0


def _make_layer(rng, foot, coverage, leaf_r, stagger, below_open):
    X, Y = foot
    mask = np.zeros((X, Y), dtype=bool)
    if below_open is not None and stagger > 0:
        w = 1.0 + stagger * 8.0 * below_open.astype(float)
    else:
        w = np.ones((X, Y))
    p = (w / w.sum()).ravel()
    guard = 0
    while mask.mean() < coverage and guard < 4000:
        guard += 1
        k = rng.choice(X * Y, p=p)
        cx, cy = k // Y + rng.random(), k % Y + rng.random()
        a = rng.uniform(*leaf_r)
        b = a * rng.uniform(0.5, 1.0)
        mask |= _ellipse_mask(foot, cx, cy, a, b, rng.uniform(0, np.pi))
    return mask


def build_standard(level, seed):
    """Generate one solvable standard canopy for a level from an integer seed."""
    prm = level_params(level)
    for attempt in range(60):
        rng = np.random.default_rng(seed_from(seed, attempt))
        X = Y = FOOT
        occ = np.zeros((X, Y, ZDIM), dtype=bool)
        nL = prm["n_layers"]
        z_top = Z_BASE + LAYER_GAP * (nL - 1)
        occ[:, :, z_top + SKY:] = True                       # ceiling
        prev_open = None
        layers = []
        for k in range(nL):
            m = _make_layer(rng, (X, Y), prm["coverage"], prm["leaf_r"], prm["stagger"], prev_open)
            layers.append(m)
            prev_open = ~m
        # dead-end cups: a decoy gap in layer k opening into a walled pocket capped by layer k+1
        for k in range(nL - 1):
            z = Z_BASE + LAYER_GAP * k
            for _ in range(prm["cups"]):
                w, h = rng.integers(3, 6), rng.integers(3, 6)
                x0, y0 = rng.integers(1, X - w - 1), rng.integers(1, Y - h - 1)
                layers[k + 1][x0:x0 + w, y0:y0 + h] = True     # capped above
                gx, gy = x0 + rng.integers(1, w - 1), y0 + rng.integers(1, h - 1)
                layers[k][gx, gy] = False                       # inviting gap below
                for zz in (z + 1, z + 2):
                    occ[x0:x0 + w, y0, zz] = True
                    occ[x0:x0 + w, y0 + h - 1, zz] = True
                    occ[x0, y0:y0 + h, zz] = True
                    occ[x0 + w - 1, y0:y0 + h, zz] = True
                    occ[x0 + 1:x0 + w - 1, y0 + 1:y0 + h - 1, zz] = False
        for k, m in enumerate(layers):
            occ[:, :, Z_BASE + LAYER_GAP * k] |= m
        # twig walls: vertical plates filling the slab between two layers
        for k in range(nL - 1):
            z = Z_BASE + LAYER_GAP * k
            for _ in range(prm["twigs"]):
                L = rng.integers(*prm["twig_len"])
                x0, y0 = rng.integers(0, X), rng.integers(0, Y)
                if rng.random() < 0.5:
                    occ[x0:x0 + L, y0, z + 1:z + 3] = True
                else:
                    occ[x0, y0:y0 + L, z + 1:z + 3] = True
        # partitions: full-width slab walls; half of them have a 2-voxel door
        for k in range(nL - 1):
            z = Z_BASE + LAYER_GAP * k
            for _ in range(prm["partitions"]):
                c0 = rng.integers(4, X - 4)
                door = rng.random() < 0.5
                d0 = rng.integers(0, X - 2)
                if rng.random() < 0.5:
                    occ[c0, :, z + 1:z + 3] = True
                    if door:
                        occ[c0, d0:d0 + 2, z + 1:z + 3] = False
                else:
                    occ[:, c0, z + 1:z + 3] = True
                    if door:
                        occ[d0:d0 + 2, c0, z + 1:z + 3] = False
        can = Canopy(occ, nL, level)
        # solvable? some floor cell must reach the sky
        z0, _ = can.sky_cells()
        src = (X // 2, Y // 2, z0)
        if occ[src]:
            continue
        dist = can.bfs_from(src)
        floor_ok = (dist[:, :, START_Z] >= 0).mean()
        if floor_ok >= 0.25:
            can.reject_count = attempt
            return can
    raise RuntimeError("could not build a solvable canopy")


def sample_flights(can, rng, n, goals=None, margin=2):
    """Pick n (start, goal) pairs with a verified path. Returns dict of arrays.

    Also returns the oracle shortest path length and whether every shortest-
    or-not path must at some point fly DOWN (a dead end that needs backtracking).
    """
    X, Y = can.foot
    z0, z1 = can.sky_cells()
    starts, gls, lens, descent = [], [], [], []
    tries = 0
    while len(starts) < n:
        tries += 1
        if tries > 5000:
            raise RuntimeError("flight sampling failed")
        if goals is not None:
            g = np.array(goals[len(starts)])
        else:
            g = np.array([rng.integers(margin, X - margin), rng.integers(margin, Y - margin), rng.integers(z0, z1 + 1)])
        if can.core[tuple(g)]:
            continue
        dist = can.bfs_from(g)
        ok = np.argwhere(dist[:, :, START_Z] >= 0)
        ok = ok[(ok[:, 0] >= margin) & (ok[:, 0] < X - margin) & (ok[:, 1] >= margin) & (ok[:, 1] < Y - margin)]
        if len(ok) == 0:
            continue
        sx, sy = ok[rng.integers(len(ok))]
        s = np.array([sx, sy, START_Z])
        L = int(dist[tuple(s)])
        up_only = can.bfs_from(s, allow_down=False)      # forward reachability without any down move
        starts.append(s)
        gls.append(g)
        lens.append(L)
        descent.append(bool(up_only[tuple(g)] < 0))
    return dict(start=np.array(starts), goal=np.array(gls), oracle=np.array(lens), needs_descent=np.array(descent))

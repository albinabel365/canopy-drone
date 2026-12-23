"""Batched drone environment (FROZEN harness file - do not edit).

The drone body is *randomly wired* per run (per `wiring_seed`):
  * the camera is mounted in an unknown orientation (random signed axis permutation, 48 options),
  * the compass is mounted in another unknown orientation (independent),
  * the 6 motor commands are connected to the 6 world moves in an unknown random order (720 options).
So no human-written "go up / go left" rule can work: the drone has to learn its own body.

Observation (float32 vector, length OBS_DIM = 155):
  [0:150]   depth camera: 6 faces x 5 x 5 rays, range 8 voxels, value = distance/8 (1.0 = nothing seen)
  [150:153] compass: unit vector to the goal, in the compass frame
  [153]     compass: distance to goal / 32, clipped at 1
  [154]     bump sensor: 1 if the last command hit something
Actions: integers 0..5.
Reward (fixed): progress toward goal (metres closer) - 1 per collision - 0.02 per step, +5 on arrival.
Each flight gets up to 3 attempts. An attempt ends on arrival or after a step limit
(4 x oracle shortest path + 40). A failed attempt restarts the drone at its start ("retry").
"""
import numpy as np
from .canopy import PAD, MOVES

RANGE = 8
N_FACE_PIX = 5
OBS_DIM = 6 * N_FACE_PIX * N_FACE_PIX + 4 + 1
N_ACTIONS = 6
MAX_ATTEMPTS = 3
GOAL_REWARD = 5.0
COLLISION_COST = 1.0
STEP_COST = 0.02
DIST_SCALE = 32.0


def _camera_offsets():
    """Integer voxel offsets of ray samples, in the CAMERA frame: (150 rays, 16 samples, 3)."""
    faces = []
    for axis in range(3):
        for sign in (1, -1):
            n = np.zeros(3); n[axis] = sign
            e1 = np.zeros(3); e1[(axis + 1) % 3] = 1
            e2 = np.zeros(3); e2[(axis + 2) % 3] = 1
            faces.append((n, e1, e2))
    uv = np.linspace(-0.8, 0.8, N_FACE_PIX)
    steps = np.arange(1, 2 * RANGE + 1) * 0.5
    offs = []
    for n, e1, e2 in faces:
        for u in uv:
            for v in uv:
                d = n + u * e1 + v * e2
                offs.append(np.rint(steps[:, None] * d[None, :]).astype(np.int64))
    return np.stack(offs)  # (150, 16, 3)


CAM_OFFS = _camera_offsets()
SAMPLE_DEPTH = (np.arange(1, 2 * RANGE + 1) * 0.5) / RANGE


def random_signed_perm(rng):
    P = np.zeros((3, 3), dtype=np.int64)
    perm = rng.permutation(3)
    for i, j in enumerate(perm):
        P[i, j] = rng.choice([-1, 1])
    return P


class Wiring:
    def __init__(self, wiring_seed):
        rng = np.random.default_rng(10_000 + int(wiring_seed))
        self.T_cam = random_signed_perm(rng)          # camera frame -> world
        self.T_cmp = random_signed_perm(rng)          # compass frame -> world
        self.act_perm = rng.permutation(6)           # action index -> world move index
        self.cam_world = CAM_OFFS @ self.T_cam.T     # (150,16,3) world offsets
        self.world_moves = MOVES[self.act_perm]


class DroneBatch:
    """M canopy slots x K drones. A slot is refilled with a new canopy when all its K flights end."""

    def __init__(self, wiring, n_slots, drones_per, canopy_source, rng):
        self.w = wiring
        self.M, self.K = n_slots, drones_per
        self.N = n_slots * drones_per
        self.source = canopy_source          # callable(slot_index) -> (Canopy, flights dict) or None
        self.rng = rng
        self.canopies = [None] * n_slots
        self.records = []                    # finished flight records
        self.pos = np.zeros((self.N, 3), np.int64)
        self.start = np.zeros((self.N, 3), np.int64)
        self.goal = np.zeros((self.N, 3), np.int64)
        self.limit = np.zeros(self.N, np.int64)
        self.oracle = np.zeros(self.N, np.int64)
        self.descent = np.zeros(self.N, bool)
        self.attempt = np.zeros(self.N, np.int64)
        self.t_att = np.zeros(self.N, np.int64)
        self.coll = np.zeros(self.N, np.int64)
        self.coll_att = np.zeros((self.N, MAX_ATTEMPTS), np.int64)
        self.steps = np.zeros(self.N, np.int64)
        self.active = np.zeros(self.N, bool)
        self.slot_live = np.zeros(self.M, bool)
        self.new_flight = np.zeros(self.N, bool)
        self.new_attempt = np.zeros(self.N, bool)
        self.bump = np.zeros(self.N, bool)
        self.occ_stack = None
        self.total_steps = 0
        for s in range(self.M):
            self._fill(s)
        self._rebuild_stack()

    # ------------------------------------------------------------------
    def _fill(self, s):
        out = self.source(s)
        sl = slice(s * self.K, (s + 1) * self.K)
        if out is None:
            self.canopies[s] = None
            self.slot_live[s] = False
            self.active[sl] = False
            return
        can, fl = out
        self.canopies[s] = can
        self.slot_live[s] = True
        self.start[sl] = fl["start"] + PAD
        self.goal[sl] = fl["goal"] + PAD
        self.pos[sl] = self.start[sl]
        self.oracle[sl] = fl["oracle"]
        self.descent[sl] = fl["needs_descent"]
        self.limit[sl] = 4 * fl["oracle"] + 40
        self.attempt[sl] = 0
        self.t_att[sl] = 0
        self.coll[sl] = 0
        self.coll_att[sl] = 0
        self.steps[sl] = 0
        self.active[sl] = True
        self.new_flight[sl] = True
        self.new_attempt[sl] = True
        self.bump[sl] = False

    def _rebuild_stack(self):
        shapes = [c.occ.shape for c in self.canopies if c is not None]
        if not shapes:
            self.occ_stack = None
            return
        X = max(s[0] for s in shapes); Y = max(s[1] for s in shapes); Z = max(s[2] for s in shapes)
        stack = np.ones((self.M, X, Y, Z), dtype=bool)
        for i, c in enumerate(self.canopies):
            if c is not None:
                a, b, d = c.occ.shape
                stack[i, :a, :b, :d] = c.occ
        self.occ_stack = stack
        self.strides = np.array([Y * Z, Z, 1], np.int64)
        self.slot_off = np.arange(self.M, dtype=np.int64) * X * Y * Z
        self.flat = stack.reshape(-1)
        self.cam_lin = (self.w.cam_world * self.strides).sum(-1)                  # (150,16)

    def _solid(self, idx_slot, p):
        lin = self.slot_off[idx_slot] + (p * self.strides).sum(-1)
        return self.flat[lin]

    # ------------------------------------------------------------------
    def observe(self):
        N = self.N
        slot = np.repeat(np.arange(self.M), self.K)
        base = self.slot_off[slot] + (self.pos * self.strides).sum(-1)
        hit = self.flat[base[:, None, None] + self.cam_lin[None]]                                                       # (N,150,16)
        any_hit = hit.any(-1)
        first = hit.argmax(-1)
        depth = np.where(any_hit, SAMPLE_DEPTH[first], 1.0)
        v = (self.goal - self.pos).astype(np.float64)
        d = np.linalg.norm(v, axis=1)
        vc = v @ self.w.T_cmp                                                       # world -> compass frame
        u = np.where(d[:, None] > 0, vc / np.maximum(d[:, None], 1e-9), 0.0)
        obs = np.concatenate([depth, u, np.minimum(d / DIST_SCALE, 1.0)[:, None], self.bump[:, None]], 1)
        obs[~self.active] = 0.0
        return obs.astype(np.float32)

    def info(self):
        return dict(new_flight=self.new_flight.copy(), new_attempt=self.new_attempt.copy(),
                    active=self.active.copy(), slot=np.repeat(np.arange(self.M), self.K))

    def step(self, actions):
        a = np.asarray(actions, dtype=np.int64)
        act = self.active.copy()
        slot = np.repeat(np.arange(self.M), self.K)
        mv = self.w.world_moves[np.clip(a, 0, 5)]
        tgt = self.pos + mv
        blocked = self._solid(slot, tgt) & act
        d_prev = np.linalg.norm(self.goal - self.pos, axis=1)
        newpos = np.where((blocked | ~act)[:, None], self.pos, tgt)
        self.pos = newpos
        d_new = np.linalg.norm(self.goal - self.pos, axis=1)
        reached = act & (self.pos == self.goal).all(1)
        reward = (d_prev - d_new) - COLLISION_COST * blocked - STEP_COST + GOAL_REWARD * reached
        reward = np.where(act, reward, 0.0)
        self.total_steps += int(act.sum())
        self.steps += act
        self.t_att += act
        self.coll += blocked
        idx = np.nonzero(act)[0]
        self.coll_att[idx, np.minimum(self.attempt[idx], MAX_ATTEMPTS - 1)] += blocked[idx]
        self.bump = blocked.copy()
        self.new_flight[:] = False
        self.new_attempt[:] = False
        timeout = act & ~reached & (self.t_att >= self.limit)
        attempt_failed = timeout.copy()
        flight_done = reached.copy()
        # retries
        retry = timeout & (self.attempt + 1 < MAX_ATTEMPTS)
        fail = timeout & ~retry
        self.attempt[retry] += 1
        self.t_att[retry] = 0
        self.pos[retry] = self.start[retry]
        self.new_attempt[retry] = True
        self.bump[retry] = False
        flight_done |= fail
        for i in np.nonzero(flight_done)[0]:
            s = i // self.K
            c = self.canopies[s]
            self.records.append(dict(level=int(c.level), kind=c.kind, success=bool(reached[i]),
                                     attempts=int(self.attempt[i] + 1), collisions=int(self.coll[i]),
                                     first_attempt_collisions=int(self.coll_att[i, 0]),
                                     steps=int(self.steps[i]), oracle=int(self.oracle[i]),
                                     needs_descent=bool(self.descent[i])))
        self.active[flight_done] = False
        info = dict(collided=blocked, reached=reached, attempt_failed=attempt_failed,
                    flight_done=flight_done, active_before=act)
        # refill finished slots
        refill = False
        for s in range(self.M):
            if self.slot_live[s] and not self.active[s * self.K:(s + 1) * self.K].any():
                self._fill(s)
                refill = True
        if refill:
            self._rebuild_stack()
        return reward.astype(np.float32), info

"""Oracle reference (NOT a learner): knows the full map and the wiring, flies BFS shortest paths.
Used to verify the harness (must score 100% success, 0 collisions) and as an upper bound."""
import numpy as np
from harness.canopy import PAD, MOVES

class Oracle:
    def __init__(self, env):
        self.env = env; self.cache = {}
        self.inv = {tuple(m): i for i, m in enumerate(env.w.world_moves)}
    def act(self, obs, info):
        env = self.env; a = np.zeros(env.N, np.int64)
        for i in np.nonzero(env.active)[0]:
            s = i // env.K; can = env.canopies[s]
            key = (can.kind, id(can), tuple(env.goal[i]), tuple(env.start[i]))
            if key not in self.cache:
                self.cache[key] = can.bfs_from(env.goal[i] - PAD)
            dist = self.cache[key]; p = env.pos[i] - PAD; best = None
            for m in MOVES:
                q = p + m
                if (q >= 0).all() and (q < np.array(dist.shape)).all() and dist[tuple(q)] >= 0 and dist[tuple(q)] < dist[tuple(p)]:
                    best = m; break
            a[i] = self.inv[tuple(best)]
        return a

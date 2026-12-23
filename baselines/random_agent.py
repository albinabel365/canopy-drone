import numpy as np
class RandomAgent:
    def __init__(self, seed): self.rng = np.random.default_rng(seed); self.phase='train'
    def act(self, obs, info): return self.rng.integers(0, 6, size=len(obs))
    def observe(self, *a): pass
def make_agent(obs_dim, n_actions, seed): return RandomAgent(seed)

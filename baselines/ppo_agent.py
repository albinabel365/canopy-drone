"""PPO baseline (standard, model-free). Actor-critic MLP on [obs, previous action one-hot].
Hyper-parameters are the widely used defaults (Schulman et al. 2017; CleanRL)."""
import numpy as np
import torch
import torch.nn as nn

HID = 256
ROLL = 64            # steps per drone per update
EPOCHS = 4
MB = 4096
LR = 3e-4
GAMMA, LAM = 0.99, 0.95
CLIP, ENT, VF = 0.2, 0.01, 0.5


class Net(nn.Module):
    def __init__(self, d, a):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d, HID), nn.Tanh(), nn.Linear(HID, HID), nn.Tanh())
        self.pi = nn.Linear(HID, a)
        self.v = nn.Linear(HID, 1)

    def forward(self, x):
        h = self.body(x)
        return self.pi(h), self.v(h).squeeze(-1)


class PPO:
    def __init__(self, obs_dim, n_actions, seed):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.na = n_actions
        self.net = Net(obs_dim + n_actions, n_actions)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=LR)
        self.prev_a = None
        self.buf = []
        self.phase = "train"

    def _x(self, obs, info):
        N = len(obs)
        if self.prev_a is None or len(self.prev_a) != N:
            self.prev_a = np.zeros((N, self.na), np.float32)
        reset = info["new_flight"] | info["new_attempt"]
        self.prev_a[reset] = 0
        return np.concatenate([obs, self.prev_a], 1)

    def act(self, obs, info):
        x = self._x(obs, info)
        with torch.no_grad():
            logits, v = self.net(torch.from_numpy(x))
            dist = torch.distributions.Categorical(logits=logits)
            a = dist.sample()
        self._last = (x, a.numpy(), dist.log_prob(a).numpy(), v.numpy())
        a = a.numpy()
        self.prev_a = np.eye(self.na, dtype=np.float32)[a]
        return a

    def observe(self, obs, actions, rewards, next_obs, info):
        x, a, lp, v = self._last
        done = info["flight_done"] | info["attempt_failed"]
        if self.buf and len(self.buf[0][0]) != len(x):
            self.buf = []            # batch size changed (train 128 drones -> eval 256 drones)
        self.buf.append((x, a, lp, v, rewards, done, info["active_before"]))
        if len(self.buf) >= ROLL:
            nx = np.concatenate([next_obs, self.prev_a], 1)
            with torch.no_grad():
                _, nv = self.net(torch.from_numpy(nx))
            self._update(nv.numpy())
            self.buf = []

    def _update(self, last_v):
        X = np.stack([b[0] for b in self.buf]); A = np.stack([b[1] for b in self.buf])
        LP = np.stack([b[2] for b in self.buf]); V = np.stack([b[3] for b in self.buf])
        R = np.stack([b[4] for b in self.buf]); D = np.stack([b[5] for b in self.buf]).astype(np.float32)
        M = np.stack([b[6] for b in self.buf])
        T, N = R.shape
        adv = np.zeros((T, N), np.float32); g = np.zeros(N, np.float32)
        nv = last_v
        for t in reversed(range(T)):
            nonterm = 1.0 - D[t]
            delta = R[t] + GAMMA * nv * nonterm - V[t]
            g = delta + GAMMA * LAM * nonterm * g
            g = np.where(M[t], g, 0.0)
            adv[t] = g
            nv = np.where(M[t], V[t], nv)
        ret = adv + V
        sel = M.reshape(-1)
        X, A, LP, ADV, RET = (z.reshape(T * N, *z.shape[2:])[sel] for z in (X, A, LP, adv, ret))
        if len(X) < 64:
            return
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        X, A, LP, ADV, RET = map(torch.as_tensor, (X, A, LP, ADV, RET))
        n = len(X)
        for _ in range(EPOCHS):
            perm = torch.randperm(n)
            for i in range(0, n, MB):
                idx = perm[i:i + MB]
                logits, v = self.net(X[idx])
                dist = torch.distributions.Categorical(logits=logits)
                ratio = torch.exp(dist.log_prob(A[idx]) - LP[idx])
                s1 = ratio * ADV[idx]; s2 = torch.clamp(ratio, 1 - CLIP, 1 + CLIP) * ADV[idx]
                loss = -torch.min(s1, s2).mean() + VF * ((v - RET[idx]) ** 2).mean() - ENT * dist.entropy().mean()
                self.opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                self.opt.step()


def make_agent(obs_dim, n_actions, seed):
    return PPO(obs_dim, n_actions, seed)

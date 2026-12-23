import numpy as np, sys
sys.path.insert(0, '.')
import lwm_b0
rng = np.random.default_rng(0)
for _ in range(200):
    n = rng.integers(1, 40); v = rng.normal(size=n)
    H = 24
    for t in range(n):
        win = v[t:t + H]
        bf = max(sum(win[:k]) for k in range(1, len(win) + 1))
        assert abs(lwm_b0.LWM._label_window(win) - bf) < 1e-9
print('label assert ok (incl. truncated windows)')
for K in (1.0, 1.3):
    viol = 0; tot = 0; viol50 = 0; tot50 = 0
    for _ in range(200000):
        Nmax = rng.integers(0, 2000); Ncur = rng.integers(0, Nmax + 1)
        Nf = rng.integers(0, Nmax + 1); Nsb = rng.integers(0, Nmax + 3); Nsf = rng.integers(0, Nmax + 3)
        lam = rng.uniform(0.8, 1.2); b = 2.0
        Sb = -lam * (1 + K * b * np.log1p(Nmax)) - 0.02 - b * np.log1p(Ncur) - 0.3 * b * np.log1p(Nsb)
        Sf = -0.02 - b * np.log1p(Nf) - 0.3 * b * np.log1p(Nsf)
        v = Sb > Sf; tot += 1; viol += v
        if Nmax > 50: tot50 += 1; viol50 += v
    print('K', K, 'frac blocked outscores free (equal P):', viol / tot, ' N>50:', viol50 / tot50)

import json, sys, numpy as np
rng = np.random.default_rng(0)
names = sys.argv[1:]
D = {n: json.load(open(f'results_{n}.json')) for n in names}
L = range(1, 11)
def P(n, k, l): return D[n]['pooled'][str(l)][k]
for n in names:
    d = D[n]; r = d['runs']
    print('==', n)
    print('overall', round(d['pooled']['all']['success'], 3), 'per seed', [round(x['summary']['all']['success'], 3) for x in r])
    for k in ('success', 'collisions', 'attempts', 'first_attempt_success'):
        print(k, [round(P(n, k, l), 3) for l in L])
    print('coll/flight all', round(d['pooled']['all']['collisions'], 2), 'train', [round(x['train_sec']) for x in r], 'eval', [round(x['eval_sec']) for x in r])
    # cells per flight by level, join eval flights in order
    cells = {l: [] for l in L}; desc = {True: [], False: []}
    for s, x in enumerate(r):
        lg = json.load(open(f'log_{n}_s{s}.json'))
        ev = [f for f in lg['flights'] if f[0] == 'eval']
        recs = x['records']
        if len(ev) != len(recs): print('PREFIX-JOIN (log truncated by periodic write)', s, len(ev), len(recs))
        for f, rc in zip(ev, recs):
            cells[rc['level']].append(f[1])
        for rc in recs:
            if rc['level'] == 10: desc[bool(rc['needs_descent'])].append(float(rc['success']))
        print(' seed', s, 'cause', lg['cause'], 'gate', lg.get('gate_step'), 'reanch', round(lg['reanchor_frac'], 3))
        for c in lg['checkpoints']:
            print('   ', c['step'], {k: (round(v, 3) if isinstance(v, float) else v) for k, v in c.items() if k not in ('step', 'bump_rate')})
    print('cells/flight', [round(float(np.mean(cells[l])), 1) for l in L])
    print('L10 needs_descent:', {k: (round(float(np.mean(v)), 3), len(v)) for k, v in desc.items() if v})
    D[n]['cells'] = cells
def seedlev(n):
    return np.array([[x['summary'][str(l)]['success'] for l in L] for x in D[n]['runs']])
def cl(n):
    out = {}
    for x in D[n]['runs']:
        for rc in x['records']: out.setdefault((rc['level']), []).append(rc)
    return out
for a, b in [(x, y) for x in names for y in names if x < y]:
    dd = seedlev(a) - seedlev(b)
    print('paired', a, '-', b, 'per-level mean', np.round(dd.mean(0), 3), 'sign-consistent levels', [l for l in L if (dd[:, l - 1] > 0).all() or (dd[:, l - 1] < 0).all()])
    print('  L8,L9 mean', round(float(dd[:, 7:9].mean()), 3), 'per seed', np.round(dd[:, 7:9].mean(1), 3), 'overall', round(float(dd.mean()), 3))
    # canopy bootstrap on L8-9 (records paired by order within level)
    ra, rb = cl(a), cl(b)
    for lv in (8, 9):
        xa = np.array([r['success'] for r in ra[lv]], float); xb = np.array([r['success'] for r in rb[lv]], float)
        key = lambda r: r.get('canopy', r.get('canopy_seed', r.get('cid')))
        ca = [key(r) for r in ra[lv]]
        if ca[0] is None or len(xa) != len(xb): print('  no canopy ids'); break
        u = sorted(set(ca)); idx = {c: np.where(np.array(ca) == c)[0] for c in u}
        diffs = xa - xb
        bs = [np.mean(np.concatenate([diffs[idx[c]] for c in rng.choice(u, len(u))])) for _ in range(2000)]
        print('  L%d boot' % lv, round(float(diffs.mean()), 3), np.round(np.percentile(bs, [2.5, 97.5]), 3))

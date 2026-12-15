"""Train base vs extra-feature LightGBM models on kq-materialized CSV-path data; report log loss
(game bootstrap), martingale R and gate jump reversal on full-state val/holdout sets.
Usage: python exp.py DATA_DIR TRAIN_PREFIXES VARIANTS  (variant = name:cols, e.g. pos:52-58)"""
import sys, numpy as np, lightgbm as lgb
D = sys.argv[1]; trains = sys.argv[2].split(','); variants = sys.argv[3].split(',')
def cols(spec):
    out = list(range(52))
    for part in spec.split('+'):
        if part:
            a, b = map(int, part.split('-')); out += list(range(a, b))
    return out
evals = {}
for h in ['val', 'hold']:
    evals[h] = dict(X=np.load(f'{D}/{h}_states.npy', mmap_mode='r'), y=np.load(f'{D}/{h}_labels.npy').astype(float),
                    g=np.load(f'{D}/{h}_game_ids.npy'), t=np.load(f'{D}/{h}_timestamps.npy'))
def stats(p, e, base_ll=None):
    y, g, t = e['y'], e['g'], e['t']; p = np.clip(p, 1e-7, 1 - 1e-7)
    ll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    same = g[1:] == g[:-1]; first = np.r_[True, ~same]; last = np.r_[~same, True]
    d = np.diff(p) * same
    R = ((d ** 2).sum() + ((y[last] - p[last]) ** 2).sum()) / (p[first] * (1 - p[first])).sum()
    M = np.asarray(e['X'][:, 40:45]); flip = np.r_[(M[1:] != M[:-1]).any(1) & same, False]
    idx = np.flatnonzero(flip); J = p[idx + 1] - p[idx]
    # p 10 s after the flip (or the outcome if the game ends first)
    end_of_game = np.r_[np.flatnonzero(last)]
    gend = end_of_game[np.searchsorted(end_of_game, idx + 1)]
    key = np.cumsum(first) * 1e5 + t
    j = np.minimum(np.searchsorted(key, key[idx + 1] + 10), gend + 1)
    p10 = np.where(j <= gend, p[np.minimum(j, len(p) - 1)], y[idx])
    slope = np.polyfit(J, p10 - p[idx + 1], 1)[0]
    return ll, R, slope
res = {}
for tr in trains:
    X = np.load(f'{D}/{tr}_states.npy', mmap_mode='r'); y = np.load(f'{D}/{tr}_labels.npy')
    hold_ids = np.unique(evals['hold']['g']); keep = ~np.isin(np.load(f'{D}/{tr}_game_ids.npy'), hold_ids)
    base = {}
    for v in ['base:'] + variants:
        name, spec = v.split(':'); c = cols(spec)
        ds = lgb.Dataset(np.asarray(X[:, c])[keep], y[keep].astype(np.float32))
        b = lgb.train(dict(num_leaves=100, objective='binary', verbose=-1, num_threads=4), ds, 100); del ds
        for h, e in evals.items():
            ll, R, slope = stats(b.predict(np.asarray(e['X'][:, c])), e)
            if name == 'base':
                base[h] = ll; msg = ''
            else:
                ug, gi = np.unique(e['g'], return_inverse=True); cnt = np.bincount(gi); dd = np.bincount(gi, ll - base[h])
                W = np.random.default_rng(0).multinomial(len(ug), np.ones(len(ug)) / len(ug), size=1000); est = (W @ dd) / (W @ cnt)
                msg = f'dLL={dd.sum()/cnt.sum():+.5f} [{np.percentile(est,2.5):+.5f},{np.percentile(est,97.5):+.5f}]'
            print(f'{tr} {name:10s} {h:4s} LL={ll.mean():.5f} {msg} R={R:.3f} gate_slope={slope:+.3f}', flush=True)
            if name != 'base': imp = dict(zip(c, b.feature_importance('gain')))
        if name != 'base':
            tot = sum(imp.values()); print('   gain share of extra cols:', {k: round(v / tot, 3) for k, v in imp.items() if k >= 52}, flush=True)

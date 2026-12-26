#!/usr/bin/env python3
"""Held-out blends of CatBoost-60 with the GRUs of state_seq/cv_wp.py (5-fold, game-disjoint).

The logistic stack (weights of the two logits, no intercept) is fitted on folds != k and scored on fold k.
Writes gru_blend.json: per-state and per-game mn, deltas vs CatBoost-60 with game-level bootstrap intervals.
"""
import glob, json, os, sys
import numpy as np
C = sys.argv[1]; R = 'state_seq/runs'
off = np.load(f'{C}/game_offsets.npy'); n = np.diff(off); y = np.load(f'{C}/labels.npy').astype(float); cb = np.load(f'{C}/nl90_logit_oof.npy').astype(float)
gid = np.load(f'{C}/game_ids.npy', mmap_mode='r')[off[:-1]]; src = np.load(f'{C}/source.npy'); src = src[off[:-1]] if len(src) == len(y) else src
fold = np.repeat(gid % 5, n)
def oof(tag, c):
    l = np.full(len(y), np.nan)
    for k in range(5):
        z = np.load(f'{R}/{tag}/{c}_f{k}.npz'); l[z['rows']] = z['logit']
    assert np.isfinite(l).all(); return l
bce = lambda l: 1e3 * (np.logaddexp(0, l) - y * l)
def stack(a, b):
    out = np.empty(len(y)); W = []
    for k in range(5):
        i = np.flatnonzero(fold != k)[::20]; X = np.c_[a[i], b[i]]; w = np.array([.5, .5])
        for _ in range(12):
            p = 1 / (1 + np.exp(-X @ w)); g = X.T @ (p - y[i]); H = (X * (p * (1 - p))[:, None]).T @ X; w -= np.linalg.solve(H, g)
        m = fold == k; out[m] = a[m] * w[0] + b[m] * w[1]; W.append(w.round(3).tolist())
    return out, W
g0 = oof('cv_n200000', 'control'); g1 = oof('cv_n200000', 'ne+in+end'); L = {'catboost60': cb, 'gru': g0, 'gru+aux': g1}; WT = {}
L['cb+gru'], WT['cb+gru'] = stack(cb, g0); L['cb+gru+aux'], WT['cb+gru+aux'] = stack(cb, g1); L['gru+gru_aux'], _ = stack(g0, g1)
base = np.add.reduceat(bce(cb), off[:-1]); rng = np.random.default_rng(0); res = {'weights': WT}
for nm, l in L.items():
    s = np.add.reduceat(bce(l), off[:-1]); r = {'state': s.sum() / n.sum(), 'game': (s / n).mean()}
    for sn, m in (('all', src >= -9), *((f'src{v}', src == v) for v in np.unique(src))):
        d = (s - base)[m]; nn = n[m]; b = []
        for _ in range(400): j = rng.integers(0, len(d), len(d)); b.append(d[j].sum() / nn[j].sum())
        gd = d / nn; r[f'd_{sn}'] = [d.sum() / nn.sum(), *np.percentile(b, [2.5, 97.5]), gd.mean(), 1.96 * gd.std() / len(gd) ** .5, int(m.sum())]
    res[nm] = r; print(nm, {k: np.round(v, 2).tolist() for k, v in r.items()}, flush=True)
print(WT); json.dump(res, open('model_experiments/numbers/gru_blend.json', 'w'), indent=1, default=float)

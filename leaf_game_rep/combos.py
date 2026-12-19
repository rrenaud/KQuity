#!/usr/bin/env python3
"""Combine feature sets: hand features (Q), win-prob trajectory summaries (T), and SVD-k
of leaf occupancy under several time weightings (time-uniform Lt, event Le, early-weighted
exp30/exp60/lin). 10 paired seeds; deltas vs Q with paired standard errors.

usage: python leaf_game_rep/combos.py [k]
"""
import glob
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import scipy.sparse as sp
import sklearn.metrics
import sklearn.model_selection
from sklearn.decomposition import TruncatedSVD

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment import load, take, PARAMS, N, HERE  # noqa: E402

K = int(sys.argv[1]) if len(sys.argv) > 1 else 32
EARLY = ['exp30', 'exp60', 'lin']
SETS = ['unf_train', 'unf_eval', 'logged_in', 'tournament']


def load_early(name):
    parts = []
    for f in sorted(glob.glob(os.path.join(HERE, 'cache_early', name, '*.npz'))):
        z = np.load(f); shp = tuple(z['shape'])
        parts.append({'gid': z['game_ids'], **{k: sp.csr_matrix(
            (z[f'{k}_data'], z[f'{k}_indices'], z[f'{k}_indptr']), shape=shp) for k in EARLY}})
    return {k: (np.concatenate([p[k] for p in parts]) if k == 'gid'
                else sp.vstack([p[k] for p in parts]).tocsr()) for k in parts[0]}


D = {}
for n in SETS:
    d, e = load(n), load_early(n)
    assert (d['gid'] == e['gid']).all(), n
    d.update({k: e[k] for k in EARLY})
    D[n] = d
tids = list(set(D['tournament']['gid']))
for n in ['unf_train', 'logged_in']:
    D[n] = take(D[n], np.flatnonzero(~np.isin(D[n]['gid'], tids))[:N])
for w in ['Lt', 'Le'] + EARLY:
    svd = TruncatedSVD(K, random_state=0).fit(sp.vstack([D['unf_train'][w], D['logged_in'][w]]))
    for d in D.values():
        d['S' + w] = svd.transform(d[w]).astype(np.float32)
        del d[w]

ARMS = ['Q', 'Q+T',
        'SLt', 'Sexp30', 'Sexp60', 'Slin',
        'Q+SLt', 'Q+Sexp30', 'Q+Sexp60', 'Q+Slin',
        'Q+T+SLt', 'Q+T+Sexp30', 'Q+T+Sexp60', 'Q+T+Slin',
        'Q+T+SLt+Sexp30', 'Q+T+SLt+Sexp60+Slin', 'Q+T+SLt+SLe+Sexp30+Sexp60+Slin']


def X(d, arm):
    return np.hstack([d[b] for b in arm.split('+')])


y = np.r_[np.zeros(N), np.ones(N)]
res = {a: [] for a in ARMS}
for seed in range(10):
    tr, va = sklearn.model_selection.train_test_split(np.arange(2 * N), test_size=0.2,
                                                      random_state=seed, stratify=y)
    for arm in ARMS:
        Xa = np.vstack([X(D['unf_train'], arm), X(D['logged_in'], arm)])
        dtr = lgb.Dataset(Xa[tr], y[tr])
        m = lgb.train(dict(PARAMS, seed=seed), dtr, 500,
                      valid_sets=[lgb.Dataset(Xa[va], y[va], reference=dtr)],
                      callbacks=[lgb.early_stopping(20, verbose=False)])
        st, se = m.predict(X(D['tournament'], arm)), m.predict(X(D['unf_eval'], arm))
        res[arm].append({'auc': sklearn.metrics.roc_auc_score(y[va], m.predict(Xa[va])),
                         'unf99': float((se >= np.percentile(st, 1)).mean()),
                         'unf95': float((se >= np.percentile(st, 5)).mean())})
    print('seed', seed, flush=True)

print(f'\nk={K}, 10 paired seeds; d = arm - Q in pp, +- paired SE')
print(f"{'arm':<34} {'AUC':>7} {'Unf@99':>8} {'d99':>13} {'Unf@95':>8} {'d95':>13}")
for a, rs in res.items():
    row = [a, np.mean([r['auc'] for r in rs])]
    for met in ['unf99', 'unf95']:
        v = np.array([r[met] for r in rs]); b = np.array([r[met] for r in res['Q']])
        dd = (v - b) * 100
        row += [v.mean() * 100, dd.mean(), dd.std(ddof=1) / np.sqrt(len(dd))]
    print('{:<34} {:>7.4f} {:>7.2f}% {:>+6.2f}±{:.2f} {:>7.2f}% {:>+6.2f}±{:.2f}'.format(*row))
json.dump(res, open(os.path.join(HERE, f'results_combos_k{K}.json'), 'w'), indent=1)

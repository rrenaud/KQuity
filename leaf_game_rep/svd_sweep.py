#!/usr/bin/env python3
"""Hand features + SVD-k of leaf occupancy, k swept, 10 paired seeds vs hand features alone."""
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

D = {n: load(n) for n in ['unf_train', 'unf_eval', 'logged_in', 'tournament']}
tids = list(set(D['tournament']['gid']))
for n in ['unf_train', 'logged_in']:
    D[n] = take(D[n], np.flatnonzero(~np.isin(D[n]['gid'], tids))[:N])
ks = [8, 16, 32, 64, 128]
for w in ['Lt', 'Le']:
    svd = TruncatedSVD(max(ks), random_state=0).fit(sp.vstack([D['unf_train'][w], D['logged_in'][w]]))
    for d in D.values():
        d[f'S{w}'] = svd.transform(d[w]).astype(np.float32)

arms = [('Q', None, 0)] + [('Q+S' + w[1], w, k) for w in ['Lt', 'Le'] for k in ks]


def X(d, w, k):
    return d['Q'] if w is None else np.hstack([d['Q'], d[f'S{w}'][:, :k]])


y = np.r_[np.zeros(N), np.ones(N)]
res = {}
for seed in range(10):
    tr, va = sklearn.model_selection.train_test_split(np.arange(2 * N), test_size=0.2,
                                                      random_state=seed, stratify=y)
    for name, w, k in arms:
        Xa = np.vstack([X(D['unf_train'], w, k), X(D['logged_in'], w, k)])
        dtr = lgb.Dataset(Xa[tr], y[tr])
        m = lgb.train(dict(PARAMS, seed=seed), dtr, 500,
                      valid_sets=[lgb.Dataset(Xa[va], y[va], reference=dtr)],
                      callbacks=[lgb.early_stopping(20, verbose=False)])
        st, se = m.predict(X(D['tournament'], w, k)), m.predict(X(D['unf_eval'], w, k))
        r = {'auc': sklearn.metrics.roc_auc_score(y[va], m.predict(Xa[va])),
             'unf99': float((se >= np.percentile(st, 1)).mean()),
             'unf95': float((se >= np.percentile(st, 5)).mean())}
        res.setdefault(f'{name}{k or ""}', []).append(r)
    print('seed', seed, 'done', flush=True)

base = res['Q']
print(f"{'arm':<10} {'AUC':>7} {'Unf@99':>8} {'d99':>14} {'Unf@95':>8} {'d95':>14}")
for a, rs in res.items():
    row = [a, np.mean([r['auc'] for r in rs])]
    for met in ['unf99', 'unf95']:
        v = np.array([r[met] for r in rs]); b = np.array([r[met] for r in base])
        dd = (v - b) * 100
        row += [v.mean() * 100, dd.mean(), dd.std(ddof=1) / np.sqrt(len(dd))]
    print('{:<10} {:>7.4f} {:>7.2f}% {:>+6.2f}±{:.2f}pp {:>7.2f}% {:>+6.2f}±{:.2f}pp'.format(*row))
json.dump(res, open(os.path.join(HERE, 'results_svd_sweep.json'), 'w'), indent=1)

#!/usr/bin/env python3
"""Does a 'leaf occupancy' game representation help the game quality classifier?

Same protocol as game_quality_classifier/train_quality_classifier.py (single-model path):
16K unfiltered (X00/X01 shards, tournament-excluded) vs 16K logged-in (shards 000-039),
80/20 split by seed, LightGBM with early stopping on val AUC; unfiltered pass rates on the
separate X02/X03 eval shards at the threshold giving 99% / 95% late-tournament recall.
"""
import glob
import json
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import scipy.sparse as sp
import sklearn.linear_model
import sklearn.metrics
import sklearn.model_selection
from sklearn.decomposition import TruncatedSVD

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, 'cache')
N = 16000
PARAMS = {'objective': 'binary', 'metric': 'auc', 'num_leaves': 127,
          'min_child_samples': 75, 'learning_rate': 0.05, 'verbose': -1, 'num_threads': 4}


def load(name):
    parts = []
    for f in sorted(glob.glob(os.path.join(CACHE, name, '*.npz'))):
        z = np.load(f)
        shp = tuple(z['shape'])
        parts.append(dict(
            gid=z['game_ids'], Q=z['Q'], T=z['traj'],
            Lt=sp.csr_matrix((z['Lt_data'], z['Lt_indices'], z['Lt_indptr']), shape=shp),
            Le=sp.csr_matrix((z['Le_data'], z['Le_indices'], z['Le_indptr']), shape=shp)))
    return {k: (sp.vstack([p[k] for p in parts]).tocsr() if k in ('Lt', 'Le')
                else np.concatenate([p[k] for p in parts])) for k in parts[0]}


def take(d, idx):
    return {k: v[idx] for k, v in d.items()}


def main():
    t0 = time.time()
    D = {n: load(n) for n in ['unf_train', 'unf_eval', 'logged_in', 'tournament']}
    tids = set(D['tournament']['gid'])
    for n in ['unf_train', 'logged_in']:
        keep = np.flatnonzero(~np.isin(D[n]['gid'], list(tids)))
        D[n] = take(D[n], keep[:N] if True else keep)
    # logged-in eval set = full logged-in pool (as in the original script)
    D['logged_in_all'] = load('logged_in')
    print({k: len(v['gid']) for k, v in D.items()}, f'{time.time()-t0:.0f}s', flush=True)

    # SVD of time-weighted leaf occupancy, fit on training games only
    svd = TruncatedSVD(64, random_state=0).fit(sp.vstack([D['unf_train']['Lt'], D['logged_in']['Lt']]))
    for d in D.values():
        d['S'] = svd.transform(d['Lt']).astype(np.float32)

    def feats(d, arm):
        blocks = []
        for b in arm.split('+'):
            blocks.append(d[b] if b in ('Lt', 'Le') else sp.csr_matrix(d[b]))
        return sp.hstack(blocks).tocsr()

    arms = sys.argv[1].split(',') if len(sys.argv) > 1 else \
        ['Q', 'T', 'S', 'Lt', 'Le', 'Q+T', 'Q+S', 'Q+Lt', 'Q+Lt+T']
    seeds = range(int(sys.argv[2]) if len(sys.argv) > 2 else 5)
    results = {}
    for arm in arms:
        Xu, Xl = feats(D['unf_train'], arm), feats(D['logged_in'], arm)
        X = sp.vstack([Xu, Xl]).tocsr()
        y = np.r_[np.zeros(Xu.shape[0]), np.ones(Xl.shape[0])]
        Xt, Xe, Xa = feats(D['tournament'], arm), feats(D['unf_eval'], arm), feats(D['logged_in_all'], arm)
        rs = []
        for seed in seeds:
            tr, va = sklearn.model_selection.train_test_split(
                np.arange(len(y)), test_size=0.2, random_state=seed, stratify=y)
            p = dict(PARAMS, seed=seed)
            if X.shape[1] > 1000:
                p['feature_fraction'] = 0.5
            dtr = lgb.Dataset(X[tr], y[tr])
            dva = lgb.Dataset(X[va], y[va], reference=dtr)
            m = lgb.train(p, dtr, 500, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(20, verbose=False)])
            pv = m.predict(X[va])
            st, se, sa = m.predict(Xt), m.predict(Xe), m.predict(Xa)
            r = {'auc': sklearn.metrics.roc_auc_score(y[va], pv), 'iters': m.best_iteration,
                 'tourn_auc_vs_unf': sklearn.metrics.roc_auc_score(
                     np.r_[np.zeros(len(se)), np.ones(len(st))], np.r_[se, st])}
            for rec in (0.99, 0.95):
                th = np.percentile(st, 100 * (1 - rec))
                r[f'unf{int(rec*100)}'] = float((se >= th).mean())
                r[f'log{int(rec*100)}'] = float((sa >= th).mean())
            rs.append(r)
        agg = {k: (float(np.mean([r[k] for r in rs])), float(np.std([r[k] for r in rs])))
               for k in rs[0]}
        results[arm] = {'mean_std': agg, 'per_seed': rs}
        print(f"{arm:<10} dim={X.shape[1]:>6} AUC {agg['auc'][0]:.4f}±{agg['auc'][1]:.4f}  "
              f"tAUC {agg['tourn_auc_vs_unf'][0]:.4f}  "
              f"Unf@99 {agg['unf99'][0]:.1%}±{agg['unf99'][1]:.1%}  "
              f"Unf@95 {agg['unf95'][0]:.1%}±{agg['unf95'][1]:.1%}  "
              f"Log@95 {agg['log95'][0]:.1%}  it {agg['iters'][0]:.0f}  "
              f"{time.time()-t0:.0f}s", flush=True)

    # linear probes (no trees): does the rep linearly encode quality?
    for arm in ['Lt', 'Le', 'S']:
        Xu, Xl = feats(D['unf_train'], arm), feats(D['logged_in'], arm)
        X = sp.vstack([Xu, Xl]).tocsr(); y = np.r_[np.zeros(Xu.shape[0]), np.ones(Xl.shape[0])]
        tr, va = sklearn.model_selection.train_test_split(np.arange(len(y)), test_size=0.2,
                                                          random_state=0, stratify=y)
        X = X * (1.0 if arm == 'S' else 100.0)
        lr = sklearn.linear_model.LogisticRegression(C=0.1, max_iter=2000).fit(X[tr], y[tr])
        st = lr.decision_function(feats(D['tournament'], arm) * (1.0 if arm == 'S' else 100.0))
        se = lr.decision_function(feats(D['unf_eval'], arm) * (1.0 if arm == 'S' else 100.0))
        th99, th95 = np.percentile(st, 1), np.percentile(st, 5)
        auc = sklearn.metrics.roc_auc_score(y[va], lr.decision_function(X[va]))
        results[f'linear_{arm}'] = {'auc': auc, 'unf99': float((se >= th99).mean()),
                                   'unf95': float((se >= th95).mean())}
        print(f'linear probe {arm}: AUC {auc:.4f}  Unf@99 {(se>=th99).mean():.1%}  '
              f'Unf@95 {(se>=th95).mean():.1%}', flush=True)

    out = os.path.join(HERE, sys.argv[3] if len(sys.argv) > 3 else 'results.json')
    json.dump(results, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main()

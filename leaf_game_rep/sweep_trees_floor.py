#!/usr/bin/env python3
"""Sweep: sqrt-SVD leaf features from only the first n trees, with linear decay to a floor.

Weight per state = dt * (1 - (1 - x) * t / duration): x = 0 is the linear ramp-down to 0, x = 1 is uniform
time. Leaf shares come from the preferred win-prob model; keep the columns of its first n trees, take the
square root, SVD-32 (fit on the classifier's training games). For each (x, n): classifier on H alone and on
Q + H, 10 paired seeds, thresholds on the 2026 late-tournament holdout (fresh_check.py protocol).

usage: python leaf_game_rep/sweep_trees_floor.py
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

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from experiment import PARAMS, N  # noqa: E402
from extract import leaf_offsets  # noqa: E402

SETS = ['unf_train', 'logged_in', 'unf_eval', 'unf_fresh', 'tourn2026']
FLOORS = [0, 25, 50, 75, 100]
NTREES = [10, 25, 50, 100]
SEEDS = 10
# where each floor's leaf shares live: (cache dir, key prefix)
SRC = {0: ('cache_early', 'lin'), 25: ('cache_floor', 'lin25'), 50: ('cache_floor', 'lin50'),
       75: ('cache_floor', 'lin75'), 100: ('cache', 'Lt')}


def load_base(name):
    parts = [np.load(f) for f in sorted(glob.glob(os.path.join(HERE, 'cache', name, '*.npz')))]
    return np.concatenate([z['game_ids'] for z in parts]), np.vstack([z['Q'] for z in parts])


def load_leaf(name, floor):
    d, k = SRC[floor]
    mats, gids = [], []
    for f in sorted(glob.glob(os.path.join(HERE, d, name, '*.npz'))):
        z = np.load(f)
        mats.append(sp.csr_matrix((z[f'{k}_data'], z[f'{k}_indices'], z[f'{k}_indptr']), shape=tuple(z['shape'])))
        gids.append(z['game_ids'])
    return np.concatenate(gids), sp.vstack(mats).tocsr()


def main():
    import lightgbm
    offs = leaf_offsets(lightgbm.Booster(model_file=os.path.join(REPO, 'current_preferred_model.mdl')))
    hold = np.r_[np.load(os.path.join(HERE, 'cache', 'tournament', 'late_tournament_game_events.npz'))['game_ids'],
                 load_base('tourn2026')[0]]
    keep, base = {}, {}
    for n in SETS:
        g, q = load_base(n)
        idx = np.arange(len(g))
        if n in ('unf_train', 'logged_in'):
            idx = np.flatnonzero(~np.isin(g, hold))[:N]
        keep[n] = idx
        base[n] = {'gid': g[idx], 'Q': q[idx]}
    feats = {}  # (floor, ntrees) -> {set: H}
    for fl in FLOORS:
        L = {}
        for n in SETS:
            g, M = load_leaf(n, fl)
            assert (g[keep[n]] == base[n]['gid']).all(), (n, fl)
            L[n] = M[keep[n]].sqrt().tocsc()
        for nt in NTREES:
            cols = slice(0, int(offs[nt]))
            tr = sp.vstack([L['unf_train'][:, cols], L['logged_in'][:, cols]])
            svd = TruncatedSVD(32, random_state=0).fit(tr)
            feats[(fl, nt)] = {n: svd.transform(L[n][:, cols]).astype(np.float32) for n in SETS}
            print(f'floor {fl/100:.2f} trees {nt}: SVD explained {svd.explained_variance_ratio_.sum():.3f}', flush=True)
        del L

    y = np.r_[np.zeros(N), np.ones(N)]

    def X(n, arm):
        if arm == 'Q':
            return base[n]['Q']
        kind, fl, nt = arm
        H = feats[(fl, nt)][n]
        return H if kind == 'H' else np.hstack([base[n]['Q'], H])

    arms = ['Q'] + [(k, fl, nt) for k in ('H', 'QH') for fl in FLOORS for nt in NTREES]
    res = {}
    for seed in range(SEEDS):
        tr, va = sklearn.model_selection.train_test_split(np.arange(2 * N), test_size=0.2,
                                                          random_state=seed, stratify=y)
        for arm in arms:
            Xa = np.vstack([X('unf_train', arm), X('logged_in', arm)])
            dtr = lgb.Dataset(Xa[tr], y[tr])
            m = lgb.train(dict(PARAMS, seed=seed), dtr, 500,
                          valid_sets=[lgb.Dataset(Xa[va], y[va], reference=dtr)],
                          callbacks=[lgb.early_stopping(20, verbose=False)])
            st = m.predict(X('tourn2026', arm))
            r = {'auc': sklearn.metrics.roc_auc_score(y[va], m.predict(Xa[va]))}
            for ue in ('unf_fresh', 'unf_eval'):
                su = m.predict(X(ue, arm))
                for rec in (0.99, 0.95):
                    r[f'{ue}@{int(rec*100)}'] = float((su >= np.percentile(st, 100 * (1 - rec))).mean())
            res.setdefault(str(arm), []).append(r)
        print('seed', seed, flush=True)

    mets = ['unf_fresh@95', 'unf_fresh@99', 'unf_eval@95']
    out = {}
    print('\npass rate (%) and paired delta vs Q in pp +- SE, 10 seeds; lower is better')
    print(f"{'arm':<18} {'valAUC':>7}" + ''.join(f' {m:>21}' for m in mets))
    for arm in arms:
        rs = res[str(arm)]
        name = 'Q' if arm == 'Q' else f'{arm[0]} floor{arm[1]/100:.2f} t{arm[2]}'
        row, rec = f'{name:<18} {np.mean([r["auc"] for r in rs]):>7.4f}', {}
        for m in mets:
            v = np.array([r[m] for r in rs]) * 100
            b = np.array([r[m] for r in res['Q']]) * 100
            d = v - b
            rec[m] = [float(v.mean()), float(d.mean()), float(d.std(ddof=1) / np.sqrt(SEEDS))]
            row += f' {v.mean():6.2f}% {d.mean():+5.2f}±{rec[m][2]:.2f}'
        out[name] = rec
        print(row)
    json.dump(out, open(os.path.join(HERE, 'results_sweep_trees_floor.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()

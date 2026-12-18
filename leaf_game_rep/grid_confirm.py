#!/usr/bin/env python3
"""Confirm the pooled-grid gain at the 99% tournament-recall threshold (the one the shipped filter uses).

Arms: Q, Q + pooled counts 8x4, Q + pooled shares 8x4. 20 seeds. Per seed: pass rates at 99% / 95% recall on
fresh 2026 unfiltered games and on the older unfiltered eval set. Then the seeds are averaged into one score per
game (like the production bag ensemble) and a paired bootstrap over games (resampling both the 2026 tournament
anchor and the unfiltered games) gives intervals for the change vs Q.

usage: python leaf_game_rep/grid_confirm.py
"""
import glob
import os
import sys

import lightgbm as lgb
import numpy as np
import sklearn.metrics
import sklearn.model_selection

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from experiment import PARAMS, N  # noqa: E402
from grid_features import OUT, SETS, pooled, shares  # noqa: E402

SEEDS = 20
B = 2000

D = {}
for n in SETS:
    fs = sorted(glob.glob(os.path.join(HERE, 'cache', n, '*.npz')))
    g = np.concatenate([np.load(f)['game_ids'] for f in fs])
    Q = np.vstack([np.load(f)['Q'] for f in fs])
    gs = sorted(glob.glob(os.path.join(OUT, n, '*.npz')))
    dg = np.concatenate([np.load(f)['game_ids'] for f in gs])
    dF = np.vstack([np.load(f)['F'] for f in gs])
    pos = {x: i for i, x in enumerate(dg)}
    G = np.array([dF[pos[x]] for x in g])
    P = pooled(G, 2, 2)
    D[n] = {'gid': g, 'Q': Q, 'count': P, 'share': shares(P)}
hold = np.r_[np.load(os.path.join(HERE, 'cache', 'tournament', 'late_tournament_game_events.npz'))['game_ids'],
             D['tourn2026']['gid']]
for n in ['unf_train', 'logged_in']:
    k = np.flatnonzero(~np.isin(D[n]['gid'], hold))[:N]
    D[n] = {a: v[k] for a, v in D[n].items()}

arms = {'Q': lambda n: D[n]['Q'],
        'Q+pooled count 8x4': lambda n: np.hstack([D[n]['Q'], D[n]['count']]),
        'Q+pooled share 8x4': lambda n: np.hstack([D[n]['Q'], D[n]['share']])}
EV = ['tourn2026', 'unf_fresh', 'unf_eval']
y = np.r_[np.zeros(N), np.ones(N)]
S = {a: {e: [] for e in EV} for a in arms}
auc = {a: [] for a in arms}
for seed in range(SEEDS):
    tr, va = sklearn.model_selection.train_test_split(np.arange(2 * N), test_size=0.2, random_state=seed, stratify=y)
    for a, fx in arms.items():
        X = np.vstack([fx('unf_train'), fx('logged_in')])
        dtr = lgb.Dataset(X[tr], y[tr])
        m = lgb.train(dict(PARAMS, seed=seed), dtr, 500, valid_sets=[lgb.Dataset(X[va], y[va], reference=dtr)],
                      callbacks=[lgb.early_stopping(20, verbose=False)])
        auc[a].append(sklearn.metrics.roc_auc_score(y[va], m.predict(X[va])))
        for e in EV:
            S[a][e].append(m.predict(fx(e)))
    print('seed', seed, 'done', flush=True)


def pass_rate(st, su, rec):
    return float((su >= np.percentile(st, 100 * (1 - rec))).mean())


print(f'\nper-seed pass rates, mean and paired delta vs Q (pp, +- SE over {SEEDS} seeds); lower is better')
for a in arms:
    row = f'{a:<22} AUC {np.mean(auc[a]):.4f}'
    for ue in ('unf_fresh', 'unf_eval'):
        for rec in (.99, .95):
            v = np.array([pass_rate(S[a]['tourn2026'][i], S[a][ue][i], rec) for i in range(SEEDS)]) * 100
            b = np.array([pass_rate(S['Q']['tourn2026'][i], S['Q'][ue][i], rec) for i in range(SEEDS)]) * 100
            row += f'  {ue}@{int(rec * 100)} {v.mean():.2f}% {(v - b).mean():+.2f}±{(v - b).std(ddof=1) / np.sqrt(SEEDS):.2f}'
    print(row)

print(f'\n{SEEDS}-seed averaged scores, paired bootstrap over games ({B} draws; anchor and unfiltered both resampled)')
rng = np.random.default_rng(0)
M = {a: {e: np.mean(S[a][e], axis=0) for e in EV} for a in arms}
nt = len(M['Q']['tourn2026'])
for ue in ('unf_fresh', 'unf_eval'):
    nu = len(M['Q'][ue])
    draws = [(rng.integers(0, nt, nt), rng.integers(0, nu, nu)) for _ in range(B)]
    for rec in (.99, .95):
        base = pass_rate(M['Q']['tourn2026'], M['Q'][ue], rec)
        for a in list(arms)[1:]:
            d0 = pass_rate(M[a]['tourn2026'], M[a][ue], rec) - base
            ds = np.array([pass_rate(M[a]['tourn2026'][it], M[a][ue][iu], rec) -
                           pass_rate(M['Q']['tourn2026'][it], M['Q'][ue][iu], rec) for it, iu in draws]) * 100
            print(f'  {ue}@{int(rec * 100)} {a:<22} Q {base * 100:.2f}%  delta {d0 * 100:+.2f} pp  '
                  f'95% CI [{np.percentile(ds, 2.5):+.2f}, {np.percentile(ds, 97.5):+.2f}]  P(delta<0) {(ds < 0).mean():.2f}')

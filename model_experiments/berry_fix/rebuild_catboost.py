#!/usr/bin/env python3
"""Retrain the preferred CatBoost-54 model with the fixed berries_avail feature.

Recipe of model_experiments/future_recipe/other_boosters.py (CatBoost depth 7, lr 0.05, <=600 its,
early stopping 40 on 10% validation games chosen with default_rng(42+seed), drop_prob 0.9, symmetry
augmentation, 54 features, the frozen weights in models/catboost_599/berry_weights.json), trained on
the top-200k current quality-filtered games with every tournament holdout game excluded
(the original pre-2026-01-16 inputs are not available on this machine).
Usage (repo root): python model_experiments/berry_fix/rebuild_catboost.py OUT_DIR [--seeds 0 1 2]
Writes OUT_DIR/model_seed{s}.cbm and OUT_DIR/results.json; also scores the shipped model on the same
(fixed-feature) holdouts, plus famine states (berries_avail == 0) and old/new-version slices.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.getcwd())

import numpy as np
from catboost import CatBoostClassifier

from event_codec import read_packed_games, materialize_entries, fast_materialize_from_codec
from symmetry import swap_teams
from win_model import load_win_model

D = os.path.expanduser('~/KQ_hivemind_data')
QF = f'{D}/quality_filtered/encoded/all_games.kqg'
HOLDOUTS = {
    'tourn_old': f'{D}/late_tournament_games/encoded/all_games.kqg',
    'tourn2026': f'{D}/late_tournament_games_2026/encoded/all_games.kqg',
    'wide2026': f'{D}/late_tournament_games_2026/encoded/wide_gt7teams_last10.kqg',
}
SHIPPED = 'models/catboost_599/model.cbm'
WEIGHTS = json.load(open('models/catboost_599/berry_weights.json'))
BW = [WEIGHTS[m] for m in ('map_day', 'map_night', 'map_dusk', 'map_twilight')]


def progress(step, total, msg):
    print(f'[{step}/{total}] {msg}', flush=True)
    p = os.environ.get('CW_JOB_PROGRESS')
    if p:
        with open(p, 'a') as f:
            f.write(json.dumps({'t': time.time(), 'step': step, 'total': total, 'msg': msg}) + '\n')


def game_loss(p, y, g):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    ll = -(y * np.log(p) + (1 - y) * np.log1p(-p))
    ids, inv = np.unique(g, return_inverse=True)
    return ids, np.bincount(inv, weights=ll) / np.bincount(inv)


def state_ll(p, y):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--threads', type=int, default=24)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    total = 3 + len(a.seeds)
    ho = {}
    for name, path in HOLDOUTS.items():
        X, y, g, ts = fast_materialize_from_codec(path, berry_difficulty=True, berry_weights=BW)
        vid = {int(gid): d[0] >> 3 for gid, d in read_packed_games(path)}
        ho[name] = dict(X=X, y=y.astype(np.float64), g=g, vid=np.array([vid[int(i)] for i in g]))
        print(f'  holdout {name}: {len(np.unique(g))} games, {len(y):,} states')
    exclude = {int(i) for h in ho.values() for i in np.unique(h['g'])}
    qf = [(g, d) for g, d in read_packed_games(QF) if g not in exclude][:200_000]
    progress(1, total, f'materializing {len(qf):,} games')
    X, y, gids, _ = materialize_entries(qf, drop_state_probability=0.9, seed=42, berry_difficulty=True, berry_weights=BW)
    ids = np.unique(gids)
    print(f'  {len(y):,} states, {len(ids):,} games, famine states {(X[:, 51] == 0).sum():,}')
    progress(2, total, 'materialized')
    shipped = load_win_model(SHIPPED)
    res = {'n_games': int(len(ids)), 'n_states': int(len(y)), 'seeds': {}, 'shipped': {}}
    preds = {n: {'shipped': shipped.predict(h['X'])} for n, h in ho.items()}
    for n, h in ho.items():
        _, gl = game_loss(preds[n]['shipped'], h['y'], h['g'])
        res['shipped'][n] = float(gl.mean())
    step = 2
    for seed in a.seeds:
        t0 = time.time()
        val_ids = ids[np.random.default_rng(42 + seed).random(len(ids)) < .1]
        val = np.isin(gids, val_ids)
        def aug(X, y):
            sx, sy = swap_teams(X, y)
            return np.concatenate([X, sx]), np.concatenate([y, sy])
        Xt, yt = aug(X[~val], y[~val]); Xv, yv = aug(X[val], y[val])
        m = CatBoostClassifier(iterations=600, depth=7, learning_rate=.05, loss_function='Logloss',
                               thread_count=a.threads, random_seed=seed, allow_writing_files=False,
                               early_stopping_rounds=40)
        m.fit(Xt, yt, eval_set=(Xv, yv), verbose=100)
        m.save_model(os.path.join(a.out, f'model_seed{seed}.cbm'))
        r = {'iterations_best': int(m.best_iteration_), 'train_seconds': time.time() - t0, 'holdouts': {}}
        for n, h in ho.items():
            p = m.predict_proba(h['X'])[:, 1]
            preds[n][f'seed{seed}'] = p
            _, gl = game_loss(p, h['y'], h['g'])
            _, gs = game_loss(preds[n]['shipped'], h['y'], h['g'])
            d = gl - gs
            fam = h['X'][:, 51] == 0
            r['holdouts'][n] = {
                'game_loss': float(gl.mean()), 'delta_vs_shipped': float(d.mean()),
                'se': float(d.std(ddof=1) / np.sqrt(len(d))),
                'famine_states': int(fam.sum()),
                'famine_loss': float(state_ll(p[fam], h['y'][fam]).mean()) if fam.any() else None,
                'famine_loss_shipped': float(state_ll(preds[n]['shipped'][fam], h['y'][fam]).mean()) if fam.any() else None,
                'new_version_loss': float(state_ll(p[h['vid'] >= 12], h['y'][h['vid'] >= 12]).mean()) if (h['vid'] >= 12).any() else None,
                'new_version_loss_shipped': float(state_ll(preds[n]['shipped'][h['vid'] >= 12], h['y'][h['vid'] >= 12]).mean()) if (h['vid'] >= 12).any() else None,
            }
            print(f'seed {seed} {n}: loss {gl.mean():.5f} (shipped {gs.mean():.5f}, delta {d.mean():+.5f} +- {r["holdouts"][n]["se"]:.5f})', flush=True)
        res['seeds'][seed] = r
        step += 1
        progress(step, total, f'seed {seed} done, {m.best_iteration_} its')
        json.dump(res, open(os.path.join(a.out, 'results.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()

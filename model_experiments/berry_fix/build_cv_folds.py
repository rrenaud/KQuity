#!/usr/bin/env python3
"""Five held-out variants of the preferred CatBoost-54 model, split by game_id % 5.

Same recipe as the released `models/catboost_berryfix/model.cbm` (rebuild_catboost.py, seed 0):
top-200k current quality-filtered games with every tournament holdout excluded, drop_prob 0.9 with
materialization seed 42, 54 features with the frozen catboost_599 berry weights, symmetry
augmentation, CatBoost depth 7 / lr 0.05 / <=600 its / early stopping 40 on 10% of the training
games (default_rng(42)), random_seed 0. The only change: fold k drops every game with
game_id % 5 == k, so it trains on ~80% of the pool. For any game anywhere, the model of fold
game_id % 5 never saw it (win_model.load_cv_win_models / predict_held_out).

Usage (repo root): python model_experiments/berry_fix/build_cv_folds.py [OUT_DIR] [--folds 0 1 2 3 4]
Writes OUT_DIR/fold{k}/{model.cbm,berry_weights.json} and OUT_DIR/evaluation.json: per fold, log loss
on its held-out pool games (out of sample) and on the tournament holdouts, each next to the released
model on the same states (in sample on the pool games, out of sample on the tournaments).
"""
import argparse
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.getcwd())

import numpy as np
from catboost import CatBoostClassifier

from event_codec import read_packed_games, materialize_entries, fast_materialize_from_codec
from symmetry import swap_teams
from win_model import load_win_model, CV_FOLDS

D = os.path.expanduser('~/KQ_hivemind_data')
QF = f'{D}/quality_filtered/encoded/all_games.kqg'
HOLDOUTS = {
    'tourn_old': f'{D}/late_tournament_games/encoded/all_games.kqg',
    'tourn2026': f'{D}/late_tournament_games_2026/encoded/all_games.kqg',
    'wide2026': f'{D}/late_tournament_games_2026/encoded/wide_gt7teams_last10.kqg',
}
RELEASED = 'models/catboost_berryfix/model.cbm'
WEIGHTS_FILE = 'models/catboost_berryfix/berry_weights.json'
WEIGHTS = json.load(open(WEIGHTS_FILE))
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
    _, inv = np.unique(g, return_inverse=True)
    return np.bincount(inv, weights=ll) / np.bincount(inv)


def compare(p, p_rel, y, g):
    gl, gr = game_loss(p, y, g), game_loss(p_rel, y, g)
    d = gl - gr
    return {'games': int(len(gl)), 'states': int(len(y)), 'game_loss': float(gl.mean()),
            'released_game_loss': float(gr.mean()), 'delta_vs_released': float(d.mean()),
            'se': float(d.std(ddof=1) / np.sqrt(len(d)))}


def aug(X, y):
    sx, sy = swap_teams(X, y)
    return np.concatenate([X, sx]), np.concatenate([y, sy])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out', nargs='?', default='models/catboost_berryfix_cv')
    ap.add_argument('--folds', nargs='+', type=int, default=list(range(CV_FOLDS)))
    ap.add_argument('--threads', type=int, default=24)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    total = 2 + len(a.folds)
    ho = {}
    for name, path in HOLDOUTS.items():
        X, y, g, _ = fast_materialize_from_codec(path, berry_difficulty=True, berry_weights=BW)
        ho[name] = dict(X=X, y=y.astype(np.float64), g=g)
    exclude = {int(i) for h in ho.values() for i in np.unique(h['g'])}
    qf = [(g, d) for g, d in read_packed_games(QF) if g not in exclude][:200_000]
    progress(1, total, f'materializing {len(qf):,} games')
    X, y, gids, _ = materialize_entries(qf, drop_state_probability=0.9, seed=42,
                                        berry_difficulty=True, berry_weights=BW)
    y = y.astype(np.float64)
    fold_of = gids.astype(np.int64) % CV_FOLDS
    released = load_win_model(RELEASED)
    p_rel = released.predict(X)
    ho_rel = {n: released.predict(h['X']) for n, h in ho.items()}
    progress(2, total, f'materialized {len(y):,} states')
    ev_path = os.path.join(a.out, 'evaluation.json')
    res = json.load(open(ev_path)) if os.path.exists(ev_path) else {}
    res.update({'n_pool_games': int(len(np.unique(gids))), 'n_pool_states': int(len(y)),
                'pool_games_per_fold': {str(k): int(len(np.unique(gids[fold_of == k]))) for k in range(CV_FOLDS)},
                'folds': res.get('folds', {})})
    step = 2
    for k in a.folds:
        t0 = time.time()
        train = fold_of != k
        tg = gids[train]
        ids = np.unique(tg)
        val_ids = ids[np.random.default_rng(42).random(len(ids)) < .1]
        val = np.isin(tg, val_ids)
        Xk, yk = X[train], y[train]
        Xt, yt = aug(Xk[~val], yk[~val]); Xv, yv = aug(Xk[val], yk[val])
        m = CatBoostClassifier(iterations=600, depth=7, learning_rate=.05, loss_function='Logloss',
                               thread_count=a.threads, random_seed=0, allow_writing_files=False,
                               early_stopping_rounds=40)
        m.fit(Xt, yt, eval_set=(Xv, yv), verbose=100)
        d = os.path.join(a.out, f'fold{k}')
        os.makedirs(d, exist_ok=True)
        m.save_model(os.path.join(d, 'model.cbm'))
        shutil.copyfile(WEIGHTS_FILE, os.path.join(d, 'berry_weights.json'))
        fm = load_win_model(os.path.join(d, 'model.cbm'))
        held = ~train
        r = {'held_out': f'game_id % {CV_FOLDS} == {k}', 'train_games': int(len(ids)),
             'trees': int(m.tree_count_), 'train_seconds': time.time() - t0,
             'pool_held_out': compare(fm.predict(X[held]), p_rel[held], y[held], gids[held]),
             'holdouts': {n: compare(fm.predict(h['X']), ho_rel[n], h['y'], h['g']) for n, h in ho.items()}}
        res['folds'][str(k)] = r
        print(f'fold {k}: pool held-out {r["pool_held_out"]["game_loss"]:.5f} '
              f'(released, in-sample {r["pool_held_out"]["released_game_loss"]:.5f}); '
              + ', '.join(f'{n} {v["game_loss"]:.5f} ({v["delta_vs_released"]:+.5f})' for n, v in r['holdouts'].items()),
              flush=True)
        json.dump(res, open(ev_path, 'w'), indent=1)
        step += 1
        progress(step, total, f'fold {k} done, {m.tree_count_} trees')


if __name__ == '__main__':
    main()

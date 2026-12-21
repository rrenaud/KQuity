#!/usr/bin/env python3
"""Build the preferred CatBoost-60 win model (54 features + the 6 Nl90 history columns) and its 5 held-out folds.

Recipe of models/catboost_berryfix (model_experiments/berry_fix/rebuild_catboost.py, seed 0): top-200k
current quality-filtered games with every tournament holdout excluded, drop_prob 0.9 with materialization
seed 42 (the same states as catboost_berryfix), the frozen catboost_599 berry weights, symmetry
augmentation, CatBoost depth 7 / lr 0.05 / early stopping 40 on 10% of the training games
(default_rng(42)), random_seed 0. Two changes: the 6 history columns of history_features.py
(materialize_entries(history=True)), and the iteration cap goes from 600 to 4000 (the 54-feature model
stopped at the 600 cap; in the 5-fold study the Nl90 arm early-stopped at 900-1250 rounds).
A 54-feature control with the same 4000 cap ("cb54_4k") separates the cap's effect from the features'.

  OUT/catboost_nl90/model.cbm             full pool
  OUT/catboost_nl90_cv/fold{k}/model.cbm  without game_id % 5 == k
  OUT/catboost_nl90/evaluation.json       per model: per-game log loss on the tournament holdouts (and, for
                                          folds, on their held-out pool games) next to the released
                                          catboost_berryfix (or its matching fold) on the same states
Usage (repo root): python model_experiments/history_nl90/build_nl90.py [--out models] [--threads 24]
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
RELEASED_CV = 'models/catboost_berryfix_cv/fold{k}/model.cbm'
WEIGHTS_FILE = 'models/catboost_berryfix/berry_weights.json'
WEIGHTS = json.load(open(WEIGHTS_FILE))
BW = [WEIGHTS[m] for m in ('map_day', 'map_night', 'map_dusk', 'map_twilight')]
MAX_ITERS = 4000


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


def compare(p, p_ref, y, g):
    gl, gr = game_loss(p, y, g), game_loss(p_ref, y, g)
    d = gl - gr
    return {'games': int(len(gl)), 'states': int(len(y)), 'game_loss': float(gl.mean()),
            'ref_game_loss': float(gr.mean()), 'delta_vs_ref': float(d.mean()),
            'se': float(d.std(ddof=1) / np.sqrt(len(d)))}


def aug(X, y):
    sx, sy = swap_teams(X, y)
    return np.concatenate([X, sx]), np.concatenate([y, sy])


def fit(X, y, gids, threads):
    ids = np.unique(gids)
    val = np.isin(gids, ids[np.random.default_rng(42).random(len(ids)) < .1])
    Xt, yt = aug(X[~val], y[~val]); Xv, yv = aug(X[val], y[val])
    m = CatBoostClassifier(iterations=MAX_ITERS, depth=7, learning_rate=.05, loss_function='Logloss',
                           thread_count=threads, random_seed=0, allow_writing_files=False,
                           early_stopping_rounds=40)
    m.fit(Xt, yt, eval_set=(Xv, yv), verbose=200)
    return m, int(len(ids))


def save(m, d):
    os.makedirs(d, exist_ok=True)
    m.save_model(os.path.join(d, 'model.cbm'))
    shutil.copyfile(WEIGHTS_FILE, os.path.join(d, 'berry_weights.json'))
    return load_win_model(os.path.join(d, 'model.cbm'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='models')
    ap.add_argument('--threads', type=int, default=24)
    ap.add_argument('--folds', nargs='+', type=int, default=list(range(CV_FOLDS)))
    ap.add_argument('--max-games', type=int, default=200_000, help='pool size (smaller only for smoke tests)')
    a = ap.parse_args()
    full_dir = os.path.join(a.out, 'catboost_nl90')
    cv_dir = os.path.join(a.out, 'catboost_nl90_cv')
    os.makedirs(full_dir, exist_ok=True)
    total = 4 + len(a.folds)
    ho = {}
    for name, path in HOLDOUTS.items():
        X, y, g, _ = fast_materialize_from_codec(path, berry_difficulty=True, berry_weights=BW, history=True)
        ho[name] = dict(X=X, y=y.astype(np.float64), g=g)
        print(f'  holdout {name}: {len(np.unique(g))} games, {len(y):,} states', flush=True)
    exclude = {int(i) for h in ho.values() for i in np.unique(h['g'])}
    qf = [(g, d) for g, d in read_packed_games(QF) if g not in exclude][:a.max_games]
    progress(1, total, f'materializing {len(qf):,} games')
    X, y, gids, _ = materialize_entries(qf, drop_state_probability=0.9, seed=42,
                                        berry_difficulty=True, berry_weights=BW, history=True)
    del qf
    y = y.astype(np.float64)
    fold_of = gids.astype(np.int64) % CV_FOLDS
    released = load_win_model(RELEASED)
    ho_rel = {n: released.predict(h['X'][:, :54]) for n, h in ho.items()}
    progress(2, total, f'materialized {len(y):,} states')
    ev_path = os.path.join(full_dir, 'evaluation.json')
    res = json.load(open(ev_path)) if os.path.exists(ev_path) else {}
    res.update({'n_pool_games': int(len(np.unique(gids))), 'n_pool_states': int(len(y)),
                'max_iterations': MAX_ITERS, 'reference': RELEASED})

    def record(key, m, wm, n_games, t0, cols, extra=None):
        r = {'train_games': n_games, 'trees': int(m.tree_count_), 'train_seconds': time.time() - t0,
             'holdouts': {n: compare(wm.predict(h['X'][:, cols]), ho_rel[n], h['y'], h['g']) for n, h in ho.items()}}
        r.update(extra or {})
        res[key] = r
        json.dump(res, open(ev_path, 'w'), indent=1)
        print(f'{key}: {r["trees"]} trees; ' + ', '.join(
            f'{n} {v["game_loss"]:.5f} ({v["delta_vs_ref"]:+.5f} +- {v["se"]:.5f})' for n, v in r['holdouts'].items()),
            flush=True)

    t0 = time.time()
    m, n = fit(X, y, gids, a.threads)
    record('full', m, save(m, full_dir), n, t0, slice(None))
    progress(3, total, f'full model, {m.tree_count_} trees')
    t0 = time.time()
    m, n = fit(X[:, :54], y, gids, a.threads)
    record('control_cb54_4k', m, save(m, 'model_experiments/history_nl90/cb54_4k'), n, t0, slice(0, 54))
    progress(4, total, f'54-feature control, {m.tree_count_} trees')
    step = 4
    for k in a.folds:
        t0 = time.time()
        train = fold_of != k
        m, n = fit(X[train], y[train], gids[train], a.threads)
        fm = save(m, os.path.join(cv_dir, f'fold{k}'))
        held = ~train
        ref = load_win_model(RELEASED_CV.format(k=k))
        record(f'fold{k}', m, fm, n, t0, slice(None), {
            'held_out': f'game_id % {CV_FOLDS} == {k}',
            'pool_held_out': compare(fm.predict(X[held]), ref.predict(X[held][:, :54]), y[held], gids[held]),
            'pool_held_out_ref': RELEASED_CV.format(k=k)})
        print(f'  fold {k} pool held-out vs catboost_berryfix_cv fold{k}: '
              f'{res[f"fold{k}"]["pool_held_out"]["delta_vs_ref"]:+.5f} +- {res[f"fold{k}"]["pool_held_out"]["se"]:.5f}',
              flush=True)
        step += 1
        progress(step, total, f'fold {k} done, {m.tree_count_} trees')


if __name__ == '__main__':
    main()

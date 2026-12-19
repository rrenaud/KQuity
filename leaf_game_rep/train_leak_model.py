#!/usr/bin/env python3
"""Leakage control: a win-probability model that never saw the quality classifier's games.

Trains with the preferred recipe (90% state drop, symmetry augmentation, 100 leaves / 100 trees) on
unfiltered shards [0-9][0-9][56] (disjoint from the classifier's X00-X03 train/eval shards and the
fresh 10x2/10x3 set), dropping every game with any login (the classifier's positives come from the
logged-in pool) and every tournament holdout game. Output: leaf_game_rep/leak_model.mdl
"""
import csv
import glob
import gzip
import os
import sys
from multiprocessing import Pool

import lightgbm as lgb
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
from fast_materialize import fast_materialize  # noqa: E402
from symmetry import swap_teams  # noqa: E402

OUT = os.path.join(HERE, 'leak_model.mdl')


def game_ids(path):
    with gzip.open(path, 'rt') as f:
        r = csv.reader(f); next(r)
        return {int(row[-1]) for row in r}


def mat(path):
    X, y, g, _ = fast_materialize(path, drop_state_probability=0.9)
    keep = ~np.isin(g, EXCLUDE)
    return X[keep], y[keep], len(set(g[keep]))


def init(ex):
    global EXCLUDE
    EXCLUDE = ex


if __name__ == '__main__':
    os.chdir(REPO)
    with Pool(4) as pool:
        li = set().union(*pool.map(game_ids, sorted(glob.glob('logged_in_games/gameevents_*.csv.gz'))))
    hold = set(np.load(os.path.join(HERE, 'cache', 'tournament', 'late_tournament_game_events.npz'))['game_ids'])
    hold |= {int(x) for x in open(os.path.join(REPO, '..', 'KQ_hivemind_data', 'late_tournament_games_2026',
                                               'wide_gt7teams_last10_game_ids.txt')) if x.strip()}
    ex = np.array(sorted(li | hold), dtype=np.int64)
    print(f'excluding {len(li)} logged-in + {len(hold)} tournament games', flush=True)
    shards = sorted(glob.glob('unfiltered_partitioned/gameevents_[0-9][0-9][56].csv.gz'))
    with Pool(4, initializer=init, initargs=(ex,)) as pool:
        parts = pool.map(mat, shards)
    X = np.vstack([p[0] for p in parts]); y = np.concatenate([p[1] for p in parts])
    print(f'{len(shards)} shards, {sum(p[2] for p in parts)} games, {len(y)} states', flush=True)
    Xs, ys = swap_teams(X, y)
    X, y = np.vstack([X, Xs]), np.concatenate([y, ys])
    m = lgb.train({'num_leaves': 100, 'objective': 'binary', 'metric': 'binary_logloss',
                   'boosting': 'gbdt', 'verbose': 0}, lgb.Dataset(X, y), num_boost_round=100)
    m.save_model(OUT)
    print('saved', OUT)

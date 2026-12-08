#!/usr/bin/env python3
"""How much training data is the pregame rating worth?

Trains the win-probability model with and without the pregame Weng-Lin logit on random
subsets of every logged-in game before --test-start (late tournament games excluded), at
several sizes, and scores both on the same test games:

  rated    test-period games KQTrueSkill rates (5+ logins or an inferred tournament lineup)
  all_li   every test-period logged-in game

The logit comes from player_ratings/pregame_ratings_wl_all.parquet (progressive Weng-Lin,
with 1-4-login games predicted but never learned from), so every logged-in game has one.
Model capacity grows with data size as in model_experiments/combined_li_qf (SCALING_SCHEDULE).
States: --state-drop of each game's states are dropped, train and test alike.
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import lightgbm as lgb
import numpy as np
import pandas as pd

from event_codec import materialize_entries, read_packed_games
from rating_features_experiment import LI_PATH, LT_IDS, log_loss
from symmetry import swap_teams

# (games, num_leaves, num_trees), as in combined_scaling_experiment.SCALING_SCHEDULE
SCHEDULE = [(1000, 15, 25), (2000, 15, 25), (5000, 35, 35), (10000, 50, 50), (20000, 50, 50),
            (50000, 75, 75), (None, 100, 100)]  # None = the whole pool


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ratings', default='player_ratings/pregame_ratings_wl_all.parquet')
    ap.add_argument('--test-start', default='2025-01-01')
    ap.add_argument('--state-drop', type=float, default=0.8)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--out', default='player_ratings/results_rating_vs_data.json')
    args = ap.parse_args()

    t0 = time.time()
    rt = pd.read_parquet(args.ratings).set_index('game_id')
    holdout = {int(x) for x in open(LT_IDS).read().split()}
    entries = [(g, e) for g, e in read_packed_games(LI_PATH) if g in rt.index and g not in holdout]
    X, y, gids, ts = materialize_entries(sorted(entries), drop_state_probability=args.state_drop)
    del entries
    logit = rt.loc[gids, 'skill_logit_blue'].to_numpy(np.float32)
    start = pd.DatetimeIndex(rt.loc[gids, 'start'])
    src = rt.loc[gids, 'source'].to_numpy()
    is_test = start >= pd.Timestamp(args.test_start, tz='UTC')
    print(f'{len(np.unique(gids)):,} games, {len(y):,} states ({time.time() - t0:.0f}s)', flush=True)

    def aug(m: np.ndarray) -> dict[str, np.ndarray]:
        Xs, ys = swap_teams(X[m], y[m])
        return dict(X=np.concatenate([X[m], Xs]), y=np.concatenate([y[m], ys]),
                    L=np.concatenate([logit[m], -logit[m]])[:, None], gids=np.concatenate([gids[m], gids[m]]))

    tests = {'rated': aug(is_test & (src != 'predict_only')), 'all_li': aug(is_test)}
    pool = np.unique(gids[~is_test])
    for k, s in tests.items():
        print(f'  test {k}: {len(np.unique(s["gids"])):,} games', flush=True)
    print(f'  train pool: {len(pool):,} games', flush=True)

    runs = []
    for n, leaves, trees in SCHEDULE:
        n_games = len(pool) if n is None else n
        for seed in range(args.seeds if n_games < 50000 else min(args.seeds, 2)):
            pick = np.random.default_rng(seed).choice(pool, n_games, replace=False)
            tr = aug(np.isin(gids, pick))
            row = {'n_games': int(n_games), 'seed': seed, 'leaves': leaves, 'trees': trees}
            for variant in ('base', 'logit'):
                Xtr = tr['X'] if variant == 'base' else np.hstack([tr['X'], tr['L']])
                params = {'objective': 'binary', 'num_leaves': leaves, 'bagging_fraction': 0.8, 'bagging_freq': 1,
                          'seed': seed, 'verbose': -1, 'num_threads': os.cpu_count()}
                model = lgb.train(params, lgb.Dataset(Xtr, tr['y']), num_boost_round=trees)
                for k, s in tests.items():
                    Xte = s['X'] if variant == 'base' else np.hstack([s['X'], s['L']])
                    row[f'{k}_{variant}'] = float(log_loss(np.asarray(model.predict(Xte)), s['y']).mean())
            runs.append(row)
            print(f"{n_games:>7,} games seed {seed}: rated base {row['rated_base']:.4f} logit {row['rated_logit']:.4f} | "
                  f"all_li base {row['all_li_base']:.4f} logit {row['all_li_logit']:.4f} ({time.time() - t0:.0f}s)",
                  flush=True)
            with open(args.out, 'w') as fh:
                json.dump({'args': vars(args), 'runs': runs}, fh, indent=1)

    df = pd.DataFrame(runs)
    summary = df.groupby('n_games')[[c for c in df.columns if c.endswith(('_base', '_logit'))]].agg(['mean', 'std'])
    print('\n' + summary.round(4).to_string())
    print(f'wrote {args.out} ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()

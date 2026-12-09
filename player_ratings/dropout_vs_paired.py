#!/usr/bin/env python3
"""Multi-seed head-to-head: random rating dropout vs paired symmetry masking.

Both hide the pregame logit on half the training rows:
  dropout  hidden on both symmetry copies of a random 50% of training games
  paired   hidden on one of each game's two symmetry copies (coin flip per game picks which)

Each seed redraws the mask and the LightGBM seed. Per seed, both models are scored on the
test games (rating present and hidden) and the late-tournament holdout. Reported: per-seed log
loss, the mean and std over seeds of paired - dropout, and a 95% CI over games (paired bootstrap)
on the seed-averaged predictions.

Decision rule, fixed before running: paired is kept only if, on test with the rating present,
paired - dropout has a 95% CI entirely below 0 and, with the rating hidden, its CI is not
entirely above 0.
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
from rating_features_experiment import LI_PATH, LT_IDS, LT_PATH, boot_ci, log_loss
from symmetry import swap_teams


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ratings', default='player_ratings/pregame_ratings_progressive.parquet')
    ap.add_argument('--test-start', default='2025-01-01')
    ap.add_argument('--train-drop', type=float, default=0.5)
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--out', default='player_ratings/results_dropout_vs_paired.json')
    args = ap.parse_args()

    t0 = time.time()
    rt = pd.read_parquet(args.ratings).set_index('game_id')
    holdout = {int(x) for x in open(LT_IDS).read().split()}
    entries = {g: e for g, e in read_packed_games(LI_PATH) if g in rt.index}
    entries.update({g: e for g, e in read_packed_games(LT_PATH) if g in rt.index})
    X, y, gids, _ = materialize_entries(sorted(entries.items()))
    del entries
    logit = rt.loc[gids, 'skill_logit_blue'].to_numpy(np.float32)
    start = pd.DatetimeIndex(rt.loc[gids, 'start'])
    is_hold = np.isin(gids, list(holdout))
    test_start = pd.Timestamp(args.test_start, tz='UTC')
    is_train = (start < test_start) & ~is_hold & (np.random.default_rng(42).random(len(y)) >= args.train_drop)
    print(f'{len(np.unique(gids)):,} games, {len(y):,} states ({time.time() - t0:.0f}s)', flush=True)

    def aug(m: np.ndarray) -> dict[str, np.ndarray]:
        Xs, ys = swap_teams(X[m], y[m])
        return dict(X=np.concatenate([X[m], Xs]), y=np.concatenate([y[m], ys]),
                    L=np.concatenate([logit[m], -logit[m]])[:, None], gids=np.concatenate([gids[m], gids[m]]))

    tr = aug(is_train)
    del X
    n = len(tr['y']) // 2  # rows i and i + n are a game state and its swapped copy
    games, inv = np.unique(tr['gids'][:n], return_inverse=True)
    evs = {'test': aug((start >= test_start) & ~is_hold), 'holdout': aug(is_hold)}

    preds: dict[str, dict[str, list[np.ndarray]]] = {}
    seed_rows = []
    for seed in range(args.seeds):
        coin = np.random.default_rng(1000 + seed).random(len(games)) < 0.5
        hide_drop = np.concatenate([coin[inv], coin[inv]])           # both copies of half the games
        hide_pair = np.concatenate([coin[inv], ~coin[inv]])          # one copy of every game
        row: dict[str, object] = {'seed': seed}
        for name, hide in (('dropout', hide_drop), ('paired', hide_pair)):
            L = tr['L'].copy()
            L[hide] = np.nan
            params = {'objective': 'binary', 'num_leaves': 100, 'bagging_fraction': 0.8, 'bagging_freq': 1,
                      'seed': seed, 'verbose': -1, 'num_threads': os.cpu_count()}
            model = lgb.train(params, lgb.Dataset(np.hstack([tr['X'], L]), tr['y']), num_boost_round=100)
            for ev, s in evs.items():
                for mode, Le in (('present', s['L']), ('hidden', np.full_like(s['L'], np.nan))):
                    p = np.asarray(model.predict(np.hstack([s['X'], Le])))
                    preds.setdefault(f'{ev}|{mode}', {}).setdefault(name, []).append(p)
                    row[f'{ev}|{mode}|{name}'] = float(log_loss(p, s['y']).mean())
        seed_rows.append(row)
        print(f"seed {seed}: test present dropout {row['test|present|dropout']:.5f} paired {row['test|present|paired']:.5f}"
              f" | hidden dropout {row['test|hidden|dropout']:.5f} paired {row['test|hidden|paired']:.5f}"
              f" ({time.time() - t0:.0f}s)", flush=True)

    summary = {}
    print(f"\n{'eval':18s} {'dropout':>8s} {'paired':>8s}  {'paired-dropout: seeds mean±std':>32s}  95% CI over games")
    for key, by in preds.items():
        ev = key.split('|')[0]
        yv, gv = evs[ev]['y'], evs[ev]['gids']
        pd_, pp = np.mean(by['dropout'], axis=0), np.mean(by['paired'], axis=0)
        ci = boot_ci(log_loss(pp, yv) - log_loss(pd_, yv), gv)
        per_seed = np.array([r[f'{key}|paired'] - r[f'{key}|dropout'] for r in seed_rows])
        summary[key] = {'dropout': float(log_loss(pd_, yv).mean()), 'paired': float(log_loss(pp, yv).mean()),
                        'diff_ci': ci, 'per_seed_diff_mean': float(per_seed.mean()),
                        'per_seed_diff_std': float(per_seed.std(ddof=1)), 'paired_wins_seeds': int((per_seed < 0).sum())}
        s = summary[key]
        print(f"{key:18s} {s['dropout']:8.5f} {s['paired']:8.5f}  {per_seed.mean():+.5f} ± {per_seed.std(ddof=1):.5f}"
              f" ({s['paired_wins_seeds']}/{len(per_seed)} seeds)  {ci[0]:+.5f} [{ci[1]:+.5f}, {ci[2]:+.5f}]")

    keep = summary['test|present']['diff_ci'][2] < 0 and summary['test|hidden']['diff_ci'][1] <= 0
    print(f"\ndecision: {'keep paired' if keep else 'remove paired'}")
    with open(args.out, 'w') as fh:
        json.dump({'args': vars(args), 'seeds': seed_rows, 'summary': summary, 'keep_paired': keep}, fh, indent=1)
    print(f'wrote {args.out} ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()

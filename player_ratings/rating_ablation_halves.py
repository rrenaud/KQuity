#!/usr/bin/env python3
"""Pregame rating gain by game half, and with the rating hidden at evaluation time.

Same split as rating_features_experiment.py (train: rated games before --test-start; test: rated
games from then on; late tournament games as a holdout), using progressive KQTrueSkill ratings.

Trained models:
  base      the 52 in-game features
  rating    52 + pregame logit
  dropout   52 + pregame logit, hidden (NaN) for a random --dropout share of training games,
            so the model learns what to do without one
  paired    52 + pregame logit, shown on one of each game's two symmetry-augmented copies and
            hidden on the other (which copy keeps it is random per game): every game is seen
            with and without the rating, on otherwise identical states

Evaluations, each split into the first and second half of every game (by elapsed time
relative to that game's length):
  base                  base model
  rating                rating model, true logit
  rating, logit=0       rating model told the teams are even
  rating, logit=NaN     rating model with the logit missing
  dropout               dropout model, true logit
  dropout, logit=NaN    dropout model with the logit missing
  paired                paired model, true logit
  paired, logit=NaN     paired model with the logit missing
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from event_codec import materialize_entries, read_packed_games
from rating_features_experiment import (LI_PATH, LT_IDS, LT_PATH, boot_ci, log_loss, predict_bagged,
                                        train_bagged)
from symmetry import swap_teams


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ratings', default='player_ratings/pregame_ratings_progressive.parquet')
    ap.add_argument('--test-start', default='2025-01-01')
    ap.add_argument('--train-drop', type=float, default=0.5)
    ap.add_argument('--dropout', type=float, default=0.5)
    ap.add_argument('--seeds', type=int, default=2)
    ap.add_argument('--out', default='player_ratings/results_ablation_halves.json')
    args = ap.parse_args()

    t0 = time.time()
    rt = pd.read_parquet(args.ratings).set_index('game_id')
    holdout = {int(x) for x in open(LT_IDS).read().split()}
    entries = {g: e for g, e in read_packed_games(LI_PATH) if g in rt.index}
    entries.update({g: e for g, e in read_packed_games(LT_PATH) if g in rt.index})
    X, y, gids, ts = materialize_entries(sorted(entries.items()))
    del entries
    logit = rt.loc[gids, 'skill_logit_blue'].to_numpy(np.float32)
    start = pd.DatetimeIndex(rt.loc[gids, 'start'])
    # Game length = time of its last state; first half = states before half of that.
    game_len = pd.Series(ts).groupby(gids).transform('max').to_numpy()
    second_half = ts >= 0.5 * game_len
    is_hold = np.isin(gids, list(holdout))
    test_start = pd.Timestamp(args.test_start, tz='UTC')
    rng = np.random.default_rng(42)
    is_train = (start < test_start) & ~is_hold & (rng.random(len(y)) >= args.train_drop)
    print(f'{len(np.unique(gids)):,} games, {len(y):,} states ({time.time() - t0:.0f}s)', flush=True)

    def aug(m: np.ndarray) -> dict[str, np.ndarray]:
        Xs, ys = swap_teams(X[m], y[m])
        return dict(X=np.concatenate([X[m], Xs]), y=np.concatenate([y[m], ys]),
                    L=np.concatenate([logit[m], -logit[m]])[:, None],
                    gids=np.concatenate([gids[m], gids[m]]), half2=np.concatenate([second_half[m]] * 2))

    tr = aug(is_train)
    # Hide the logit for a random share of training *games* (both swapped copies of a game together).
    hide_games = set(np.unique(tr['gids'])[np.random.default_rng(7).random(len(np.unique(tr['gids']))) < args.dropout])
    L_drop = tr['L'].copy()
    L_drop[np.isin(tr['gids'], list(hide_games))] = np.nan

    # Paired: per game, a coin decides whether the original or the swapped copy keeps the logit.
    # aug() stacks [originals; swapped copies], so row i and row i + n are the two copies.
    n = len(tr['y']) // 2
    keep_orig = np.random.default_rng(11).random(len(np.unique(tr['gids']))) < 0.5
    keep_orig = dict(zip(np.unique(tr['gids']), keep_orig))
    ko = np.array([keep_orig[g] for g in tr['gids'][:n]])
    L_pair = tr['L'].copy()
    L_pair[:n][~ko] = np.nan
    L_pair[n:][ko] = np.nan

    models = {
        'base': train_bagged(tr['X'], tr['y'], args.seeds, 100, 100),
        'rating': train_bagged(np.hstack([tr['X'], tr['L']]), tr['y'], args.seeds, 100, 100),
        'dropout': train_bagged(np.hstack([tr['X'], L_drop]), tr['y'], args.seeds, 100, 100),
        'paired': train_bagged(np.hstack([tr['X'], L_pair]), tr['y'], args.seeds, 100, 100),
    }
    print(f'trained ({time.time() - t0:.0f}s)', flush=True)

    results: dict[str, object] = {'args': vars(args)}
    for ev, m in (('test', (start >= test_start) & ~is_hold), ('holdout', is_hold)):
        s = aug(m)
        Xe, L = s['X'], s['L']
        evals = {
            'base': predict_bagged(models['base'], Xe)[0],
            'rating': predict_bagged(models['rating'], np.hstack([Xe, L]))[0],
            'rating, logit=0': predict_bagged(models['rating'], np.hstack([Xe, np.zeros_like(L)]))[0],
            'rating, logit=NaN': predict_bagged(models['rating'], np.hstack([Xe, np.full_like(L, np.nan)]))[0],
            'dropout': predict_bagged(models['dropout'], np.hstack([Xe, L]))[0],
            'dropout, logit=NaN': predict_bagged(models['dropout'], np.hstack([Xe, np.full_like(L, np.nan)]))[0],
            'paired': predict_bagged(models['paired'], np.hstack([Xe, L]))[0],
            'paired, logit=NaN': predict_bagged(models['paired'], np.hstack([Xe, np.full_like(L, np.nan)]))[0],
        }
        base_ll = log_loss(evals['base'], s['y'])
        res: dict[str, object] = {'n_games': int(len(np.unique(s['gids'])))}
        print(f"\n== {ev}: {res['n_games']:,} games ==")
        print(f"{'eval':20s} {'half':6s} {'LL':>7s} {'acc':>6s}  dLL vs base [95% CI]")
        for name, p in evals.items():
            ll = log_loss(p, s['y'])
            for half, hm in (('all', np.ones(len(ll), bool)), ('first', ~s['half2']), ('second', s['half2'])):
                r = {'log_loss': float(ll[hm].mean()), 'accuracy': float(((p[hm] > 0.5) == s['y'][hm]).mean())}
                if name != 'base':
                    r['diff_vs_base'] = boot_ci(ll[hm] - base_ll[hm], s['gids'][hm])
                res[f'{name} | {half}'] = r
                d = r.get('diff_vs_base')
                ds = f'{d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]' if d else ''
                print(f"{name:20s} {half:6s} {r['log_loss']:7.4f} {r['accuracy']:6.3f}  {ds}")
        results[ev] = res
    with open(args.out, 'w') as fh:
        json.dump(results, fh, indent=1)
    print(f'wrote {args.out} ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()

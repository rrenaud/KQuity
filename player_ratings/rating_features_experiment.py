#!/usr/bin/env python3
"""A/B: does adding KQTrueSkill pregame player ratings improve the win-probability model?

Data: every game in KQTrueSkill's rating stream (fully logged-in, 5-9 logged-in seats with
the rest as the cabinet's unknown player, and inferred tournament lineups) that has an
event log in logged_in_games/ or late_tournament_games/. Pregame ratings come from
player_ratings/kqtrueskill_pregame.py.

Split (chronological): train on games before --test-start, test on games from then on.
Late tournament games (late_tournament_games/) are never trained on and are scored as a
separate holdout. All rows are symmetry augmented (blue/gold swap) for training and scoring.

Variants:
  base        the 52 in-game features
  logit       52 + the rater's pregame skill logit (1 number per game)
  ratings     52 + logit, queen mu, drone mu sum, team sigma, least-experienced seat (9)
  prod        current_preferred_model.mdl as is (trained on 200K quality-filtered games;
              its training set overlaps the test games, so it is optimistic)
  prod+logit  logistic stack of prod's logit and the pregame logit (and its interaction
              with game time), fit on the training rows

Each LightGBM variant is trained with --seeds bagged seeds and the seeds' predictions are
averaged. Differences vs base get a 95% CI from a bootstrap over test games (paired).
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import lightgbm as lgb
import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.linear_model import LogisticRegression

from event_codec import materialize_entries, read_packed_games
from symmetry import swap_teams

LI_PATH = 'logged_in_games/encoded/all_games.kqg'
LT_PATH = 'late_tournament_games/encoded/all_games.kqg'
LT_IDS = 'late_tournament_games/late_tournament_game_events_game_ids.txt'
PROD_MODEL = 'current_preferred_model.mdl'

RATING_NAMES = [
    'skill_logit_blue',
    'blue_queen_mu', 'gold_queen_mu',
    'blue_drones_mu', 'gold_drones_mu',
    'blue_team_sigma', 'gold_team_sigma',
    'blue_min_log_games', 'gold_min_log_games',
]
# Blue/gold swap for the rating block: negate the logit, swap each blue/gold pair.
RATING_PERM = [0, 2, 1, 4, 3, 6, 5, 8, 7]
RATING_SIGN = np.array([-1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.float32)

TIME_BINS = [5, 30, 60, 90, 120, 180, 300, np.inf]


def rating_table(path: str) -> pd.DataFrame:
    """Per-game rating features (blue perspective), indexed by game_id."""
    r = pd.read_parquet(path)
    drones = [f'drone{i}' for i in range(1, 5)]
    out = pd.DataFrame(index=r['game_id'].to_numpy())
    out['skill_logit_blue'] = r['skill_logit_blue'].to_numpy()
    for side in ('blue', 'gold'):
        out[f'{side}_queen_mu'] = r[f'{side}_queen_mu'].to_numpy()
        out[f'{side}_drones_mu'] = r[[f'{side}_{d}_mu' for d in drones]].sum(axis=1).to_numpy()
        # Team sigma as the rater sees it: queen weight 2 on the queen's variance.
        var = 4 * r[f'{side}_queen_sigma'] ** 2 + sum(r[f'{side}_{d}_sigma'] ** 2 for d in drones)
        out[f'{side}_team_sigma'] = np.sqrt(var).to_numpy()
        games = r[[f'{side}_{s}_games' for s in ['queen'] + drones]].min(axis=1)
        out[f'{side}_min_log_games'] = np.log1p(games).to_numpy()
    out['start'] = r['start'].to_numpy()
    out['source'] = r['source'].to_numpy()
    return out[RATING_NAMES + ['start', 'source']]


def sym_augment(X: npt.NDArray[np.float32], y: npt.NDArray[np.int8],
                R: npt.NDArray[np.float32]) -> tuple[npt.NDArray[np.float32], ...]:
    """Swap teams on the 52 in-game features and the rating block together."""
    Xs, ys = swap_teams(X, y)
    Rs = R[:, RATING_PERM] * RATING_SIGN
    return (np.concatenate([X, Xs]), np.concatenate([y, ys]), np.concatenate([R, Rs]))


def log_loss(p: npt.NDArray[np.float64], y: npt.NDArray[np.int8]) -> npt.NDArray[np.float64]:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def per_game_mean(values: npt.NDArray[np.float64], gids: npt.NDArray[np.int64]) -> tuple[
        npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    uniq, inv = np.unique(gids, return_inverse=True)
    sums = np.bincount(inv, weights=values)
    counts = np.bincount(inv).astype(np.float64)
    return uniq, sums, counts


def boot_ci(diff: npt.NDArray[np.float64], gids: npt.NDArray[np.int64],
            n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Mean row-level difference and 95% CI, resampling whole games."""
    _, sums, counts = per_game_mean(diff, gids)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    boots = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return float(sums.sum() / counts.sum()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def train_bagged(X: npt.NDArray[np.float32], y: npt.NDArray[np.int8], seeds: int,
                 num_leaves: int, num_trees: int) -> list[lgb.Booster]:
    models = []
    for s in range(seeds):
        params = {'objective': 'binary', 'metric': 'binary_logloss', 'num_leaves': num_leaves,
                  'bagging_fraction': 0.8, 'bagging_freq': 1, 'seed': s, 'verbose': -1,
                  'num_threads': os.cpu_count()}
        models.append(lgb.train(params, lgb.Dataset(X, y), num_boost_round=num_trees))
    return models


def predict_bagged(models: list[lgb.Booster], X: npt.NDArray[np.float32]) -> tuple[
        npt.NDArray[np.float64], list[npt.NDArray[np.float64]]]:
    per_seed = [np.asarray(m.predict(X)) for m in models]
    return np.mean(per_seed, axis=0), per_seed


def summarize(name: str, p: npt.NDArray[np.float64], y: npt.NDArray[np.int8],
              ts: npt.NDArray[np.float32]) -> dict[str, object]:
    ll = log_loss(p, y)
    bins = np.digitize(ts, TIME_BINS[1:-1])
    return {
        'log_loss': float(ll.mean()),
        'accuracy': float(((p > 0.5) == y).mean()),
        'brier': float(((p - y) ** 2).mean()),
        'bin_log_loss': [float(ll[bins == b].mean()) if (bins == b).any() else None
                         for b in range(len(TIME_BINS) - 1)],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ratings', default='player_ratings/pregame_ratings.parquet')
    ap.add_argument('--test-start', default='2025-01-01')
    ap.add_argument('--train-start', default=None, help='drop training games before this date')
    ap.add_argument('--train-drop', type=float, default=0.5,
                    help='fraction of training states dropped (states within a game are highly correlated)')
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--num-leaves', type=int, default=100)
    ap.add_argument('--num-trees', type=int, default=100)
    ap.add_argument('--out', default='player_ratings/results.json')
    args = ap.parse_args()

    t0 = time.time()
    rt = rating_table(args.ratings)
    holdout_ids = {int(x) for x in open(LT_IDS).read().split()}
    rated = set(rt.index)

    entries = {gid: enc for gid, enc in read_packed_games(LI_PATH) if gid in rated}
    for gid, enc in read_packed_games(LT_PATH):
        if gid in rated:
            entries[gid] = enc
    print(f'{len(entries):,} rated games with event logs ({time.time() - t0:.0f}s)')

    X, y, gids, ts = materialize_entries(sorted(entries.items()))
    print(f'{len(y):,} states ({time.time() - t0:.0f}s)')
    R = rt.loc[gids, RATING_NAMES].to_numpy(np.float32)
    start = pd.DatetimeIndex(rt.loc[gids, 'start'])
    source = rt.loc[gids, 'source'].to_numpy()

    is_hold = np.isin(gids, list(holdout_ids))
    test_start = pd.Timestamp(args.test_start, tz='UTC')
    is_test = (start >= test_start) & ~is_hold
    is_train = (start < test_start) & ~is_hold
    if args.train_start:
        is_train &= start >= pd.Timestamp(args.train_start, tz='UTC')
    rng = np.random.default_rng(42)
    is_train &= rng.random(len(y)) >= args.train_drop

    splits = {}
    for name, m in (('train', is_train), ('test', is_test), ('holdout', is_hold)):
        Xa, ya, Ra = sym_augment(X[m], y[m], R[m])
        splits[name] = dict(X=Xa, y=ya, R=Ra, gids=np.concatenate([gids[m], gids[m]]),
                            ts=np.concatenate([ts[m], ts[m]]),
                            source=np.concatenate([source[m], source[m]]))
        print(f'  {name}: {len(np.unique(gids[m])):,} games, {len(ya):,} sym-aug states')
    del X, y, R

    feats = {
        'base': lambda s: s['X'],
        'logit': lambda s: np.hstack([s['X'], s['R'][:, :1]]),
        'ratings': lambda s: np.hstack([s['X'], s['R']]),
    }
    preds: dict[str, dict[str, npt.NDArray[np.float64]]] = {'test': {}, 'holdout': {}}
    seed_ll: dict[str, dict[str, list[float]]] = {'test': {}, 'holdout': {}}
    importances = {}
    for name, f in feats.items():
        t1 = time.time()
        models = train_bagged(f(splits['train']), splits['train']['y'], args.seeds,
                              args.num_leaves, args.num_trees)
        for ev in ('test', 'holdout'):
            p, per_seed = predict_bagged(models, f(splits[ev]))
            preds[ev][name] = p
            seed_ll[ev][name] = [float(log_loss(q, splits[ev]['y']).mean()) for q in per_seed]
        if name == 'ratings':
            gain = models[0].feature_importance('gain')
            importances = {n: float(g) for n, g in zip(RATING_NAMES, gain[52:])}
            importances['in_game_total'] = float(gain[:52].sum())
        print(f'  trained {name} in {time.time() - t1:.0f}s: test LL {seed_ll["test"][name]}')

    # Production model, and a logistic stack of it with the pregame logit.
    prod = lgb.Booster(model_file=PROD_MODEL)

    def stack_features(s: dict[str, npt.NDArray]) -> npt.NDArray[np.float64]:
        p = np.clip(np.asarray(prod.predict(s['X'])), 1e-6, 1 - 1e-6)
        lp = np.log(p / (1 - p))
        r = s['R'][:, 0].astype(np.float64)
        decay = np.exp(-s['ts'] / 60.0)
        return np.column_stack([lp, r, r * decay, lp * decay])

    tr = splits['train']
    sub = np.random.default_rng(0).random(len(tr['y'])) < 0.25
    Ztr = stack_features({k: v[sub] for k, v in tr.items()})
    lr = LogisticRegression(C=10.0, max_iter=1000).fit(Ztr, tr['y'][sub])
    print(f'  stack coefficients [prod logit, pregame logit, pregame*exp(-t/60), prod*exp(-t/60)]: '
          f'{lr.coef_[0].round(3).tolist()} + {lr.intercept_[0]:.3f}')
    for ev in ('test', 'holdout'):
        s = splits[ev]
        preds[ev]['prod'] = np.asarray(prod.predict(s['X']))
        preds[ev]['prod+logit'] = lr.predict_proba(stack_features(s))[:, 1]

    results: dict[str, object] = {'args': vars(args), 'importances_gain': importances,
                                  'stack_coef': lr.coef_[0].tolist(), 'stack_intercept': float(lr.intercept_[0])}
    for ev in ('test', 'holdout'):
        s = splits[ev]
        res: dict[str, object] = {'n_games': int(len(np.unique(s['gids']))), 'n_states': int(len(s['y']))}
        base_ll = log_loss(preds[ev]['base'], s['y'])
        for name, p in preds[ev].items():
            r = summarize(name, p, s['y'], s['ts'])
            r['seed_log_loss'] = seed_ll[ev].get(name)
            if name != 'base':
                r['diff_vs_base'] = boot_ci(log_loss(p, s['y']) - base_ll, s['gids'])
            if name == 'prod+logit':
                r['diff_vs_prod'] = boot_ci(log_loss(p, s['y']) - log_loss(preds[ev]['prod'], s['y']), s['gids'])
            by_src = {}
            for src in np.unique(s['source']):
                m = s['source'] == src
                by_src[str(src)] = {'n_games': int(len(np.unique(s['gids'][m]))),
                                    'log_loss': float(log_loss(p[m], s['y'][m]).mean())}
            r['by_source'] = by_src
            res[name] = r
        results[ev] = res

        print(f'\n== {ev}: {res["n_games"]:,} games ==')
        print(f'{"variant":12s} {"LL":>7s} {"acc":>6s}  {"dLL vs base [95% CI]":>28s}  '
              + ' '.join(f'{f"<{b}s" if np.isfinite(b) else "rest":>6s}' for b in TIME_BINS[1:]))
        for name in preds[ev]:
            r = res[name]
            d = r.get('diff_vs_base')
            ds = f'{d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]' if d else ''
            bins = ' '.join(f'{x:6.3f}' if x is not None else '   nan' for x in r['bin_log_loss'])
            print(f'{name:12s} {r["log_loss"]:7.4f} {r["accuracy"]:6.3f}  {ds:>28s}  {bins}')

    print('\nrating feature gain (seed 0):', json.dumps(importances, indent=1))
    with open(args.out, 'w') as fh:
        json.dump(results, fh, indent=1)
    print(f'wrote {args.out} ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()

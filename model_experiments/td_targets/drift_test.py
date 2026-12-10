#!/usr/bin/env python3
"""Martingale drift test for win-probability models.

A calibrated win probability is a martingale: E[p(s_{t+k}) - p(s_t) | s_t] = 0.
For each holdout snapshot we compute the k-second drift

    D = p(s_j) - p(s_t),   j = first snapshot with ts_j >= ts_t + k
    D = y     - p(s_t)     if the game ends first (the walk is absorbed)

and ask whether anything predicts it:

  1. Slices: mean D by game time, by p_t, map, egg/berry/warrior/snail
     balance.  Per-game clustered SE; |t| > 3 is flagged.  A reliably
     non-zero slice means a calibration bias or a missing feature there.
  2. Predictability: out-of-fold (split by game) LightGBM regression of D on
     the model's own features + p_t + time.  Out-of-fold R^2 <= 0 means no
     predictable drift; R^2 > 0 means the model is not a martingale in its
     own features, and the importances show where.

By default it trains a baseline and a TD model (same split as
td_experiment.py: time cutoff, no leakage) and compares them, since TD
targets push the model toward V(s_t) = E[V(s_{t+1})].  Use --model to test
a saved model instead (beware: current_preferred_model.mdl saw most of the
time holdout during training; only its 'tourn' numbers are clean).

  python model_experiments/td_targets/drift_test.py --n-games 20000 --recal-v
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import lightgbm as lgb
import numpy as np

from td_experiment import (
    DEFAULT_TIME_BINS, Trainer, crossfit_values, game_bounds, lambda_returns,
    load_data, progress, recalibrate,
)

TEAM = (['eggs', 'berries', 'n_vanilla_warriors', 'n_speed_warriors']
        + [f'worker{w}_f{f}' for w in range(4) for f in range(4)])
FEATURE_NAMES = ([f'blue_{n}' for n in TEAM] + [f'gold_{n}' for n in TEAM]
                 + [f'maiden{i}' for i in range(5)] + [f'map{i}' for i in range(4)]
                 + ['snail_pos', 'snail_vel', 'berries_available'])
B, G = 0, 20  # blue / gold block offsets


def drift(p, y, gids, ts, k):
    """k-second drift per snapshot (terminal outcome if the game ends first)."""
    starts, ends = game_bounds(gids)
    gidx = np.repeat(np.arange(len(starts)), ends - starts)
    key = gidx * 1e5 + ts
    j = np.searchsorted(key, key + k, side='left')
    end_of_game = np.repeat(ends, ends - starts)
    terminal = j >= end_of_game
    nxt = np.where(terminal, y, p[np.minimum(j, len(p) - 1)])
    return nxt - p, terminal


def clustered(d, gids, mask):
    """Mean of per-game mean drift within mask, with SE over games."""
    if mask.sum() == 0:
        return None
    _, inv = np.unique(gids[mask], return_inverse=True)
    per_game = np.bincount(inv, weights=d[mask]) / np.bincount(inv)
    n = len(per_game)
    se = per_game.std(ddof=1) / np.sqrt(n) if n > 1 else float('nan')
    m = float(per_game.mean())
    return {'mean': m, 'se': float(se), 't': float(m / se) if se > 0 else 0.0,
            'n_games': int(n), 'n_states': int(mask.sum())}


def slices(X, p, ts):
    eggs = np.clip(X[:, B] - X[:, G], -2, 2)
    berries = X[:, B + 1] - X[:, G + 1]
    warriors = np.clip(X[:, B + 2] + X[:, B + 3] - X[:, G + 2] - X[:, G + 3], -3, 3)
    snail = X[:, 49]
    out = {}
    lo = 0.0
    for hi in DEFAULT_TIME_BINS:
        out[f'time {lo:g}-{hi:g}s'] = (ts >= lo) & (ts < hi)
        lo = hi
    pe = [0, .1, .25, .4, .6, .75, .9, 1.0001]
    for a, b in zip(pe, pe[1:]):
        out[f'p_t {a:.2f}-{min(b, 1):.2f}'] = (p >= a) & (p < b)
    for m in range(4):
        out[f'map {m}'] = X[:, 45 + m] > 0.5
    for v in range(-2, 3):
        out[f'egg diff {v:+d}'] = eggs == v
    for name, (a, b) in {'<= -4': (-1e9, -3.5), '-3..-1': (-3.5, -0.5),
                         '0': (-0.5, 0.5), '+1..+3': (0.5, 3.5),
                         '>= +4': (3.5, 1e9)}.items():
        out[f'berry diff {name}'] = (berries > a) & (berries < b)
    for v in range(-3, 4):
        out[f'warrior diff {v:+d}'] = warriors == v
    se = [-0.51, -0.3, -0.1, 0.1, 0.3, 0.51]
    for a, b in zip(se, se[1:]):
        out[f'snail {a:+.1f}..{b:+.1f}'] = (snail >= a) & (snail < b)
    return out


def predictability(X, p, ts, d, gids, threads, seed=0):
    """Out-of-fold R^2 of a GBDT predicting drift, and top features."""
    F = np.column_stack([X, p, ts]).astype(np.float32)
    names = FEATURE_NAMES + ['p_t', 'game_time']
    uniq, inv = np.unique(gids, return_inverse=True)
    fold = np.random.default_rng(seed).integers(0, 2, len(uniq))[inv]
    params = {'objective': 'regression', 'num_leaves': 31, 'learning_rate': 0.05,
              'min_data_in_leaf': 200, 'verbose': -1, 'num_threads': threads}
    pred = np.empty_like(d)
    for f in range(2):
        tr = fold != f
        m = lgb.train(params, lgb.Dataset(F[tr], d[tr]), num_boost_round=200)
        pred[~tr] = m.predict(F[~tr])
    r2 = 1 - np.mean((d - pred) ** 2) / np.mean((d - d.mean()) ** 2)
    m = lgb.train(params, lgb.Dataset(F, d), num_boost_round=200)
    gain = m.feature_importance('gain')
    top = np.argsort(-gain)[:8]
    return {'oof_r2': float(r2),
            'mean_abs_predicted_drift': float(np.abs(pred).mean()),
            'top_features': [(names[i], float(gain[i] / gain.sum())) for i in top]}


def analyze(model_name, predict, holdouts, args):
    res = {}
    for hk, (X, y, gids, ts) in holdouts.items():
        n = len(y) // 2  # holdouts are [orig; swapped]: test the original half
        X, y, gids, ts = X[:n], y[:n], gids[:n], ts[:n]
        p = predict(X)
        d, term = drift(p, y, gids, ts, args.k)
        overall = clustered(d, gids, np.ones(len(d), bool))
        sl = {name: clustered(d, gids, m) for name, m in slices(X, p, ts).items()}
        sl = {k: v for k, v in sl.items() if v and v['n_games'] >= 30}
        pr = predictability(X, p, ts, d, gids, args.threads)
        res[hk] = {'overall': overall, 'terminal_frac': float(term.mean()),
                   'slices': sl, 'predictability': pr}
        flagged = sorted(((k, v) for k, v in sl.items() if abs(v['t']) > 3),
                         key=lambda kv: -abs(kv[1]['t']))
        print(f'\n== {model_name} on {hk}: drift over {args.k:g}s '
              f'mean {overall["mean"]:+.4f} ± {overall["se"]:.4f} '
              f'(t={overall["t"]:+.1f}); out-of-fold R² {pr["oof_r2"]:+.4f}, '
              f'mean |predicted drift| {pr["mean_abs_predicted_drift"]:.4f}')
        print('   top drift features: ' + ', '.join(
            f'{n} {g:.0%}' for n, g in pr['top_features'][:5]))
        if flagged:
            print('   slices with |t| > 3:')
            for k, v in flagged:
                print(f'     {k:<22} {v["mean"]:+.4f} ± {v["se"]:.4f}  '
                      f't={v["t"]:+.1f}  ({v["n_games"]} games)')
        else:
            print('   no slice with |t| > 3')
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--k', type=float, default=15.0, help='drift horizon, seconds')
    ap.add_argument('--model', default=None, help='test this saved model only')
    ap.add_argument('--n-games', type=int, default=20000)
    ap.add_argument('--half-life', type=float, default=15.0)
    ap.add_argument('--rounds', type=int, default=2)
    ap.add_argument('--folds', type=int, default=2)
    ap.add_argument('--recal-v', action='store_true')
    ap.add_argument('--num-leaves', type=int, default=100)
    ap.add_argument('--num-trees', type=int, default=100)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--bagging', action='store_true')
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--holdout-games', type=int, default=0)
    ap.add_argument('--time-frac', type=float, default=0.10)
    ap.add_argument('--time-holdout-games', type=int, default=5000)
    ap.add_argument('--data-root', default=None)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = args.out or os.path.join(
        out_dir, f'drift_n{args.n_games}_k{args.k:g}'
        + ('_recal' if args.recal_v else '') + '.json')

    X, y, gids, ts, holdouts, cutoff = load_data(args)
    results = {'args': vars(args), 'time_cutoff_game_id': cutoff, 'models': {}}

    if args.model:
        m = lgb.Booster(model_file=args.model)
        results['models']['given'] = analyze(os.path.basename(args.model),
                                             m.predict, holdouts, args)
    else:
        trainer = Trainer(args)
        total = 1 + args.folds * args.rounds + 1
        step = [0]

        def tick(msg):
            step[0] += 1
            progress(step[0], total, msg)

        base = trainer.fit(X, y)
        tick('baseline trained')
        results['models']['baseline'] = analyze('baseline', base.predict,
                                                holdouts, args)
        del base
        starts, ends = game_bounds(gids)
        rng = np.random.default_rng(args.seed)
        fold = np.repeat(rng.integers(0, args.folds, len(starts)), ends - starts)
        v = crossfit_values(trainer, X, y, fold, args.folds, tick)
        for r in range(1, args.rounds + 1):
            if args.recal_v:
                v, _ = recalibrate(v, y)
            targets = lambda_returns(v, y, ts, starts, ends, args.half_life)
            if r < args.rounds:
                v = crossfit_values(trainer, X, targets, fold, args.folds, tick)
        td = trainer.fit(X, targets)
        tick('TD model trained')
        name = f'td_hl{args.half_life:g}'
        results['models'][name] = analyze(name, td.predict, holdouts, args)

    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nResults: {out_path}')


if __name__ == '__main__':
    t0 = time.time()
    main()
    print(f'done in {time.time() - t0:.0f}s')
    sys.stdout.flush()
    os._exit(0)

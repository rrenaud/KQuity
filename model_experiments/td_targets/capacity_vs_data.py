#!/usr/bin/env python3
"""Capacity vs training-set size for the outcome-label baseline.

Search (--search smart, default) assumes the problem is well behaved:
  (a) validation loss is unimodal in log2(num_leaves) at fixed n,
  (b) the optimal leaves L*(n) is non-decreasing in n,
  (c) L*(n) is smooth: roughly a power law, log2 L* linear in log2 n.
Per size n, in ascending order:
  1. Warm start: L0 = extrapolation of log2 L* vs log2 n from earlier sizes
     (previous optimum if only one), never below the previous optimum (b).
  2. Octave hill-climb: evaluate L0, 2*L0 and (if >= floor) L0/2; keep
     stepping by octaves in the improving direction; stop at the first step
     that gets worse (a).
  3. Parabolic refinement: fit a parabola to the bracketing triple in log2
     space and evaluate its vertex once if > 1/4 octave from the best.
  Differences under --tol count as ties, broken toward fewer leaves.
  Trees are chosen by early stopping; every (n, L) fit is cached.
--search grid evaluates every --leaves value instead.

For each n in --sizes, holds out --val-frac of the n training games (by game,
fixed seed) as a validation set, and for each num_leaves trains a
symmetry-augmented LightGBM with early stopping on validation log loss, so
the number of trees is chosen by the data.  Selection never touches the
time/tourn test holdouts; the chosen config per n is then scored on them for
reference.

Training pool is the same as td_experiment.py (QF+LI interleaved by quality,
older than the time cutoff): the first n games of the largest size are
materialized once and sliced, since games are stored contiguously in order.

  python model_experiments/td_targets/capacity_vs_data.py --sizes 5000 10000 20000 40000
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import lightgbm as lgb
import numpy as np

from td_experiment import game_bounds, load_data, progress, swap


def sym(X, y):
    return np.concatenate([X, swap(X)]), np.concatenate([y, 1.0 - y])


def fit_schedule(sizes, out_sizes):
    """Power-law fits of best leaves and tolerance-trees vs n -> (L, T) per size."""
    ns = sorted(int(n) for n in sizes)
    Ls = [sizes[n]['best']['leaves'] for n in ns]
    Ts = [sizes[n]['best']['tol_trees'] for n in ns]
    ln = np.log2(ns)
    a, ca = np.polyfit(ln, np.log2(Ls), 1) if len(ns) > 1 else (0.0, np.log2(Ls[0]))
    b, cb = np.polyfit(ln, np.log2(Ts), 1) if len(ns) > 1 else (0.0, np.log2(Ts[0]))
    rows = [{'n': n, 'leaves': int(round(2 ** (ca + a * np.log2(n)))),
             'trees': int(round(2 ** (cb + b * np.log2(n))))} for n in out_sizes]
    return {'leaves_exp': float(a), 'trees_exp': float(b), 'fit_sizes': ns,
            'rows': rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sizes', type=int, nargs='+', default=[5000, 10000, 20000, 40000])
    ap.add_argument('--search', choices=['smart', 'grid'], default='smart')
    ap.add_argument('--leaves', type=int, nargs='+', default=[15, 31, 63, 127, 255],
                    help='grid values (grid search only)')
    ap.add_argument('--start-leaves', type=int, default=32,
                    help='smart search: first size starts here')
    ap.add_argument('--min-leaves', type=int, default=4)
    ap.add_argument('--max-leaves', type=int, default=1024)
    ap.add_argument('--tol', type=float, default=0.0002,
                    help='val log-loss differences below this are ties')
    ap.add_argument('--max-trees', type=int, default=1000)
    ap.add_argument('--learning-rate', type=float, default=0.1)
    ap.add_argument('--patience', type=int, default=50)
    ap.add_argument('--tree-tol', type=float, default=0.0001,
                    help='trees = smallest count within this of the fit\'s min val loss')
    ap.add_argument('--schedule-sizes', type=int, nargs='+',
                    default=[5000, 10000, 20000, 40000, 80000, 160000])
    ap.add_argument('--val-frac', type=float, default=0.1)
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--holdout-games', type=int, default=0)
    ap.add_argument('--time-frac', type=float, default=0.10)
    ap.add_argument('--time-holdout-games', type=int, default=5000)
    ap.add_argument('--data-root', default=None)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   'capacity_vs_data.json')

    args.n_games = max(args.sizes)
    X, y, gids, ts, holdouts, cutoff = load_data(args)
    starts, ends = game_bounds(gids)
    est_total = (len(args.sizes) * len(args.leaves) if args.search == 'grid'
                 else 3 * len(args.sizes))
    nfits = 0
    results = {'args': vars(args), 'time_cutoff_game_id': cutoff, 'sizes': {}}
    optima = []  # (n, best leaves)

    for n in sorted(args.sizes):
        hi = ends[n - 1] if n <= len(starts) else len(y)
        Xn, yn, gn = X[:hi], y[:hi], gids[:hi]
        uniq, inv = np.unique(gn, return_inverse=True)
        is_val = np.random.default_rng(0).random(len(uniq)) < args.val_frac
        val = is_val[inv]
        Xt, yt = sym(Xn[~val], yn[~val])
        Xv, yv = sym(Xn[val], yn[val])
        dtr = lgb.Dataset(Xt, yt, free_raw_data=False)
        dva = lgb.Dataset(Xv, yv, reference=dtr, free_raw_data=False)
        cache = {}

        def fit(L):
            nonlocal nfits
            L = int(min(max(round(L), args.min_leaves), args.max_leaves))
            if L in cache:
                return cache[L]
            params = {'objective': 'binary', 'metric': 'binary_logloss',
                      'num_leaves': L, 'learning_rate': args.learning_rate,
                      'verbose': -1, 'num_threads': args.threads, 'seed': 0}
            t0 = time.time()
            ev = {}
            m = lgb.train(params, dtr, num_boost_round=args.max_trees,
                          valid_sets=[dva],
                          callbacks=[lgb.early_stopping(args.patience, verbose=False),
                                     lgb.record_evaluation(ev)])
            curve = np.array(ev['valid_0']['binary_logloss'])
            t_tol = int(np.argmax(curve <= curve.min() + args.tree_tol)) + 1
            r = {'leaves': L, 'best_trees': int(m.best_iteration), 'tol_trees': t_tol,
                 'curve': [round(float(c), 6) for c in curve],
                 'val_logloss': float(m.best_score['valid_0']['binary_logloss']),
                 'hit_cap': m.best_iteration >= args.max_trees - 1,
                 'train_s': round(time.time() - t0, 1), 'model': m}
            cache[L] = r
            nfits += 1
            progress(nfits, max(est_total, nfits),
                     f'n={n} leaves={L}: {r["best_trees"]} trees (tol {t_tol}), '
                     f'val ll {r["val_logloss"]:.4f}')
            return r

        def better(a, b):
            """a beats b: lower by more than tol, or a tie with fewer leaves."""
            d = a['val_logloss'] - b['val_logloss']
            return d < -args.tol or (abs(d) <= args.tol and a['leaves'] < b['leaves'])

        if args.search == 'grid':
            for L in args.leaves:
                fit(L)
        else:
            floor = optima[-1][1] if optima else args.min_leaves
            if len(optima) >= 2:  # power-law extrapolation of L*(n)
                ln = np.log2([o[0] for o in optima]); lL = np.log2([o[1] for o in optima])
                slope, icpt = np.polyfit(ln, lL, 1)
                L0 = 2 ** (icpt + slope * np.log2(n))
            elif optima:
                L0 = optima[-1][1]
            else:
                L0 = args.start_leaves
            L0 = max(L0, floor)
            cur = fit(L0)
            # octave hill-climb: try up first, then down if allowed by the floor
            up = fit(cur['leaves'] * 2)
            if better(up, cur):
                cur = up
                while cur['leaves'] * 2 <= args.max_leaves:
                    nxt = fit(cur['leaves'] * 2)
                    if not better(nxt, cur):
                        break
                    cur = nxt
            elif cur['leaves'] / 2 >= floor:
                while cur['leaves'] / 2 >= max(floor, args.min_leaves):
                    nxt = fit(cur['leaves'] / 2)
                    if not better(nxt, cur):
                        break
                    cur = nxt
            # parabolic refinement on the bracket in log2 space
            Lb = cur['leaves']
            lo, hi_ = cache.get(int(round(Lb / 2))), cache.get(int(round(Lb * 2)))
            if lo and hi_:
                xs = np.log2([lo['leaves'], Lb, hi_['leaves']])
                ys = [lo['val_logloss'], cur['val_logloss'], hi_['val_logloss']]
                a, b, _ = np.polyfit(xs, ys, 2)
                if a > 0:
                    xv = -b / (2 * a)
                    if abs(xv - np.log2(Lb)) > 0.25 and xs[0] < xv < xs[2]:
                        cand = fit(2 ** xv)
                        if better(cand, cur):
                            cur = cand
            elif hi_ and not lo:  # at the floor: probe a half-octave up
                cand = fit(Lb * 2 ** 0.5)
                if better(cand, cur):
                    cur = cand

        rows = sorted(cache.values(), key=lambda r: r['leaves'])
        best = rows[0]
        for r in rows[1:]:
            if better(r, best):
                best = r
        optima.append((n, best['leaves']))
        test = {}
        for k, (hX, hy, hg, hts) in holdouts.items():
            p = np.clip(best['model'].predict(hX, num_iteration=best['best_trees']),
                        1e-7, 1 - 1e-7)
            test[k] = float(np.mean(-(hy * np.log(p) + (1 - hy) * np.log(1 - p))))
        print(f'\n== n={n} (val {is_val.sum()} games, {len(rows)} fits)')
        for r in rows:
            mark = ' <- best' if r is best else ''
            cap = ' (hit tree cap)' if r['hit_cap'] else ''
            print(f'   {r["leaves"]:>4} leaves  {r["best_trees"]:>4} trees '
                  f'(tol {r["tol_trees"]:>4})  '
                  f'val ll {r["val_logloss"]:.4f}  {r["train_s"]:>6.1f}s{cap}{mark}')
        print('   best on test holdouts: ' + ', '.join(f'{k} {v:.4f}' for k, v in test.items()))
        rows = [{k: v for k, v in r.items() if k != 'model'} for r in rows]
        results['sizes'][n] = {'n_val_games': int(is_val.sum()), 'rows': rows,
                               'best': {k: v for k, v in best.items() if k != 'model'},
                               'best_test_logloss': test}
        del dtr, dva, Xt, Xv, cache
        with open(out, 'w') as f:
            json.dump(results, f, indent=2)

    print(f'\n{"n games":>8} {"leaves":>7} {"trees":>6} {"tol trees":>9} {"L×T":>7} {"val ll":>8}')
    for n, r in sorted(results['sizes'].items()):
        b = r['best']
        print(f'{n:>8} {b["leaves"]:>7} {b["best_trees"]:>6} {b["tol_trees"]:>9} '
              f'{b["leaves"] * b["tol_trees"]:>7} {b["val_logloss"]:>8.4f}')
    sched = fit_schedule(results['sizes'], args.schedule_sizes)
    results['schedule'] = sched
    with open(out, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nPower laws: leaves ∝ n^{sched["leaves_exp"]:.2f}, '
          f'trees ∝ n^{sched["trees_exp"]:.2f}  (fit on {sched["fit_sizes"]})')
    print(f'{"n games":>8} {"leaves":>7} {"trees":>6}')
    for row in sched['rows']:
        print(f'{row["n"]:>8} {row["leaves"]:>7} {row["trees"]:>6}')
    print(f'\nResults: {out}')


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    os._exit(0)

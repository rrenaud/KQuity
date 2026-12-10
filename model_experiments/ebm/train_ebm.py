#!/usr/bin/env python3
"""Train an Explainable Boosting Machine (EBM) win-probability model.

An EBM is a GAM with a few pairwise interactions: logit P(blue wins) =
intercept + sum_i f_i(x_i) + sum_(i,j) f_ij(x_i, x_j). Every term is a
lookup table, so the counterfactual viz can show *why* a state moved
(per-term logit contributions) and not just how much.

Uses the same data as the preferred LightGBM model (top 200k
quality-filtered games, symmetry-augmented, late-tournament holdout
excluded) and evaluates both on the same symmetry-augmented holdout.

Inputs are `kq materialize` .npy outputs:
    kq materialize --bin late_tournament_games/encoded/all_games.kqg \
        --symmetry-augment --out model_experiments/ebm/data/holdout
    kq materialize --bin quality_filtered/encoded/all_games.kqg \
        --max-games 205000 --symmetry-augment --out model_experiments/ebm/data/qf205k

Usage:
    python model_experiments/ebm/train_ebm.py --max-rows 2000000 --out model_experiments/ebm/ebm_2m
"""

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from eval_metrics import (  # noqa: E402
    compute_calibration_metrics, compute_kq_metrics,
    compute_standard_metrics, compute_temporal_metrics)
from ebm_model import FEATURE_NAMES, EBMPredictor, export_shapes  # noqa: E402


def _progress(step: int, total: int, msg: str) -> None:
    path = os.environ.get('CW_JOB_PROGRESS')
    if path:
        with open(path, 'a') as f:
            f.write(json.dumps({'t': time.time(), 'step': step,
                                'total': total, 'msg': msg}) + '\n')
    print(f'[{step}/{total}] {msg}', flush=True)


def load(prefix: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return (np.load(prefix + '_states.npy', mmap_mode='r'),
            np.load(prefix + '_labels.npy'),
            np.load(prefix + '_game_ids.npy'),
            np.load(prefix + '_timestamps.npy'))


def evaluate(model, X: np.ndarray, y: np.ndarray, ts: np.ndarray) -> dict:
    p = model.predict(X).astype(np.float64)
    yf = y.astype(np.float64)
    return {
        'standard': compute_standard_metrics(p, yf),
        'calibration': compute_calibration_metrics(p, yf),
        'temporal': compute_temporal_metrics(p, yf, ts),
        'kq': compute_kq_metrics(model, X, yf),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default='model_experiments/ebm/data/qf205k')
    ap.add_argument('--holdout', default='model_experiments/ebm/data/holdout')
    ap.add_argument('--n-games', type=int, default=200_000,
                    help='training games (first N in quality order, holdout excluded)')
    ap.add_argument('--max-rows', type=int, default=0,
                    help='uniformly subsample training states to this many (0 = all)')
    ap.add_argument('--interactions', type=float, default=64,
                    help='number of pairwise terms (EBM "interactions")')
    ap.add_argument('--outer-bags', type=int, default=8)
    ap.add_argument('--max-bins', type=int, default=256)
    ap.add_argument('--learning-rate', type=float, default=0.02)
    ap.add_argument('--n-jobs', type=int, default=-2)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--compare-lgb', default='current_preferred_model.mdl')
    ap.add_argument('--out', required=True, help='output prefix')
    args = ap.parse_args()

    from interpret.glassbox import ExplainableBoostingClassifier

    total = 5
    _progress(0, total, 'loading data')
    hX, hy, _, hts = load(args.holdout)
    hX = np.ascontiguousarray(hX)
    X, y, gids, _ = load(args.data)

    # Games are stored in quality order; keep the first n_games non-holdout.
    holdout_gids = np.unique(np.load(args.holdout + '_game_ids.npy'))
    keep = ~np.isin(gids, holdout_gids)
    _, first_idx = np.unique(gids, return_index=True)
    order = np.unique(gids)[np.argsort(first_idx)]
    order = order[~np.isin(order, holdout_gids)][:args.n_games]
    keep &= np.isin(gids, order)
    idx = np.flatnonzero(keep)
    rng = np.random.default_rng(args.seed)
    if args.max_rows and len(idx) > args.max_rows:
        idx = np.sort(rng.choice(idx, args.max_rows, replace=False))
    X = np.asarray(X[idx], dtype=np.float32)
    y = y[idx]
    print(f'train: {len(y):,} states from {len(order):,} games; '
          f'holdout: {len(hy):,} states', flush=True)

    _progress(1, total, f'training EBM on {len(y):,} states')
    t0 = time.time()
    ebm = ExplainableBoostingClassifier(
        feature_names=FEATURE_NAMES,
        interactions=int(args.interactions),
        outer_bags=args.outer_bags,
        max_bins=args.max_bins,
        learning_rate=args.learning_rate,
        n_jobs=args.n_jobs,
        random_state=args.seed,
    )
    ebm.fit(X, y)
    train_s = time.time() - t0
    print(f'trained in {train_s:.0f}s', flush=True)
    del X, y

    model = EBMPredictor(ebm)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out + '.ebm.pkl', 'wb') as f:
        pickle.dump(ebm, f)
    with open(args.out + '_shapes.json', 'w') as f:
        json.dump(export_shapes(ebm), f)

    _progress(2, total, 'evaluating EBM')
    results = {'args': vars(args), 'train_seconds': train_s,
               'ebm': evaluate(model, hX, hy, hts),
               'ebm_raw': evaluate(EBMPredictor(ebm, symmetrize=False),
                                   hX, hy, hts)}

    if args.compare_lgb and os.path.exists(args.compare_lgb):
        _progress(3, total, 'evaluating LightGBM baseline')
        import lightgbm as lgb
        results['lgb'] = evaluate(lgb.Booster(model_file=args.compare_lgb),
                                  hX, hy, hts)

    _progress(4, total, 'writing results')
    with open(args.out + '_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    for k in ('ebm', 'ebm_raw', 'lgb'):
        if k in results:
            s, kq = results[k]['standard'], results[k]['kq']
            print(f'{k:7s} log_loss={s["log_loss"]:.4f} acc={s["accuracy"]:.4f} '
                  f'egg_inv={kq["egg_inversion_rate"]:.4f} '
                  f'sym_dev={kq["symmetry_deviation"]:.4f}')
    _progress(5, total, 'done')


if __name__ == '__main__':
    main()

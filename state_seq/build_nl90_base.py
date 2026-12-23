#!/usr/bin/env python3
"""Add the preferred CatBoost-60 (Nl90) inputs and its held-out logits to a state_seq cache.

Per split, writes:
  features60.npy     features54 + the 6 history columns of history_features.py (from history_gbm, which
                     matches the production tracker to 3e-5)
  nl90_logit_oof.npy raw logit of models/catboost_nl90_cv: each game from the fold that never saw it
                     (game_id % 5); tournament splits (not in any fold's training pool) get the mean of the 5
  train only: nl90_logit_oof_swap.npy, the same fold model on symmetry.swap_teams(features60)

These are the base of train_rnn arm 2e (2b on the Nl90 base) and the reference of the residual diagnostic.

usage: python state_seq/build_nl90_base.py --cache state_seq/cache_scale/n200000 [--splits train,val,tourn_old,tourn2026]
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, REPO)
from build_data import load_split  # noqa: E402

HIST_COLS = ['uplost_ema90_b', 'uplost_ema90_g', 'since_kill_soldier_c_b', 'since_kill_soldier_c_g',
             'since_kill_queen_c_b', 'since_kill_queen_c_g']  # history_features.HISTORY_NAMES order
EVAL_SPLITS = ('tourn_old', 'tourn2026')


def features60(cache, split):
    import history_gbm as HG
    F, names, _, _, _ = HG.history_features(cache, split)
    ix = [names.index(n) for n in HIST_COLS]
    H = np.ascontiguousarray(F[:, ix]); del F
    X54 = np.asarray(load_split(split, ['features54'], out=cache)['features54'], np.float32)
    return np.hstack([X54, H])


def predict_raw(m, X, threads, chunk=4_000_000):
    return np.concatenate([np.asarray(m.model.predict(X[i:i + chunk], prediction_type='RawFormulaVal',
                                                      thread_count=threads)) for i in range(0, len(X), chunk)])


def main():
    from symmetry import swap_teams
    from win_model import load_cv_win_models, CV_FOLDS
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default=os.path.join(HERE, 'cache_scale', 'n200000'))
    ap.add_argument('--splits', default='train,val,tourn_old,tourn2026')
    ap.add_argument('--threads', type=int, default=32)
    a = ap.parse_args()
    models = load_cv_win_models()
    assert all(m.n_features == 60 for m in models)
    for split in a.splits.split(','):
        t0 = time.time()
        d = os.path.join(a.cache, split)
        X = features60(a.cache, split)
        np.save(os.path.join(d, 'features60.npy'), X)
        print(f'{split}: features60 {X.shape}, NaN rows {int(np.isnan(X[:, 54:]).any(1).sum())}, '
              f'{time.time() - t0:.0f}s', flush=True)
        sw = [False, True] if split == 'train' else [False]
        for s in sw:
            Xs = swap_teams(X) if s else X
            if split in EVAL_SPLITS:
                out = np.mean([predict_raw(m, Xs, a.threads) for m in models], 0)
            else:
                gid = np.asarray(load_split(split, ['game_ids', 'game_offsets'], out=a.cache)['game_ids'])
                off = np.asarray(load_split(split, ['game_offsets'], out=a.cache)['game_offsets'])
                if len(gid) == len(off) - 1:  # per game -> per state
                    gid = np.repeat(gid, np.diff(off))
                fold = gid.astype(np.int64) % CV_FOLDS
                out = np.empty(len(Xs))
                for k in range(CV_FOLDS):
                    r = fold == k
                    out[r] = predict_raw(models[k], Xs[r], a.threads)
            np.save(os.path.join(d, 'nl90_logit_oof' + ('_swap' if s else '') + '.npy'), out.astype(np.float32))
            print(f'{split}{" swap" if s else ""}: nl90 logits, {time.time() - t0:.0f}s', flush=True)
        del X


if __name__ == '__main__':
    main()

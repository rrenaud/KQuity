#!/usr/bin/env python3
"""TD(lambda) targets vs final-outcome labels for the win-probability model.

Win probability should be a martingale: V(s_t) = E[V(s_{t+1})].  Instead of
regressing every snapshot onto the game's final outcome (high-variance labels,
especially early in the game), we regress onto lambda-returns bootstrapped from
a value model's prediction at the next snapshot:

    G_T = y                                   (last snapshot: true outcome)
    G_t = (1 - w_t) * V(s_{t+1}) + w_t * G_{t+1},   w_t = 0.5 ** (dt / half_life)

lambda is time-based (dt = seconds between consecutive snapshots), because the
event stream is irregular.  half_life = inf recovers Monte Carlo (= baseline);
small half_life approaches TD(0).

V is *cross-fitted*: for each fold of games, V comes from a model trained on
the other folds.  In-sample GBDT predictions are pulled toward the labels the
model was fit on, which would silently turn TD back into Monte Carlo.  V is
also symmetrized:  V(s) = (p(s) + 1 - p(swap(s))) / 2.

This is fitted value iteration: round r's targets come from round r-1's
cross-fitted models; round 0 uses final outcomes.  After the last round, a
model is trained on all games with the final targets and evaluated on the
tournament holdout against true outcomes, paired per game vs the baseline.

Usage:
  python model_experiments/td_targets/td_experiment.py --n-games 20000
  python model_experiments/td_targets/td_experiment.py --n-games 1000 \
      --num-leaves 15 --num-trees 10 --holdout-games 200   # smoke test
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

import lightgbm as lgb
import numba
import numpy as np

from data_pool import interleave_dedup
from eval_metrics import (
    DEFAULT_TIME_BINS, compute_calibration_metrics, compute_standard_metrics,
    compute_temporal_metrics,
)
from event_codec import read_packed_games, materialize_entries
from symmetry import SWAP_PERM, SWAP_SIGN

QF_PATH = 'quality_filtered/encoded/all_games.bin'
LI_PATH = 'logged_in_games/encoded/all_games.bin'
HOLDOUT_PATH = 'late_tournament_games/encoded/all_games.bin'
EPS = 1e-7
HIVEMIND_DATA = os.path.expanduser('~/projects/KQ_hivemind_data')


def progress(step, total, msg):
    path = os.environ.get('CW_JOB_PROGRESS')
    if path:
        with open(path, 'a') as f:
            f.write(json.dumps({'t': time.time(), 'step': step,
                                'total': total, 'msg': msg}) + '\n')
    print(f'[{step}/{total}] {msg}', flush=True)


def swap(X):
    return X[:, SWAP_PERM] * SWAP_SIGN


def game_bounds(gids):
    """Start/end indices of each game's contiguous run of states."""
    change = np.flatnonzero(np.diff(gids)) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(gids)]])
    assert len(np.unique(gids)) == len(starts), 'game states not contiguous'
    return starts, ends


@numba.njit(cache=True)
def lambda_returns(v, y, ts, starts, ends, half_life):
    """Backward lambda-return recursion per game (see module docstring)."""
    g = np.empty(len(v), dtype=np.float64)
    for k in range(len(starts)):
        s, e = starts[k], ends[k]
        g[e - 1] = y[e - 1]
        for t in range(e - 2, s - 1, -1):
            w = 0.5 ** ((ts[t + 1] - ts[t]) / half_life)
            g[t] = (1.0 - w) * v[t + 1] + w * g[t + 1]
    return g


class Trainer:
    def __init__(self, args):
        self.args = args
        self.params = {
            'num_leaves': args.num_leaves,
            'objective': 'cross_entropy',  # == binary for 0/1, accepts soft
            'boosting': 'gbdt',
            'verbose': -1,
            'num_threads': args.threads,
            'seed': args.seed,
        }
        if args.bagging:
            self.params.update(bagging_fraction=0.8, bagging_freq=1)

    def fit(self, X, t):
        """Train with symmetry augmentation (swap -> 1 - target)."""
        Xa = np.concatenate([X, swap(X)])
        ta = np.concatenate([t, 1.0 - t])
        ds = lgb.Dataset(Xa, ta, free_raw_data=True)
        model = lgb.train(self.params, ds,
                          num_boost_round=self.args.num_trees)
        del Xa, ta, ds
        return model


def sym_predict(model, X):
    return 0.5 * (model.predict(X) + 1.0 - model.predict(swap(X)))


def crossfit_values(trainer, X, targets, fold, k, tick):
    """Out-of-fold symmetrized value estimates for every state."""
    v = np.empty(len(X), dtype=np.float64)
    for f in range(k):
        tr = fold != f
        model = trainer.fit(X[tr], targets[tr])
        v[~tr] = sym_predict(model, X[~tr])
        tick(f'crossfit fold {f}')
    return v


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def platt(p, y):
    """(slope, intercept) of y ~ sigmoid(a * logit(p) + b); a > 1 = underconfident."""
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(C=1e6).fit(logit(p)[:, None], y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def recalibrate(v, y):
    a, b = platt(v, y)
    return 1.0 / (1.0 + np.exp(-(a * logit(v) + b))), a


def per_game_logloss(p, y, gids):
    p = np.clip(p, EPS, 1 - EPS)
    ll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    uniq, inv = np.unique(gids, return_inverse=True)
    return np.bincount(inv, weights=ll) / np.bincount(inv)


def paired(ll_a, ll_b):
    d = ll_a - ll_b
    return {'mean_diff': float(d.mean()),
            'se': float(d.std(ddof=1) / np.sqrt(len(d))),
            'n_games': int(len(d))}


def evaluate(model, ho, base_preds=None):
    X, y, gids, ts = ho
    p = model.predict(X)
    out = {
        'standard': compute_standard_metrics(p, y),
        'calibration': compute_calibration_metrics(p, y),
        'temporal': compute_temporal_metrics(p, y, ts),
        'calib_slope': platt(p, y)[0],
    }
    if base_preds is not None:
        out['paired_vs_baseline'] = paired(per_game_logloss(p, y, gids),
                                           per_game_logloss(base_preds, y, gids))
        bins = {}
        lo = 0.0
        for hi in DEFAULT_TIME_BINS:
            m = (ts >= lo) & (ts < hi)
            if m.sum() > 0:
                bins[f'{lo:g}-{hi:g}'] = paired(
                    per_game_logloss(p[m], y[m], gids[m]),
                    per_game_logloss(base_preds[m], y[m], gids[m]))
            lo = hi
        out['paired_by_time'] = bins
    return out, p


def _sym(X, y, g, ts):
    """Evaluate on both orientations (matches existing experiments)."""
    return (np.concatenate([X, swap(X)]),
            np.concatenate([y, 1 - y]).astype(np.float64),
            np.concatenate([g, g]), np.concatenate([ts, ts]))


def load_data(args):
    """Training set plus two holdouts, split by time with no leakage.

    Game ids are auto-increment, so they order games in time.  The cutoff is
    the (1 - time_frac) quantile of pool game ids: training uses only older
    games; the 'time' holdout is a fixed random sample (seed 0, independent of
    --seed) of the newest games; 'tourn' is late_tournament_games (spread over
    all time, so it is excluded from both).
    """
    root = args.data_root or ('.' if os.path.exists(QF_PATH) else HIVEMIND_DATA)
    qf_path, li_path, ho_path = (os.path.join(root, p)
                                 for p in (QF_PATH, LI_PATH, HOLDOUT_PATH))
    print(f'Loading data from {root}...', flush=True)
    tourn = list(read_packed_games(ho_path))
    tourn_ids = {gid for gid, _ in tourn}
    if args.holdout_games:
        tourn = tourn[:args.holdout_games]
    pool = [(g, d) for g, d in interleave_dedup(list(read_packed_games(qf_path)),
                                                list(read_packed_games(li_path)))
            if g not in tourn_ids]
    cutoff = int(np.quantile([g for g, _ in pool], 1 - args.time_frac))
    newer = [e for e in pool if e[0] >= cutoff]
    pick = np.random.default_rng(0).permutation(len(newer))[:args.time_holdout_games]
    time_ho = [newer[i] for i in sorted(pick)]
    if args.holdout_games:
        time_ho = time_ho[:args.holdout_games]
    holdouts = {'tourn': _sym(*materialize_entries(tourn)),
                'time': _sym(*materialize_entries(time_ho))}
    for k, h in holdouts.items():
        print(f'  holdout {k}: {len(np.unique(h[2])):,} games, '
              f'{len(h[1]) // 2:,} states')
    print(f'  time cutoff: game_id >= {cutoff:,} ({len(newer):,} newer games; '
          f'training only uses older)')

    sampled = [e for e in pool if e[0] < cutoff][:args.n_games]
    del pool, newer
    t0 = time.time()
    X, y, gids, ts = materialize_entries(sampled)
    del sampled
    print(f'  train: {len(np.unique(gids)):,} games, {len(y):,} states '
          f'in {time.time() - t0:.0f}s', flush=True)
    return (X, y.astype(np.float64), gids, ts.astype(np.float64), holdouts,
            cutoff)


def evaluate_all(model, holdouts, base_preds=None):
    """Per-holdout metrics, plus an equal-weight combination of paired diffs."""
    out, preds = {}, {}
    for k, ho in holdouts.items():
        out[k], preds[k] = evaluate(model, ho,
                                    None if base_preds is None else base_preds[k])
    if base_preds is not None:
        pv = [out[k]['paired_vs_baseline'] for k in holdouts]
        out['combined'] = {
            'mean_diff': float(np.mean([d['mean_diff'] for d in pv])),
            'se': float(np.sqrt(sum(d['se'] ** 2 for d in pv)) / len(pv)),
            'weights': 'equal per holdout'}
    return out, preds


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--n-games', type=int, default=20000)
    ap.add_argument('--half-lives', type=float, nargs='+',
                    default=[5.0, 15.0, 45.0],
                    help='seconds; inf = Monte Carlo')
    ap.add_argument('--rounds', type=int, default=2,
                    help='fitted value iteration rounds')
    ap.add_argument('--folds', type=int, default=2)
    ap.add_argument('--num-leaves', type=int, default=100)
    ap.add_argument('--num-trees', type=int, default=100)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--bagging', action='store_true',
                    help='0.8 bagging so --seed varies the model')
    ap.add_argument('--recal-v', action='store_true',
                    help='Platt-recalibrate cross-fitted V against outcomes '
                         'before bootstrapping')
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--holdout-games', type=int, default=0,
                    help='limit each holdout (smoke tests)')
    ap.add_argument('--time-frac', type=float, default=0.10,
                    help='newest fraction of the pool held out by time')
    ap.add_argument('--time-holdout-games', type=int, default=5000,
                    help='games sampled from the newest fraction for eval')
    ap.add_argument('--data-root', default=None,
                    help='dir holding quality_filtered/ etc (default: repo, '
                         'else ~/projects/KQ_hivemind_data)')
    ap.add_argument('--save-models', action='store_true')
    ap.add_argument('--save-preds', action='store_true',
                    help='save holdout predictions (for paired cross-run '
                         'comparisons, e.g. the doubling ladder)')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    out_dir = os.path.dirname(os.path.abspath(__file__))
    tag = (f'tt_n{args.n_games}_s{args.seed}' + ('_bag' if args.bagging else '')
           + ('_recal' if args.recal_v else ''))
    out_path = args.out or os.path.join(out_dir, f'results_{tag}.json')

    X, y, gids, ts, ho, cutoff = load_data(args)
    starts, ends = game_bounds(gids)
    rng = np.random.default_rng(args.seed)
    game_fold = rng.integers(0, args.folds, size=len(starts))
    fold = np.repeat(game_fold, ends - starts)

    trainer = Trainer(args)
    hls = args.half_lives
    total = args.folds * (1 + len(hls) * (args.rounds - 1)) + 1 + len(hls)
    step = [0]

    def tick(msg):
        step[0] += 1
        progress(step[0], total, msg)

    results = {'args': vars(args), 'n_train_states': int(len(y)),
               'n_train_games': int(len(starts)), 'time_cutoff_game_id': cutoff,
               'holdout_games': {k: int(len(np.unique(h[2]))) for k, h in ho.items()},
               'models': {}}

    # Baseline: final-outcome labels.
    t0 = time.time()
    base = trainer.fit(X, y)
    base_metrics, base_preds = evaluate_all(base, ho)
    tick('baseline ' + ' '.join(f'{k} ll={base_metrics[k]["standard"]["log_loss"]:.4f}'
                                for k in ho))
    results['models']['baseline'] = {'train_s': time.time() - t0,
                                     'metrics': base_metrics}
    if args.save_models:
        base.save_model(os.path.join(out_dir, f'baseline_{tag}.mdl'))
    del base
    saved = {}
    if args.save_preds:
        for k, h in ho.items():
            saved[f'gids__{k}'], saved[f'y__{k}'] = h[2], h[1].astype(np.int8)
            saved[f'ts__{k}'] = h[3].astype(np.float32)
            saved[f'baseline__{k}'] = base_preds[k].astype(np.float32)

    # Round 0 value estimates (shared across half-lives).
    v0 = crossfit_values(trainer, X, y, fold, args.folds,
                         lambda m: tick(f'round0 {m}'))
    oof_ll = float(np.mean(-(y * np.log(np.clip(v0, EPS, 1)) +
                             (1 - y) * np.log(np.clip(1 - v0, EPS, 1)))))
    results['round0_oof_logloss'] = oof_ll
    print(f'  round-0 out-of-fold train log loss {oof_ll:.4f}')

    for hl in hls:
        name = f'td_hl{hl:g}'
        v = v0
        for r in range(1, args.rounds + 1):
            if args.recal_v:
                v, a = recalibrate(v, y)
                print(f'  {name} round{r}: V recal slope {a:.3f}')
            targets = lambda_returns(v, y, ts, starts, ends, hl)
            if r < args.rounds:
                v = crossfit_values(trainer, X, targets, fold, args.folds,
                                    lambda m: tick(f'{name} round{r} {m}'))
        tstats = {'mean_abs_target_minus_label': float(np.abs(targets - y).mean()),
                  'mean_target_var': float((targets * (1 - targets)).mean())}
        t0 = time.time()
        model = trainer.fit(X, targets)
        m, preds = evaluate_all(model, ho, base_preds)
        if args.save_preds:
            for k in ho:
                saved[f'{name}__{k}'] = preds[k].astype(np.float32)
        tick(f'{name} ' + ' '.join(
            f'{k} {m[k]["paired_vs_baseline"]["mean_diff"]:+.4f}' for k in ho)
            + f' combined {m["combined"]["mean_diff"]:+.4f}±{m["combined"]["se"]:.4f}')
        results['models'][name] = {'half_life': hl, 'train_s': time.time() - t0,
                                   'target_stats': tstats, 'metrics': m}
        if args.save_models:
            model.save_model(os.path.join(out_dir, f'{name}_{tag}.mdl'))
        del model
        with open(out_path, 'w') as f:
            json.dump(results, f, indent=2)

    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    if args.save_preds:
        np.savez_compressed(out_path.replace('.json', '_preds.npz'), **saved)

    for k in list(ho) + ['combined']:
        print(f'\n== {k}' + (' (equal-weight mean of holdouts)' if k == 'combined' else ''))
        if k == 'combined':
            for name, r in results['models'].items():
                c = r['metrics'].get('combined')
                if c:
                    print(f'{name:>12} Δll/game {c["mean_diff"]:+.4f} ± {c["se"]:.4f}')
            continue
        print(f'{"model":>12} {"logloss":>8} {"ece":>7} {"auc":>7} {"slope":>6} '
              f'{"Δll/game":>9} {"±se":>7}   Δll by time bin (s)')
        for name, r in results['models'].items():
            mk = r['metrics'][k]
            st, c = mk['standard'], mk['calibration']
            pv = mk.get('paired_vs_baseline')
            row = (f'{name:>12} {st["log_loss"]:8.4f} {c["ece"]:7.4f} '
                   f'{st["auc_roc"]:7.4f} {mk["calib_slope"]:6.3f} ')
            if pv:
                row += f'{pv["mean_diff"]:+9.4f} {pv["se"]:7.4f}   '
                row += ' '.join(f'{b}:{v["mean_diff"]:+.4f}'
                                for b, v in mk['paired_by_time'].items())
            print(row)
    print(f'\nResults: {out_path}')


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    os._exit(0)

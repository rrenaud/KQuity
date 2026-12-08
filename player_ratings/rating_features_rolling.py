#!/usr/bin/env python3
"""Rolling-origin A/B of pregame rating features in the win-probability model.

For each half-year test period, LightGBM is trained on every rated game before the period
and scored on the period, so the whole pipeline (rater settings, if --ratings is progressive,
and the win-probability model) only sees the past. Late tournament games are never trained on;
each is scored by the model of the period it falls in, giving a holdout result as well.

Variants:
  base         the 52 in-game features
  logit_fixed  52 + pregame logit from KQTrueSkill's fixed production settings
               (player_ratings/pregame_ratings.parquet; settings chosen with hindsight)
  logit_prog   52 + pregame logit from progressive settings
               (player_ratings/pregame_ratings_progressive.parquet; no hindsight)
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
                                        sym_augment, train_bagged)
from symmetry import swap_teams


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--fixed', default='player_ratings/pregame_ratings.parquet')
    ap.add_argument('--progressive', default='player_ratings/pregame_ratings_progressive.parquet')
    ap.add_argument('--first-test', default='2023-01-01')
    ap.add_argument('--last-test', default='2026-01-01')
    ap.add_argument('--train-drop', type=float, default=0.5)
    ap.add_argument('--seeds', type=int, default=2)
    ap.add_argument('--num-leaves', type=int, default=100)
    ap.add_argument('--num-trees', type=int, default=100)
    ap.add_argument('--out', default='player_ratings/results_rolling.json')
    args = ap.parse_args()

    t0 = time.time()
    fixed = pd.read_parquet(args.fixed).set_index('game_id')
    prog = pd.read_parquet(args.progressive).set_index('game_id')
    rated = set(fixed.index) & set(prog.index)
    holdout_ids = {int(x) for x in open(LT_IDS).read().split()}

    entries = {gid: enc for gid, enc in read_packed_games(LI_PATH) if gid in rated}
    for gid, enc in read_packed_games(LT_PATH):
        if gid in rated:
            entries[gid] = enc
    X, y, gids, ts = materialize_entries(sorted(entries.items()))
    print(f'{len(entries):,} games, {len(y):,} states ({time.time() - t0:.0f}s)')
    R = np.column_stack([fixed.loc[gids, 'skill_logit_blue'], prog.loc[gids, 'skill_logit_blue']]).astype(np.float32)
    start = pd.DatetimeIndex(fixed.loc[gids, 'start'])
    is_hold = np.isin(gids, list(holdout_ids))
    keep = np.random.default_rng(42).random(len(y)) >= args.train_drop

    def aug(m: np.ndarray) -> dict[str, np.ndarray]:
        Xa, ya = swap_teams(X[m], y[m])
        return dict(X=np.concatenate([X[m], Xa]), y=np.concatenate([y[m], ya]),
                    R=np.concatenate([R[m], -R[m]]), gids=np.concatenate([gids[m], gids[m]]),
                    ts=np.concatenate([ts[m], ts[m]]))

    feats = {
        'base': lambda s: s['X'],
        'logit_fixed': lambda s: np.hstack([s['X'], s['R'][:, :1]]),
        'logit_prog': lambda s: np.hstack([s['X'], s['R'][:, 1:]]),
    }
    starts = pd.date_range(args.first_test, args.last_test, freq='6MS', tz='UTC')
    pooled: dict[str, dict[str, list]] = {ev: {k: [] for k in ['y', 'gids', 'ts'] + list(feats)}
                                          for ev in ('test', 'holdout')}
    periods = []
    for p_start, p_end in zip(starts[:-1], starts[1:]):
        label = f'{p_start.year}H{1 if p_start.month < 7 else 2}'
        in_p = (start >= p_start) & (start < p_end)
        tr = aug((start < p_start) & ~is_hold & keep)
        evs = {'test': aug(in_p & ~is_hold), 'holdout': aug(in_p & is_hold)}
        row: dict[str, object] = {'period': label, 'n_train_games': int(len(np.unique(tr['gids']))),
                                  'n_test_games': int(len(np.unique(evs['test']['gids']))),
                                  'n_holdout_games': int(len(np.unique(evs['holdout']['gids'])))}
        for name, f in feats.items():
            models = train_bagged(f(tr), tr['y'], args.seeds, args.num_leaves, args.num_trees)
            for ev, s in evs.items():
                if len(s['y']):
                    p, _ = predict_bagged(models, f(s))
                    pooled[ev][name].append(p)
                    row[f'{ev}_{name}'] = float(log_loss(p, s['y']).mean())
        for ev, s in evs.items():
            for k in ('y', 'gids', 'ts'):
                pooled[ev][k].append(s[k])
        periods.append(row)
        print(f"{label}: train {row['n_train_games']:,} games, test {row['n_test_games']:,}; test LL "
              + ', '.join(f"{n} {row[f'test_{n}']:.4f}" for n in feats) + f' ({time.time() - t0:.0f}s)', flush=True)

    results: dict[str, object] = {'args': vars(args), 'periods': periods}
    for ev in ('test', 'holdout'):
        P = {k: np.concatenate(v) for k, v in pooled[ev].items()}
        base_ll = log_loss(P['base'], P['y'])
        res: dict[str, object] = {'n_games': int(len(np.unique(P['gids'])))}
        for name in feats:
            ll = log_loss(P[name], P['y'])
            r: dict[str, object] = {'log_loss': float(ll.mean()), 'accuracy': float(((P[name] > 0.5) == P['y']).mean())}
            if name != 'base':
                r['diff_vs_base'] = boot_ci(ll - base_ll, P['gids'])
            if name == 'logit_prog':
                r['diff_vs_fixed'] = boot_ci(ll - log_loss(P['logit_fixed'], P['y']), P['gids'])
            res[name] = r
        results[ev] = res
        print(f"\n== pooled {ev} 2023-2025: {res['n_games']:,} games ==")
        for name in feats:
            r = res[name]
            extra = ''.join(f"  {k} {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]" for k, v in r.items() if k.startswith('diff'))
            print(f"{name:12s} LL {r['log_loss']:.4f} acc {r['accuracy']:.3f}{extra}")
    with open(args.out, 'w') as fh:
        json.dump(results, fh, indent=1)
    print(f'wrote {args.out} ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()

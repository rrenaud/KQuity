#!/usr/bin/env python3
"""Compare training-set selection rules by late-tournament holdout log loss.

Every arm picks the top --n-games games by its own selection score from the full
unfiltered pool (temporal_quality/cache/unfiltered_all.bin), then trains the
preferred-model recipe (drop_prob=0.9, symmetry augmentation, 100 leaves / 100 trees).

Selection scores (z = logit of the per-game quality score):
  own        z                                   the usual per-game filter
  cab        z + 0.5 * cab_z                     plus a cabinet prior only
  b05/b1/b2  z + beta * ctx                      plus temporal context
  block      ctx (+ 0.01 z to break ties)        whole sessions as blocks
  qf_old     position in quality_filtered/ (the current preferred data, old classifier)

ctx is the mean z of the *other* games in the same cabinet session, shrunk
toward the cabinet mean with a pseudo-count of --k games:
  ctx = (sum_{j in session, j != i} z_j + k * cab_z) / (n_session - 1 + k)

Fairness: holdout games, and every game played on the same cabinet and local day
as a holdout game, are excluded from all arms.

Pairing: the union of all arms is materialized once per seed and each arm is a
row subset of one lgb.Dataset, so arms share sampled states and bin edges.

    python temporal_quality/selection_experiment.py --seeds 0 1 2
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scene_ablation'))

import lightgbm as lgb
import numpy as np
import pandas as pd

from event_codec import read_packed_games, write_packed_games
from leave_one_out import materialize_sym, per_game_logloss, train, load_results, save_results

PROGRESS = os.environ.get('CW_JOB_PROGRESS')


def progress(step, total, msg):
    if PROGRESS:
        with open(PROGRESS, 'a') as f:
            f.write(json.dumps({'t': time.time(), 'step': step, 'total': total, 'msg': msg}) + '\n')


KQ = os.path.join(ROOT, 'kq-rs/target/release/kq')


def kq_materialize(bin_path, drop, seed, tag, sym=True):
    """Rust materialization (bit-identical to materialize_sym). Loads X, y, game_ids into RAM and
    deletes the .npy files (they are large). With sym=False, the Blue/Gold swap is done here in
    RAM instead, which halves the disk footprint."""
    out = os.path.join(HERE, f'cache/mat_{tag}')
    subprocess.run([KQ, 'materialize', '--bin', bin_path, '--drop', str(drop), '--seed', str(seed),
                    *(['--symmetry-augment'] if sym else []), '--out', out], check=True, stdout=subprocess.DEVNULL)
    arrs = {}
    for n in ('states', 'labels', 'game_ids', 'timestamps'):
        f = f'{out}_{n}.npy'
        if os.path.exists(f):
            arrs[n] = np.load(f)
            os.remove(f)
    X, y, g = arrs['states'], arrs['labels'], arrs['game_ids']
    if not sym:
        from symmetry import swap_teams
        n = len(y)
        out = np.empty((2 * n, X.shape[1]), dtype=X.dtype)
        out[:n] = X
        del X
        sX, sy = swap_teams(out[:n], y)
        out[n:] = sX
        del sX
        X, y, g = out, np.concatenate([y, sy]), np.concatenate([g, g])
    return X, y, g


def selection_scores(df, k, hold_ids):
    z = df['z'].to_numpy()
    cab_z = df.groupby('cabinet_id')['z'].transform('mean').to_numpy()
    n = df['session_len'].to_numpy()
    ses_sum = df.groupby('session')['z'].transform('sum').to_numpy()
    ctx = (ses_sum - z + k * cab_z) / (n - 1 + k)
    qf = df['qf_rank'].to_numpy()
    tow = df['tow'].to_numpy()
    arms = {
        'tow05': z + 0.5 * tow,
        'b05tow05': z + 0.5 * ctx + 0.5 * tow,
        'b05tow1': z + 0.5 * ctx + 1.0 * tow,
        'own': z,
        'cab': z + 0.5 * cab_z,
        'b025': z + 0.25 * ctx,
        'b05': z + 0.5 * ctx,
        'b1': z + 1.0 * ctx,
        'b2': z + 2.0 * ctx,
        'block': ctx + 0.01 * z,
        'b05cab': z + 0.5 * ctx + 0.25 * cab_z,
        'b05_10p': np.where(df['player_count'].to_numpy() == 10, z + 0.5 * ctx, -np.inf),
        'qf_old': np.where(np.isnan(qf), -np.inf, -qf),
    }
    return arms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-games', type=int, default=180_000)
    ap.add_argument('--k', type=float, default=5.0)
    ap.add_argument('--arms', nargs='*', default=None)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--drop-prob', type=float, default=0.9)
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--output', default=os.path.join(HERE, 'results_selection.json'))
    args = ap.parse_args()

    df = pd.read_parquet(os.path.join(HERE, 'cache/games_feat.parquet'),
                         columns=['game_id', 'z', 'cabinet_id', 'session', 'session_len', 'qf_rank',
                                  'holdout', 'day', 'scene', 'tourn', 'logins', 'player_count', 'tow'])
    print('Loading holdout...')
    hold_entries = list(read_packed_games(os.path.join(ROOT, 'late_tournament_games/encoded/all_games.bin')))
    hold_ids = {g for g, _ in hold_entries}
    hX, hy, hg = kq_materialize(os.path.join(ROOT, 'late_tournament_games/encoded/all_games.bin'), 0.0, 0, 'holdout')
    hX, hy = np.asarray(hX), np.asarray(hy).astype(np.float64)

    base = selection_scores(df, args.k, hold_ids)
    specs = args.arms or list(base)
    arms, sizes = {}, {}
    for a in specs:
        name, _, n = a.partition('@')
        arms[a] = base[name]
        sizes[a] = int(n) if n else args.n_games

    # eligibility: encoded, not holdout, not on a holdout cabinet-day
    print('Loading unfiltered pool...')
    entries = dict(read_packed_games(os.path.join(HERE, 'cache/unfiltered_all.bin')))
    hold_cd = set(map(tuple, df.loc[df.game_id.isin(hold_ids), ['cabinet_id', 'day']].to_numpy()))
    cd = list(zip(df['cabinet_id'].to_numpy(), df['day'].to_numpy()))
    bad_day = np.fromiter((t in hold_cd for t in cd), dtype=bool, count=len(df))
    elig = df['game_id'].isin(entries.keys()).to_numpy() & ~df['holdout'].to_numpy() & ~bad_day
    print(f'  eligible {elig.sum():,} of {len(df):,} (holdout cabinet-days drop {(bad_day & ~df.holdout).sum():,})')

    sel = {}
    for name, sc in arms.items():
        sc = np.where(elig, sc, -np.inf)
        idx = np.argsort(-sc, kind='stable')[:sizes[name]]
        idx = idx[np.isfinite(sc[idx])]
        sel[name] = df['game_id'].to_numpy()[idx]
        d = df.iloc[idx]
        print(f'  {name:>7}: {len(idx):,} games  tourn {d.tourn.mean():.3f}  logins {d.logins.mean():.2f}  '
              f'10p {(d.player_count == 10).mean():.3f}  fpkql {(d.scene == "fpkql").mean():.3f}  '
              f'overlap-own {np.isin(sel[name], sel.get(specs[0], sel[name])).mean():.3f}')

    union = np.unique(np.concatenate(list(sel.values())))
    print(f'  union {len(union):,} games')
    pool_bin = os.path.join(HERE, 'cache/pool_union.bin')
    write_packed_games(((int(g), entries[int(g)]) for g in union), pool_bin)
    del entries
    gid_index = {int(g): i for i, g in enumerate(union)}
    member = {name: np.isin(union, ids) for name, ids in sel.items()}

    res = load_results(args.output) or {'config': vars(args), 'runs': {},
                                        'sel_sizes': {k: int(len(v)) for k, v in sel.items()}}
    runs = res['runs']
    total = len(args.seeds) * len(arms)
    step = sum(1 for s in args.seeds for a in arms if f'{a}|{s}' in runs)
    for seed in args.seeds:
        todo = [a for a in arms if f'{a}|{seed}' not in runs]
        if not todo:
            continue
        t0 = time.time()
        X, y, gids = kq_materialize(pool_bin, args.drop_prob, seed, 'pool')
        row_game = np.fromiter((gid_index[int(g)] for g in gids), dtype=np.int64, count=len(gids))
        print(f'seed {seed}: {len(y):,} rows in {time.time() - t0:.0f}s')
        full = lgb.Dataset(X, y.astype(np.float32), free_raw_data=False,
                           params={'verbose': -1, 'num_threads': args.threads})
        full.construct()
        for name in todo:
            t0 = time.time()
            rows = np.flatnonzero(member[name][row_game]).astype(np.int32)
            model = train(full.subset(rows), 100, 100, args.threads)
            pred = model.predict(hX, num_threads=args.threads)
            uniq, s, c = per_game_logloss(pred, hy, hg)
            runs[f'{name}|{seed}'] = {'arm': name, 'seed': seed, 'rows': int(len(rows)),
                                      'log_loss': float(s.sum() / c.sum()),
                                      'game_ids': [int(g) for g in uniq] if name == specs[0] else None,
                                      'game_ll_sum': [round(float(v), 5) for v in s],
                                      'game_ll_n': [int(v) for v in c]}
            save_results(args.output, res)
            step += 1
            progress(step, total, f'seed {seed} {name} {runs[f"{name}|{seed}"]["log_loss"]:.5f}')
            print(f'  {name:>7}: log loss {runs[f"{name}|{seed}"]["log_loss"]:.5f} ({time.time() - t0:.0f}s)')
        del X, y, gids, full, row_game

    ref = specs[0]
    print(f'\nmean log loss (milli-nats delta vs {ref}, paired):')
    for name in arms:
        d = [1000 * (runs[f'{name}|{s}']['log_loss'] - runs[f'{ref}|{s}']['log_loss'])
             for s in args.seeds if f'{name}|{s}' in runs and f'{ref}|{s}' in runs]
        ll = np.mean([runs[f'{name}|{s}']['log_loss'] for s in args.seeds if f'{name}|{s}' in runs])
        print(f'  {name:>7}: {ll:.5f}  delta {np.mean(d):+.3f} +- {np.std(d, ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0:.3f}  {np.round(d, 2)}')


if __name__ == '__main__':
    main()

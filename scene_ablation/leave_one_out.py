#!/usr/bin/env python3
"""Leave-one-scene/cabinet-out ablation: which training data hurts tournament loss?

For each scene (or cabinet), retrain the preferred-model recipe without that
group's games and measure the change in late-tournament holdout log loss.

    delta = loss(train without group) - loss(train on everything)

delta < 0  -> removing the group HELPS (its data hurts tournament loss)
delta > 0  -> removing the group HURTS (its data is useful)

Removing N games also shrinks the training set, which on its own raises loss.
To separate "this scene's data is bad" from "less data", we also drop N random
games at several sizes and interpolate the expected size-only delta. The
reported `excess` is delta minus that size-matched random-drop delta.

Pairing: the full pool is materialized ONCE per seed (the drop_prob RNG is a
single stream, so re-materializing after removing games would resample every
game's states). Ablations are row masks on that one matrix, built as
lgb.Dataset.subset of one constructed Dataset, so bin boundaries and sampled
states are identical between baseline and ablation. The only difference
between paired runs is the removed games.

Usage (from the repo root):
    python scene_ablation/leave_one_out.py --group-by scene
    python scene_ablation/leave_one_out.py --group-by cabinet --min-train-games 2000
    python scene_ablation/report.py scene_ablation/results_scene.json

Results are written after every run; re-running with the same --output resumes.
"""

import argparse
import gc
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import lightgbm as lgb
import numpy as np
import pandas as pd

from event_codec import read_packed_games, materialize_entries
from symmetry import swap_teams

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MAP = os.path.join(HERE, 'cabinet_scene_map.json')
UNKNOWN = '<unknown>'


# --------------------------------------------------------------------------
# Game -> cabinet / scene
# --------------------------------------------------------------------------

def load_game_groups(game_csv: str, map_path: str) -> pd.DataFrame:
    """Return DataFrame indexed by game_id with columns cabinet, scene."""
    header = pd.read_csv(game_csv, nrows=0).columns.tolist()
    id_col = 'id' if 'id' in header else ('game_id' if 'game_id' in header else header[0])
    csv_scene_col = 'scene_name' if 'scene_name' in header else None
    use = [id_col] + [c for c in ('cabinet_id', 'cabinet_name') if c in header]
    if csv_scene_col:
        use.append(csv_scene_col)
    df = pd.read_csv(game_csv, usecols=use).rename(
        columns={id_col: 'game_id', **({csv_scene_col: 'csv_scene'} if csv_scene_col else {})})

    cab_map = pd.DataFrame(json.load(open(map_path)))
    by_id = cab_map.set_index('cabinet_id')
    # Cabinet names are not unique across scenes (e.g. 'toshi'), so prefer ids.
    name_counts = cab_map['cabinet_name'].value_counts()
    by_name = cab_map[cab_map['cabinet_name'].map(name_counts) == 1].set_index('cabinet_name')

    if 'cabinet_id' in df.columns:
        cid = pd.to_numeric(df['cabinet_id'], errors='coerce')
        df['scene'] = cid.map(by_id['scene_name'])
        cname = cid.map(by_id['cabinet_name'])
        df['cabinet'] = (df['scene'].fillna('?') + '/' + cname.fillna(cid.astype('Int64').astype(str)))
    else:
        df['scene'] = df['cabinet_name'].map(by_name['scene_name'])
        df['cabinet'] = df['scene'].fillna('?') + '/' + df['cabinet_name'].astype(str)

    # A scene name column in game.csv (if any) wins over the API mapping.
    if csv_scene_col:
        df['scene'] = df['csv_scene'].where(df['csv_scene'].notna(), df['scene'])

    df['scene'] = df['scene'].fillna(UNKNOWN)
    df['cabinet'] = df['cabinet'].fillna(UNKNOWN)
    return df.drop_duplicates('game_id').set_index('game_id')[['cabinet', 'scene']]


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def materialize_sym(entries, drop_prob, seed):
    X, y, gids, ts = materialize_entries(entries, drop_state_probability=drop_prob, seed=seed)
    sX, sy = swap_teams(X, y)
    return (np.concatenate([X, sX]), np.concatenate([y, sy]),
            np.concatenate([gids, gids]), np.concatenate([ts, ts]))


def per_game_logloss(pred, y, gids):
    """Sum and count of per-state log loss, grouped by game id."""
    p = np.clip(pred, 1e-15, 1 - 1e-15)
    ll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    uniq, inv = np.unique(gids, return_inverse=True)
    return uniq, np.bincount(inv, weights=ll), np.bincount(inv)


def train(ds, leaves, trees, threads):
    params = {'num_leaves': leaves, 'objective': 'binary', 'metric': 'binary_logloss',
              'boosting': 'gbdt', 'verbose': -1, 'num_threads': threads}
    return lgb.train(params, ds, num_boost_round=trees)


# --------------------------------------------------------------------------
# Results file
# --------------------------------------------------------------------------

def load_results(path):
    if path and os.path.exists(path):
        return json.load(open(path))
    return None


def save_results(path, res):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(res, f)
    os.replace(tmp, path)


def run_key(kind, name, seed):
    return f'{kind}|{name}|{seed}'


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--group-by', choices=['scene', 'cabinet'], default='scene')
    ap.add_argument('--train-bin', default='quality_filtered/encoded/all_games.bin')
    ap.add_argument('--holdout-bin', default='late_tournament_games/encoded/all_games.bin')
    ap.add_argument('--game-csv', default='unfiltered_partitioned/game.csv')
    ap.add_argument('--cabinet-map', default=DEFAULT_MAP)
    ap.add_argument('--max-train-games', type=int, default=200_000,
                    help='Top-N games of the (quality-sorted) pool, as in the preferred model')
    ap.add_argument('--min-train-games', type=int, default=1000,
                    help='Only ablate groups with at least this many training games')
    ap.add_argument('--groups', nargs='*', default=None,
                    help='Ablate exactly these groups (ignores --min-train-games). '
                         "'a+b+c' drops the union of a, b and c in one run.")
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--random-fracs', type=float, nargs='*',
                    default=[0.01, 0.03, 0.06, 0.12, 0.25],
                    help='Fractions of training games to drop at random (size-only control)')
    ap.add_argument('--drop-prob', type=float, default=0.9)
    ap.add_argument('--num-leaves', type=int, default=100)
    ap.add_argument('--num-trees', type=int, default=100)
    ap.add_argument('--threads', type=int, default=min(os.cpu_count() or 1, 16))
    ap.add_argument('--output', default=None)
    args = ap.parse_args()
    out = args.output or os.path.join(HERE, f'results_{args.group_by}.json')

    print('Loading game -> cabinet/scene mapping...')
    groups_df = load_game_groups(args.game_csv, args.cabinet_map)
    print(f'  {len(groups_df):,} games mapped')

    print('Loading holdout...')
    hold_entries = list(read_packed_games(args.holdout_bin))
    hold_gid_set = {g for g, _ in hold_entries}
    hX, hy, hg, _ = materialize_sym(hold_entries, 0.0, 0)
    hy_f = hy.astype(np.float64)
    print(f'  {len(hy):,} sym-augmented states from {len(hold_gid_set):,} games')

    print('Loading training pool...')
    pool = [(g, d) for g, d in read_packed_games(args.train_bin) if g not in hold_gid_set]
    pool = pool[:args.max_train_games]
    pool_gids = np.array([g for g, _ in pool], dtype=np.int64)
    game_group = groups_df[args.group_by].reindex(pool_gids).fillna(UNKNOWN).to_numpy()
    hold_group_by_gid = groups_df[args.group_by].reindex(sorted(hold_gid_set)).fillna(UNKNOWN)
    hold_scene_by_gid = groups_df['scene'].reindex(sorted(hold_gid_set)).fillna(UNKNOWN)

    counts = pd.Series(game_group).value_counts()
    print(f'  {len(pool):,} training games, {len(counts)} {args.group_by}s')
    print(f'  unmapped games: {int(counts.get(UNKNOWN, 0)):,}')
    if args.groups:
        missing = {p for g in args.groups for p in g.split('+')} - set(counts.index)
        if missing:
            sys.exit(f'Unknown {args.group_by}s: {sorted(missing)}')
        ablate = list(args.groups)
        print(f'  ablating {len(ablate)} requested {args.group_by} sets')
    else:
        ablate = [g for g, n in counts.items() if n >= args.min_train_games]
        print(f'  ablating {len(ablate)} {args.group_by}s with >= {args.min_train_games} games')

    res = load_results(out) or {
        'config': {k: v for k, v in vars(args).items()},
        'n_train_games': len(pool),
        'train_counts': {str(k): int(v) for k, v in counts.items()},
        'holdout_counts': {str(k): int(v) for k, v in hold_group_by_gid.value_counts().items()},
        'holdout_game_group': {str(g): str(v) for g, v in hold_group_by_gid.items()},
        'holdout_game_scene': {str(g): str(v) for g, v in hold_scene_by_gid.items()},
        'holdout_game_ids': None,
        'runs': {},
    }
    runs = res['runs']

    for seed in args.seeds:
        todo = [('baseline', 'all')]
        todo += [('drop_group', g) for g in ablate]
        todo += [('drop_random', f'{f:g}') for f in args.random_fracs]
        todo = [t for t in todo if run_key(t[0], t[1], seed) not in runs]
        if not todo:
            continue

        print(f'\n=== seed {seed}: materializing full pool (drop_prob={args.drop_prob}) ===')
        t0 = time.time()
        X, y, gids, _ = materialize_sym(pool, args.drop_prob, seed)
        print(f'  {len(y):,} states in {time.time() - t0:.0f}s')
        gid_to_idx = {g: i for i, g in enumerate(pool_gids)}
        row_game = np.fromiter((gid_to_idx[g] for g in gids), dtype=np.int64, count=len(gids))
        row_group = game_group[row_game]

        full_ds = lgb.Dataset(X, y.astype(np.float32), free_raw_data=False,
                              params={'verbose': -1, 'num_threads': args.threads})
        full_ds.construct()
        rng = np.random.default_rng(1_000_003 * (seed + 1))

        for kind, name in todo:
            t0 = time.time()
            if kind == 'baseline':
                keep_games = np.ones(len(pool), dtype=bool)
            elif kind == 'drop_group':
                keep_games = ~np.isin(game_group, name.split('+'))
            else:
                n_drop = int(round(float(name) * len(pool)))
                keep_games = np.ones(len(pool), dtype=bool)
                keep_games[rng.choice(len(pool), size=n_drop, replace=False)] = False
            rows = np.flatnonzero(keep_games[row_game]).astype(np.int32)
            ds = full_ds.subset(rows) if len(rows) < len(y) else full_ds
            model = train(ds, args.num_leaves, args.num_trees, args.threads)
            pred = model.predict(hX, num_threads=args.threads)
            uniq, ll_sum, ll_n = per_game_logloss(pred, hy_f, hg)
            if res['holdout_game_ids'] is None:
                res['holdout_game_ids'] = [int(g) for g in uniq]
            r = {
                'kind': kind, 'name': name, 'seed': seed,
                'n_games_removed': int((~keep_games).sum()),
                'n_rows_trained': int(len(rows)),
                'log_loss': float(ll_sum.sum() / ll_n.sum()),
                'game_ll_sum': [round(float(v), 5) for v in ll_sum],
                'game_ll_n': [int(v) for v in ll_n],
                'elapsed_s': round(time.time() - t0, 1),
            }
            runs[run_key(kind, name, seed)] = r
            save_results(out, res)
            print(f'  [{kind:11s}] {name:28s} removed={r["n_games_removed"]:7,d} '
                  f'll={r["log_loss"]:.5f}  ({r["elapsed_s"]:.0f}s)')
            del model, ds
            gc.collect()

        del X, y, gids, full_ds
        gc.collect()

    print(f'\nDone. Results in {out}')
    print(f'Report: python {os.path.relpath(os.path.join(HERE, "report.py"))} {out}')


if __name__ == '__main__':
    main()

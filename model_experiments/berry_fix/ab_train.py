#!/usr/bin/env python3
"""A/B for the berries_avail fixes (gate use spends a berry, famine respawn, per-version totals).

Same recipe as combined_li_qf/retrain_with_drop.py (config A, within 0.001 log loss of the preferred
model): interleaved QF+LI pool, top 200K games with every holdout game excluded, 10% of states kept
(drop_prob 0.9, seed 42), symmetry augmentation, 100 leaves / 100 trees.
Per seed a random 90% of the games is used (the same games in every arm), so arms are paired.

Run from the root of the code tree being tested (cwd is put on sys.path):
  legacy tree (pre-fix code, e.g. a worktree of the old commit):  --arms legacy
  fixed tree:                                                      --arms fixed fixed_ver
fixed_ver appends the game version id as a 53rd feature.  Writes <out>/preds_<arms>.npz with the
labels, game ids, timestamps and version ids of every holdout state and each arm/seed's
predictions, for analysis in ab_analyze.py.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.getcwd())

import numpy as np
import lightgbm as lgb

from event_codec import read_packed_games, materialize_entries, fast_materialize_from_codec
from symmetry import swap_teams
from data_pool import interleave_dedup

D = os.path.expanduser('~/KQ_hivemind_data')
POOL = [f'{D}/quality_filtered/encoded/all_games.kqg', f'{D}/logged_in_games/encoded/all_games.kqg']
HOLDOUTS = {
    'tourn_old': f'{D}/late_tournament_games/encoded/all_games.kqg',
    'tourn2026': f'{D}/late_tournament_games_2026/encoded/all_games.kqg',
    'wide2026': f'{D}/late_tournament_games_2026/encoded/wide_gt7teams_last10.kqg',
}
MAX_GAMES = 200_000
PARAM = dict(num_leaves=100, objective='binary', metric='binary_logloss', boosting='gbdt', verbose=-1,
             num_threads=24)
TREES = 100


def progress(step: int, total: int, msg: str) -> None:
    print(f'[{step}/{total}] {msg}', flush=True)
    p = os.environ.get('CW_JOB_PROGRESS')
    if p:
        with open(p, 'a') as f:
            f.write(json.dumps({'t': time.time(), 'step': step, 'total': total, 'msg': msg}) + '\n')


def vid_of(entries) -> dict[int, int]:
    return {g: d[0] >> 3 for g, d in entries}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', nargs='+', required=True, choices=['legacy', 'fixed', 'fixed_ver'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-games', type=int, default=MAX_GAMES)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    total_steps = 3 + len(a.arms) * len(a.seeds)

    qf, li = (list(read_packed_games(p)) for p in POOL)
    pool = interleave_dedup(qf, li)
    vids = vid_of(pool)
    ho: dict[str, dict] = {}
    for name, path in HOLDOUTS.items():
        entries = list(read_packed_games(path))
        vids.update(vid_of(entries))
        X, y, g, ts = fast_materialize_from_codec(path)
        sx, sy = swap_teams(X, y)  # evaluate on both orientations, like the preferred-model recipe
        ho[name] = dict(X=np.concatenate([X, sx]), y=np.concatenate([y, sy]), g=np.concatenate([g, g]),
                        ts=np.concatenate([ts, ts]))
        print(f'  holdout {name}: {len(entries)} games, {len(ho[name]["y"]):,} states (sym-augmented)')
    exclude = {int(g) for h in ho.values() for g in np.unique(h['g'])}
    sampled = [(g, d) for g, d in pool if g not in exclude][:a.max_games]
    progress(1, total_steps, f'materializing {len(sampled):,} train games')
    X, y, gids, _ = materialize_entries(sampled, drop_state_probability=0.9, seed=42)
    games = np.unique(gids)
    print(f'  {len(y):,} states from {len(games):,} games; map versions: {np.bincount([vids[int(g)] for g in games])}')
    progress(2, total_steps, 'materialized')

    out: dict[str, np.ndarray] = {}
    for name, h in ho.items():
        out[f'{name}/y'] = h['y']; out[f'{name}/g'] = h['g']; out[f'{name}/ts'] = h['ts']
        out[f'{name}/vid'] = np.array([vids[int(g)] for g in h['g']], dtype=np.uint8)
    step = 2
    for seed in a.seeds:
        rng = np.random.default_rng(seed)
        keep = games[rng.random(len(games)) < 0.9]
        mask = np.isin(gids, keep)
        Xs, ys = X[mask], y[mask]
        vs = np.array([vids[int(g)] for g in gids[mask]], dtype=np.float32)
        sx, sy = swap_teams(Xs, ys)
        Xa, ya, va = np.concatenate([Xs, sx]), np.concatenate([ys, sy]), np.concatenate([vs, vs])
        del sx, sy
        for arm in a.arms:
            t0 = time.time()
            if arm == 'fixed_ver':
                Xt = np.column_stack([Xa, va])
            else:
                Xt = Xa
            model = lgb.train(PARAM, lgb.Dataset(Xt, ya), num_boost_round=TREES)
            for name, h in ho.items():
                Xh = h['X']
                if arm == 'fixed_ver':
                    Xh = np.column_stack([Xh, out[f'{name}/vid'].astype(np.float32)])
                out[f'{name}/pred/{arm}/{seed}'] = model.predict(Xh).astype(np.float32)
            if seed == a.seeds[0]:
                model.save_model(os.path.join(a.out, f'{arm}_seed{seed}.mdl'))
            step += 1
            progress(step, total_steps, f'{arm} seed {seed}: {len(ya):,} train states, {time.time() - t0:.0f}s')
    np.savez_compressed(os.path.join(a.out, f'preds_{"_".join(a.arms)}.npz'), **out)
    print('done')


if __name__ == '__main__':
    main()

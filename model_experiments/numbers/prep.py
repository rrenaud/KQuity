#!/usr/bin/env python3
"""Materialize the fixed inputs of the "numbers" benchmark into cache/*.npy.

Split (that of future_recipe / learning_curves / skill_catboost): train on games before 2026-01-16,
evaluate on the fresh 2026 tournament (10,168), competitive (10,000) and casual (10,000) games.
  qf     the 182K quality-filtered pre-cutoff games, 50% of states
  unf    182K random pre-cutoff games of the whole population (filtered or not), 50% of states
  eval_* all states
60 features: 52 + berry difficulty (frozen pre-cutoff weights) + 6 history columns.
Game bytes come from the version-tagged .kqg files when the game is there, else from the untagged .bin.
"""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path.insert(0, str(ROOT))
from event_codec import read_packed_games, materialize_entries
TQ = ROOT.parent / 'KQuity-tq/temporal_quality/cache'; HD = ROOT.parent / 'KQ_hivemind_data'
W = json.load(open(ROOT / 'models/catboost_nl90/berry_weights.json'))
BW = [W[m] for m in ('map_day', 'map_night', 'map_dusk', 'map_twilight')]
CACHE = HERE / 'cache'; CUT = '2026-01-16'

def work(a):
    chunk, drop, seed = a
    return materialize_entries(chunk, drop_state_probability=drop, seed=seed, berry_difficulty=True,
                               berry_weights=BW, history=True)

def mat(pool, name, games, drop):
    chunks = [(games[i:i + 1000], drop, 1000 + i) for i in range(0, len(games), 1000)]
    parts = pool.map(work, chunks, chunksize=1)
    for j, k in enumerate(('X', 'y', 'g', 't')):
        np.save(CACHE / f'{name}_{k}.npy', np.concatenate([p[j] for p in parts]))
    print(name, len(games), 'games', sum(len(p[1]) for p in parts), 'states', f'{time.time()-T0:.0f}s', flush=True)

T0 = time.time()
if __name__ == '__main__':
    lim = int(sys.argv[1]) if len(sys.argv) > 1 else None
    CACHE.mkdir(exist_ok=True)
    df = pd.read_parquet(TQ / 'games_feat.parquet', columns=['game_id', 'day', 'qf_rank'])
    pre = df[df.day.astype(str) < CUT]
    qf = pre[pre.qf_rank.notna()].sort_values('qf_rank').game_id.to_numpy()
    unf = np.random.default_rng(0).choice(pre.game_id.to_numpy(), len(qf), replace=False)
    ev = {k: dict(read_packed_games(str(TQ / f'eval_time20260116_nohold_{k}.bin'))) for k in ('tourn', 'competitive', 'casual')}
    need = set(qf.tolist()) | set(unf.tolist()) | {g for e in ev.values() for g in e}
    b = {g: d for g, d in read_packed_games(str(TQ / 'unfiltered_all.bin')) if g in need}
    n_tag = 0
    for p in ('quality_filtered', 'logged_in_games', 'late_tournament_games', 'late_tournament_games_2026'):
        for g, d in read_packed_games(str(HD / p / 'encoded/all_games.kqg')):
            if g in need: b[g] = d; n_tag += 1
    print(len(need), 'needed', len(b), 'found', n_tag, 'tagged reads', f'{time.time()-T0:.0f}s', flush=True)
    with Pool(16) as pool:
        for k, e in ev.items():
            mat(pool, f'eval_{k}', [(g, b.get(g, d)) for g, d in e.items()][:lim], 0.0)
        mat(pool, 'qf', [(int(g), b[int(g)]) for g in qf if int(g) in b][:lim], 0.5)
        mat(pool, 'unf', [(int(g), b[int(g)]) for g in unf if int(g) in b][:lim], 0.5)

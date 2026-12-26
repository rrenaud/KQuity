#!/usr/bin/env python3
"""Per-seat worker state for the queen cache, in intent-slot order (the features sort each team's workers by power,
so they do not say which seat is the warrior; the per-seat next-action targets need it).

For every cached state: seat_state.npy, int8 (n_states, 8, 4): worker seats in slot order (slots 1-4 blue, 6-9 gold,
as build_worker_ids.py) x [is_bot, has_food, has_speed, has_wings], from event_codec.walk_game_events' game state
before each event's mutation -- the same convention as the feature rows (vectorize before mutate), so row t
describes the state the features of row t describe. Rows are matched to the cache by timestamp (events after 5 s,
as build_intents); games that disagree are reported and left at zero.

usage: python state_seq/build_seat_state.py [--cache state_seq/cache_scale/queens] [--workers 24]
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO); sys.path.insert(0, HERE)
import event_codec as EC  # noqa: E402
import packed_games  # noqa: E402
from build_intents import TS_TOL  # noqa: E402
from build_queen_cache import SOURCES  # noqa: E402

FLAGS = ('is_bot', 'has_food', 'has_speed', 'has_wings')


def walk(encoded):
    ts, st = [], []
    for rel_ts, op, payload, gs in EC.walk_game_events(encoded):
        if rel_ts > 5.0:
            ts.append(rel_ts)
            st.append([[getattr(w, f) for f in FLAGS] for team in (0, 1) for w in gs.teams[team].workers])
    return np.asarray(ts), np.asarray(st, np.int8).reshape(-1, 8, 4)


def _chunk(args):
    path, wanted = args
    wanted = set(int(x) for x in wanted)
    out = {}
    for g, e in packed_games.read_packed_games(path):
        if g in wanted:
            try:
                out[g] = walk(e)
            except Exception:
                out[g] = None
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', default=os.path.join(HERE, 'cache_scale', 'queens'))
    ap.add_argument('--workers', type=int, default=24)
    a = ap.parse_args(argv)
    d = os.path.join(a.cache, 'all')
    off = np.load(os.path.join(d, 'game_offsets.npy'))
    ts_cache = np.load(os.path.join(d, 'timestamps.npy'), mmap_mode='r')
    gid = np.load(os.path.join(d, 'game_ids.npy'), mmap_mode='r')[off[:-1]].astype(np.int64)
    src = np.load(os.path.join(d, 'source.npy'))
    S = np.zeros((int(off[-1]), 8, 4), np.int8)
    bad = []
    for si, path in enumerate(SOURCES.values()):
        sel = np.flatnonzero(src == si)
        chunks = [c for c in np.array_split(gid[sel], max(1, min(len(sel) // 500, 8 * a.workers))) if len(c)]
        row = {int(g): i for i, g in zip(sel, gid[sel])}
        with Pool(a.workers) as pool:
            for r in pool.imap_unordered(_chunk, [(path, c) for c in chunks]):
                for g, v in r.items():
                    i = row[g]; s, e = off[i], off[i + 1]
                    if v is None or len(v[0]) != e - s or np.abs(v[0] - ts_cache[s:e]).max() > TS_TOL:
                        bad.append(g); continue
                    S[s:e] = v[1]
        print(f'source {si} {path}: {len(sel)} games', flush=True)
    np.save(os.path.join(d, 'seat_state.npy'), S)
    m = S.reshape(-1, 32).astype(np.float32).mean(0).reshape(8, 4)
    print(f'{len(gid)} games, {len(bad)} disagree with the cache (left at zero); mean flag by seat (rows) x '
          f'{FLAGS}:\n{np.round(m, 3)}')


if __name__ == '__main__':
    main()

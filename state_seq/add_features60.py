#!/usr/bin/env python3
"""Add the preferred CatBoost-60 model's 60 input features to a pooled state_seq cache (build_queen_cache.py,
build_cv_pool.py layout: <cache>/all/ with source.npy naming each game's .kqg).

Writes <cache>/all/features60_lag.npy (n, 60) float32: the current materializer's features
(materialize_entries with berry_difficulty, the preferred model's berry_weights.json and history=True;
columns 0-51 with the fixed berries_avail, 52-53 berry difficulty, 54-59 game history), with one change for
sequence targets:

  column 51 (berries_avail) is lagged. The state before event t checks the 90 s famine respawn at ts_t
  (event_codec.respawn_berries_if_due), so a respawn between ts_{t-1} and ts_t tells the model the next
  event's time. Berries on the map only ever increase by that respawn, and during a famine event t-1 cannot
  take a berry off the map, so where column 51 rises from row t-1 to row t (same game), row t keeps row t-1's
  value; the respawn shows from row t+1 on. History columns are already anchored at the previous event, and
  column 49 (snail) is lagged at batch time (train_rnn.Games, --extras lagged).

Checks: same states per game as the cache (timestamps within 6 ms), and columns 0-50 equal to the cache's
features (the old materializer differs only in column 51).

usage: python state_seq/add_features60.py --cache state_seq/cache_scale/queens
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO); sys.path.insert(0, HERE)
COL_BERRIES = 51
TS_TOL = 0.006


def _chunk(args):
    path, wanted = args
    import packed_games
    from event_codec import materialize_entries
    # the preferred model's berry weights (win_model.load_win_model reads the same file; catboost itself is not
    # needed to build features)
    weights = json.load(open(os.path.join(os.path.dirname(os.path.realpath(os.path.join(REPO, 'current_preferred_model.mdl'))),
                                          'berry_weights.json')))
    weights = [weights[m] for m in ('map_day', 'map_night', 'map_dusk', 'map_twilight')]  # as win_model.WinModel
    wanted = set(int(x) for x in wanted)
    X, y, g, ts = materialize_entries([(gg, e) for gg, e in packed_games.read_packed_games(path) if gg in wanted],
                                      berry_difficulty=True, berry_weights=weights, history=True)
    return np.asarray(X, np.float32), np.asarray(g, np.int64), np.asarray(ts, np.float32)


def lag_berries(X, off):
    v = X[:, COL_BERRIES]
    rise = np.r_[False, v[1:] > v[:-1] + 1e-6]
    rise[off[:-1]] = False  # first row of a game
    out = v.copy()
    out[rise] = v[np.flatnonzero(rise) - 1]
    X[:, COL_BERRIES] = out
    return int(rise.sum())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', required=True)
    ap.add_argument('--workers', type=int, default=24)
    a = ap.parse_args(argv)
    t0 = time.time()
    meta_path = os.path.join(a.cache, 'meta.json')
    meta = json.load(open(meta_path))
    paths = list(meta['sources'].values()) if isinstance(meta['sources'], dict) else None
    if paths is None:
        raise SystemExit('meta.json sources must map name -> .kqg path (build_queen_cache.py layout)')
    d = os.path.join(a.cache, 'all')
    off = np.load(os.path.join(d, 'game_offsets.npy'))
    gid = np.load(os.path.join(d, 'game_ids.npy'), mmap_mode='r')[off[:-1]]
    src = np.load(os.path.join(d, 'source.npy'))
    ts_c = np.load(os.path.join(d, 'timestamps.npy'))
    F_old = np.load(os.path.join(d, 'features.npy'), mmap_mode='r')
    n = int(off[-1])
    out = np.lib.format.open_memmap(os.path.join(d, 'features60_lag.npy.tmp'), mode='w+', dtype=np.float32, shape=(n, 60))
    pos = {int(g): i for i, g in enumerate(gid)}
    jobs = []
    for si, path in enumerate(paths):
        ids = np.asarray(gid)[src == si]
        jobs += [(path, c) for c in np.array_split(ids, max(1, min(len(ids) // 1000, 8 * a.workers))) if len(c)]
    bad, done = [], 0
    with Pool(a.workers) as pool:
        for X, g, ts in pool.imap_unordered(_chunk, jobs):
            o = np.r_[np.flatnonzero(np.r_[True, g[1:] != g[:-1]]), len(g)]
            for j in range(len(o) - 1):
                i = pos[int(g[o[j]])]
                s, e = off[i], off[i + 1]
                if o[j + 1] - o[j] != e - s or np.abs(ts[o[j]:o[j + 1]] - ts_c[s:e]).max() > TS_TOL:
                    bad.append(int(g[o[j]])); continue
                out[s:e] = X[o[j]:o[j + 1]]
                done += 1
    if bad:
        raise SystemExit(f'{len(bad)} games disagree with the cache (e.g. {bad[:5]}); nothing written')
    assert done == len(gid), (done, len(gid))
    # columns 0-50 must equal the cache's (old-materializer) features
    chk = np.random.default_rng(0).choice(n, size=min(n, 2_000_000), replace=False)
    chk.sort()
    diff = np.abs(out[chk, :51] - np.asarray(F_old[chk, :51])).max()
    assert diff < 1e-4, f'columns 0-50 differ from the cache by {diff}'
    raw_changed = float(np.mean(np.abs(out[chk, COL_BERRIES] - np.asarray(F_old[chk, COL_BERRIES])) > 1e-6))
    lagged = lag_berries(out, off)
    out.flush(); del out
    os.replace(os.path.join(d, 'features60_lag.npy.tmp'), os.path.join(d, 'features60_lag.npy'))
    meta['features60_lag'] = dict(model=os.path.realpath(os.path.join(REPO, 'current_preferred_model.mdl')),
                                  berries_col_differs_from_old_frac=raw_changed, berries_rows_lagged=lagged,
                                  cols_0_50_max_diff=float(diff), seconds=round(time.time() - t0))
    json.dump(meta, open(meta_path, 'w'), indent=1)
    print(json.dumps(meta['features60_lag'], indent=1))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Add the preferred CatBoost-54 inputs to a state_seq cache: <cache>/<split>/features54.npy.

The cache's `features` were materialized before the 2026-12-18 berries_avail fix (feature 51 is stale) and
have no berry-difficulty counts. This re-materializes every cached game from its source .kqg with the fixed
codec, berry_difficulty=True and the exact weights of models/catboost_berryfix/berry_weights.json (what
win_model.load_win_model expects), and aligns the rows to the cache: within each game, rows align by position when
the counts match, otherwise each cache row takes the codec row with the nearest timestamp. Rows whose nearest codec timestamp is off by more than 6 ms are
counted (tourn2026 has 28 games with one state fewer in the codec than in the CSV-built cache: there the
missing row takes its neighbour's features). Games the fixed codec does not produce keep their old 52 features with NaN difficulty counts (listed in
the meta). Features 0-50 are checked against the cache on aligned rows.

usage: python state_seq/build_features54.py --cache state_seq/cache_scale/n200000 [--splits ...] [--workers 16]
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
sys.path.insert(0, HERE); sys.path.insert(0, REPO)
from build_data import data_path, load_split  # noqa: E402
import build_events as BE  # noqa: E402

WEIGHTS = os.path.join(REPO, 'models', 'catboost_berryfix', 'berry_weights.json')
MAPS = ('map_day', 'map_night', 'map_dusk', 'map_twilight')
TOL = 0.006


def _chunk(args):
    import event_codec as EC
    import packed_games
    path, wanted, bw = args
    wanted = set(int(x) for x in wanted)
    entries = [(g, e) for g, e in packed_games.read_packed_games(path) if g in wanted]
    X, y, g, ts = EC.materialize_entries(entries, drop_state_probability=0.0, berry_difficulty=True,
                                         berry_weights=bw)
    return X, g, ts


def build(cache, split, workers):
    t0 = time.time()
    w = json.load(open(WEIGHTS)); bw = [w[m] for m in MAPS]
    d = load_split(split, ['game_offsets', 'game_ids', 'timestamps', 'features'], out=cache)
    off = np.asarray(d['game_offsets']); gids = np.asarray(d['game_ids'])[off[:-1]]
    ts_c = np.asarray(d['timestamps'], np.float64)
    path = data_path(BE.SOURCES[split])
    chunks = [c for c in np.array_split(gids, max(1, min(len(gids) // 500, 4 * workers))) if len(c)]
    with Pool(workers) as pool:
        parts = pool.map(_chunk, [(path, c, bw) for c in chunks])
    X = np.concatenate([p[0] for p in parts]); g = np.concatenate([p[1] for p in parts])
    ts = np.concatenate([p[2] for p in parts]).astype(np.float64)
    # codec rows grouped by game (materialize keeps each game's rows contiguous and in time order)
    order = np.argsort(g, kind='stable')
    g, ts, X = g[order], ts[order], X[order]
    ug, start = np.unique(g, return_index=True)
    end = np.r_[start[1:], len(g)]
    pos = {int(x): (s, e) for x, s, e in zip(ug, start, end)}
    n = int(off[-1])
    out = np.empty((n, X.shape[1]), np.float32)
    src = np.empty(n, np.int64)
    missing, off_rows, bad_games = [], 0, 0
    for i, gid in enumerate(gids):
        s, e = off[i], off[i + 1]
        if int(gid) not in pos:
            missing.append(int(gid)); src[s:e] = -1; continue
        cs, ce = pos[int(gid)]
        t = ts[cs:ce]
        if ce - cs == e - s:  # same rows: align by position (several events can share a timestamp)
            err = np.abs(t - ts_c[s:e]) > TOL
            off_rows += int(err.sum()); bad_games += int(err.any())
            src[s:e] = np.arange(cs, ce)
            continue
        j = np.clip(np.searchsorted(t, ts_c[s:e]), 0, len(t) - 1)
        jm = np.clip(j - 1, 0, len(t) - 1)
        j = np.where(np.abs(t[jm] - ts_c[s:e]) <= np.abs(t[j] - ts_c[s:e]), jm, j)
        err = np.abs(t[j] - ts_c[s:e]) > TOL
        off_rows += int(err.sum()); bad_games += int(err.any() or (ce - cs) != (e - s))
        src[s:e] = cs + j
    old = np.asarray(d['features'])
    out[:] = X[np.maximum(src, 0)]
    # games the fixed codec drops (e.g. fails to decode): old 52 features, NaN difficulty counts
    out[src < 0, :52] = old[src < 0]; out[src < 0, 52:] = np.nan
    diff = (np.abs(out[:, :51] - old[:, :51]).max(1) > 1e-4) & (src >= 0)
    meta = dict(split=split, rows=n, games=len(gids), codec_missing_games=missing, mismatched_games=bad_games, rows_ts_off=off_rows,
                rows_feat0_50_differ=int(diff.sum()), berries_avail_changed=float((out[:, 51] != old[:, 51]).mean()),
                seconds=round(time.time() - t0, 1), weights=WEIGHTS)
    np.save(os.path.join(cache, split, 'features54.npy'), out)
    print(json.dumps(meta), flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--splits', default='val,tourn_old,tourn2026,train')
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    os.chdir(REPO)
    metas = {s: build(a.cache, s, a.workers) for s in a.splits.split(',')}
    p = os.path.join(a.cache, 'features54_meta.json')
    old = json.load(open(p)) if os.path.exists(p) else {}
    old.update(metas)
    json.dump(old, open(p, 'w'), indent=1)


if __name__ == '__main__':
    main()

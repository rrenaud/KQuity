#!/usr/bin/env python3
"""Map heat targets: where on the screen things happen in the next WINDOW seconds of game play.

The packed codec drops kill and glance positions, so this reads the raw event CSVs (unfiltered_partitioned,
keyed by game id) for the cache's games.

  heat_cnt   uint8   (n, CH, ROWS, COLS)  counts of positioned events per screen cell with
                                          ts_{t-1} < ts <= ts_{t-1} + WINDOW (ts_{t-1} = events/ev_ts_prev.npy).
  heat_expo  float32 (n,)                 min(WINDOW, t_end - ts_{t-1}), t_end = victory.

Channels: 0 combat (playerKill at the kill position, glance = two players bumping), 1 everything with a position
(combat, berry deposits and kick-ins at the hole, gate use / tag / reserve at the gate, snail mount / dismount /
eat / escape at the snail). Positions are in the codec's frame, gold hive on the left (x mirrored for
gold_on_left=False games, as fast_materialize._build_map_lookups does); swap (symmetry.swap_teams) mirrors the
columns. y is the raw screen y, ROWS bands of the 1080-pixel screen.

usage: python state_seq/build_heat.py --cache state_seq/cache_scale/n25000 [--splits train,val]
"""
import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO); sys.path.insert(0, HERE)
from build_data import load_split  # noqa: E402

RAW = os.path.join(REPO, 'unfiltered_partitioned')
WINDOW = 10.0
COLS, ROWS = 8, 4
W_PX, H_PX = 1920, 1080
CHANNELS = ('combat', 'all')
CH = len(CHANNELS)
COMBAT = ('playerKill', 'glance')
POSITIONED = COMBAT + ('berryDeposit', 'berryKickIn', 'useMaiden', 'blessMaiden', 'reserveMaiden',
                       'getOnSnail', 'getOffSnail', 'snailEat', 'snailEscape')
KEEP = POSITIONED + ('gamestart', 'mapstart', 'victory')
HEAT_ARRAYS = ('heat_cnt', 'heat_expo')


def _scan(args):
    """Raw events of the wanted games in one partition file: {gid: DataFrame}."""
    path, wanted = args
    df = pd.read_csv(path, usecols=['timestamp', 'event_type', 'values', 'game_id'], dtype={'values': str})
    df = df[df.game_id.isin(wanted) & df.event_type.isin(KEEP)]
    return {int(g): x for g, x in df.groupby('game_id')} if len(df) else {}


def game_events(df):
    """(rel_ts sorted, cell index (m,), is_combat (m,), t_end) or None, in the codec's frame and time base."""
    df = df.assign(ts=pd.to_datetime(df.timestamp, format='ISO8601', utc=True)).sort_values('ts', kind='stable')
    gs = df[df.event_type == 'gamestart']
    ms = df[df.event_type == 'mapstart']
    vic = df[df.event_type == 'victory']
    if not len(gs) or not len(ms) or not len(vic):
        return None
    t0 = gs.ts.iloc[0]
    gold_on_left = ms['values'].iloc[0][1:-1].split(',')[1] == 'True'
    rel = ((df.ts - t0).dt.total_seconds() * 100).round() / 100  # centiseconds, as the codec
    t_end = float(rel[vic.index[0]])
    pos = df.event_type.isin(POSITIONED).to_numpy()
    vals = df['values'].to_numpy()[pos]
    xy = np.array([[int(v) for v in s[1:-1].split(',')[:2]] for s in vals], np.float64).reshape(-1, 2)
    x = xy[:, 0] if gold_on_left else W_PX - xy[:, 0]
    col = np.clip((x * COLS // W_PX).astype(int), 0, COLS - 1)
    row = np.clip((xy[:, 1] * ROWS // H_PX).astype(int), 0, ROWS - 1)
    return (rel.to_numpy()[pos], row * COLS + col, df.event_type.isin(COMBAT).to_numpy()[pos], t_end)


def window_heat(ets, cell, combat, t_end, prev):
    """Counts per (channel, cell) over prev < ts <= prev + WINDOW, and the exposure."""
    m = len(ets)
    inc = np.zeros((m, CH, ROWS * COLS), np.int32)
    inc[np.arange(m), 1, cell] = 1
    inc[np.arange(m)[combat], 0, cell[combat]] = 1
    cum = np.concatenate([np.zeros((1, CH, ROWS * COLS), np.int32), np.cumsum(inc, 0)])
    lo = np.searchsorted(ets, prev + 1e-6, side='right')
    hi = np.searchsorted(ets, prev + WINDOW + 1e-6, side='right')
    cnt = (cum[hi] - cum[lo]).reshape(len(prev), CH, ROWS, COLS)
    expo = np.clip(np.minimum(WINDOW, t_end - prev), 1e-3, None)
    return np.clip(cnt, 0, 255).astype(np.uint8), expo.astype(np.float32)


def _per_game(args):
    gid, df, prev, n_kill_rows = args
    r = game_events(df)
    if r is None:
        return gid, None
    ets, cell, combat, t_end = r
    cnt, expo = window_heat(ets, cell, combat, t_end, prev)
    pos_types = df.event_type.to_numpy()[df.event_type.isin(POSITIONED).to_numpy()]
    kill_ts = ets[(pos_types == 'playerKill') & (ets > 5.0)]
    return gid, (cnt, expo, kill_ts, n_kill_rows)


def build_split(cache, name, workers, files):
    d = load_split(name, ['game_offsets', 'game_ids', 'timestamps'], out=cache)
    ts_cache = np.asarray(d['timestamps'], np.float64)
    kill_row = np.load(os.path.join(cache, name, 'events', 'ev_op.npy')) == 12  # event_codec.OP_PLAYER_KILL
    off = np.asarray(d['game_offsets']); gids = np.asarray(d['game_ids'])[off[:-1]]
    prev = np.load(os.path.join(cache, name, 'events', 'ev_ts_prev.npy')).astype(np.float64)
    wanted = set(int(g) for g in gids)
    t0 = time.time()
    raw = {}
    with Pool(workers) as pool:
        for r in pool.imap_unordered(_scan, [(f, wanted) for f in files], chunksize=4):
            for g, x in r.items():
                raw[g] = pd.concat([raw[g], x]) if g in raw else x
    print(f'{name}: raw events for {len(raw)}/{len(gids)} games in {time.time() - t0:.0f} s', flush=True)
    n = int(off[-1])
    out = {'heat_cnt': np.zeros((n, CH, ROWS, COLS), np.uint8), 'heat_expo': np.zeros(n, np.float32)}
    missing = []
    jobs = [(int(g), raw[int(g)], prev[off[i]:off[i + 1]], ts_cache[off[i]:off[i + 1]][kill_row[off[i]:off[i + 1]]])
            for i, g in enumerate(gids) if int(g) in raw]
    kill_mismatch = []
    where = {int(g): i for i, g in enumerate(gids)}
    with Pool(workers) as pool:
        for gid, r in pool.imap_unordered(_per_game, jobs, chunksize=64):
            if r is None:
                missing.append(gid); continue
            i = where[gid]
            kr, kc = r[2], r[3]  # raw kill times vs the cache's kill rows: same time base and frame check
            if len(kr) != len(kc) or (len(kr) and np.abs(np.sort(kr) - np.sort(kc)).max() > 0.02):
                kill_mismatch.append(gid); missing.append(gid); continue
            out['heat_cnt'][off[i]:off[i + 1]] = r[0]; out['heat_expo'][off[i]:off[i + 1]] = r[1]
    missing += [int(g) for g in gids if int(g) not in raw]
    print(f'{name}: {len(kill_mismatch)} games whose raw kill times disagree with the cache (dropped)', flush=True)
    return out, missing


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', required=True)
    ap.add_argument('--splits', default='train,val')
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--raw', default=RAW)
    a = ap.parse_args(argv)
    files = sorted(glob.glob(os.path.join(a.raw, 'gameevents_*.csv.gz')))
    meta_path = os.path.join(a.cache, 'heat_meta.json')
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {'splits': {}}
    meta.update(channels=CHANNELS, window=WINDOW, rows=ROWS, cols=COLS)
    for name in a.splits.split(','):
        t0 = time.time()
        arrs, missing = build_split(a.cache, name, a.workers, files)
        info = dict(states=len(arrs['heat_expo']), missing_games=len(missing), missing_examples=missing[:5],
                    seconds=round(time.time() - t0, 1))
        # missing games keep zero counts with zero exposure: the loss ignores them
        outd = os.path.join(a.cache, name, 'heat')
        os.makedirs(outd, exist_ok=True)
        for k, v in arrs.items():
            np.save(os.path.join(outd, k + '.npy'), v)
        ok = arrs['heat_expo'] > 0
        rate = arrs['heat_cnt'][ok].sum(0) / arrs['heat_expo'][ok].sum()  # events per second per cell
        info['per_second'] = {c: np.round(rate[k], 3).tolist() for k, c in enumerate(CHANNELS)}
        print(f"{name}: {info['states']} states, {len(missing)} games without raw events, {info['seconds']} s",
              flush=True)
        for k, c in enumerate(CHANNELS):
            print(f'  {c} events/s per cell (row 0 = bottom of the screen, gold hive left):')
            for r in range(ROWS - 1, -1, -1):
                print('   ' + ' '.join(f'{v:6.3f}' for v in rate[k, r]))
        meta['splits'][name] = info
        json.dump(meta, open(meta_path, 'w'), indent=1)


if __name__ == '__main__':
    main()

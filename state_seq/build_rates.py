#!/usr/bin/env python3
"""Per-player rate targets over the next minute of game play: how many berries each player banks, how many
queens / warriors / drones they kill and how often they die, plus how far the snail moves.

  rate_cnt   uint8   (n, 10, S)  counts of each STAT per player slot (build_intents slot order) over events
                                 t, t+1, ... with ts <= ts_{t-1} + WINDOW (anchored at the previous event, as
                                 build_intents.int_win, so the inputs know the window start).
  rate_expo  float32 (n,)        window length actually played: min(WINDOW, t_end - ts_{t-1}), t_end = victory.
                                 Counts are Poisson with mean rate * expo, so a row near the end of a game is a
                                 short exposure, not a zero.
  snail_d    float32 (n,)        snail displacement over the same window, feature-49 units (screen widths,
                                 blue-favourable positive): feature 49 at the last row in the window minus
                                 snail_lag (the snail at ts_{t-1}). Swap: negate.

STATS: berries (deposits + kicks into the kicker's own hive), kill_queen, kill_warrior, kill_drone, deaths
(combat and snail). Under symmetry.swap_teams the slots roll by 5 (SLOT_SWAP), stats are unchanged.

usage: python state_seq/build_rates.py --cache state_seq/cache_scale/n25000 [--splits train,val]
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
import packed_games  # noqa: E402
import event_codec as EC  # noqa: E402
from build_data import data_path, load_split  # noqa: E402
from build_events import SOURCES, TS_TOL  # noqa: E402
from build_intents import A, N_PLAYERS, actions_of  # noqa: E402

STATS = ('berries', 'kill_queen', 'kill_warrior', 'kill_drone', 'deaths')
S = len(STATS)
WINDOW = 60.0
ACTION_STAT = {A['deposit']: 0, A['kick_own']: 0, A['kill_queen']: 1, A['kill_soldier']: 2, A['kill_worker']: 3,
               A['die']: 4}
RATE_ARRAYS = ('rate_cnt', 'rate_expo', 'snail_d')


def walk_rates(encoded, info_by_map):
    """(ts, prev_ts, per-row stat increments (n, 10, S), t_end) of the kept rows, or None."""
    map_idx, _, _ = EC.game_version.unpack_header(encoded[0])
    maiden_info = info_by_map[EC.MAP_NAMES[map_idx]]
    ts, prev, inc = [], [], []
    prev_ts, t_end = 0.0, None
    try:
        for rel_ts, op, payload, gs in EC.walk_game_events(encoded):
            if rel_ts > 5.0:
                row = np.zeros((N_PLAYERS, S), np.int16)
                for s, a in actions_of(op, payload, gs, maiden_info):
                    if a in ACTION_STAT:
                        row[s, ACTION_STAT[a]] += 1
                ts.append(rel_ts); prev.append(prev_ts); inc.append(row)
            if op == EC.OP_VICTORY and t_end is None:
                t_end = rel_ts
            prev_ts = rel_ts
    except Exception:
        return None
    if t_end is None or not ts:
        return None
    return np.asarray(ts), np.asarray(prev), np.stack(inc), t_end


def window_counts(ts, prev, inc, t_end, window):
    """Counts over events u >= t with ts_u <= prev_t + window, and the exposure."""
    cum = np.concatenate([np.zeros((1,) + inc.shape[1:], np.int32), np.cumsum(inc, 0, dtype=np.int32)])
    hi = np.searchsorted(ts, prev + window + 1e-9, side='right')
    hi = np.maximum(hi, np.arange(len(ts)))
    cnt = cum[hi] - cum[np.arange(len(ts))]
    expo = np.clip(np.minimum(window, t_end - prev), 1e-3, None)
    return np.clip(cnt, 0, 255).astype(np.uint8), expo.astype(np.float32), hi


def _chunk(args):
    path, wanted = args
    wanted = set(int(x) for x in wanted)
    info = {k: v['maiden_info'] for k, v in json.load(open(os.path.join(REPO, 'map_structure_info.json'))).items()}
    return {g: walk_rates(e, info) for g, e in packed_games.read_packed_games(path) if g in wanted}


def build_split(cache, name, workers):
    d = load_split(name, ['game_offsets', 'game_ids', 'timestamps', 'features'], out=cache)
    off = np.asarray(d['game_offsets']); gids = np.asarray(d['game_ids'])[off[:-1]]
    ts_cache = np.asarray(d['timestamps'], np.float64)
    f49 = np.asarray(d['features'][:, 49], np.float32)
    snail_lag = np.load(os.path.join(cache, name, 'events', 'snail_lag.npy'))
    path = data_path(SOURCES[name])
    chunks = np.array_split(gids, max(1, min(len(gids) // 500, 4 * workers)))
    walked = {}
    with Pool(workers) as pool:
        for r in pool.imap_unordered(_chunk, [(path, c) for c in chunks if len(c)]):
            walked.update(r)
    n = int(off[-1])
    out = {'rate_cnt': np.zeros((n, N_PLAYERS, S), np.uint8), 'rate_expo': np.zeros(n, np.float32),
           'snail_d': np.zeros(n, np.float32)}
    bad = []
    for i, g in enumerate(gids):
        r = walked.get(int(g))
        s, e = off[i], off[i + 1]
        if r is None or len(r[0]) != e - s or np.abs(r[0] - ts_cache[s:e]).max() > TS_TOL:
            bad.append(int(g)); continue
        cnt, expo, hi = window_counts(*r, WINDOW)
        out['rate_cnt'][s:e] = cnt; out['rate_expo'][s:e] = expo
        last = s + np.maximum(hi - 1, np.arange(e - s))  # last kept row in the window (row t itself at least)
        out['snail_d'][s:e] = f49[last] - snail_lag[s:e]
    return out, bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', required=True)
    ap.add_argument('--splits', default='train,val')
    ap.add_argument('--workers', type=int, default=min(os.cpu_count() or 1, 16))
    a = ap.parse_args(argv)
    meta_path = os.path.join(a.cache, 'rates_meta.json')
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {'splits': {}}
    meta.update(stats=STATS, window=WINDOW)
    for name in a.splits.split(','):
        t0 = time.time()
        arrs, bad = build_split(a.cache, name, a.workers)
        info = dict(states=len(arrs['rate_expo']), bad_games=len(bad), bad_examples=bad[:5],
                    seconds=round(time.time() - t0, 1), aligned=not bad)
        if bad:
            print(f'{name}: {len(bad)} games disagree with the cache; no sidecar', flush=True)
        else:
            outd = os.path.join(a.cache, name, 'rates')
            os.makedirs(outd, exist_ok=True)
            for k, v in arrs.items():
                np.save(os.path.join(outd, k + '.npy'), v)
            per_min = arrs['rate_cnt'].sum(0) / (arrs['rate_expo'].sum() / 60)  # (10, S) mean rate per minute
            info['per_minute'] = {'queen': dict(zip(STATS, np.round(per_min[[0, 5]].mean(0), 3).tolist())),
                                  'worker': dict(zip(STATS, np.round(per_min[[1, 2, 3, 4, 6, 7, 8, 9]].mean(0), 3).tolist()))}
            info['snail_d_sd'] = float(arrs['snail_d'].std())
            print(f"{name}: {info['states']} states, {info['seconds']} s; per minute {info['per_minute']}; "
                  f"snail_d sd {info['snail_d_sd']:.4f}", flush=True)
        meta['splits'][name] = info
        json.dump(meta, open(meta_path, 'w'), indent=1)


if __name__ == '__main__':
    main()

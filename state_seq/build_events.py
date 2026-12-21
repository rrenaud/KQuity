#!/usr/bin/env python3
"""Next-event targets: per-state sidecar arrays aligned with a state_seq cache (NEXT_EVENT_PLAN.md).

Row t of a cache split is the state just before event t (event_codec.walk_game_events, rel_ts > 5 s, nothing
dropped), so the next-event target of row t is event t itself. For every split this re-walks the split's games
from the source .kqg and writes <cache>/<split>/events/*.npy:

  ev_op       int8     opcode of event t (event_codec.OP_*)
  ev_team     int8     0 blue, 1 gold, 2 none: the team that does it (killer, depositor, carrier, kicker, rider,
                       blesser = the maiden's new colour, gate user, escaping player, winner)
  ev_sub      int8     kill victim 0 queen / 1 soldier / 2 worker; kick 0 into the kicker's own goal / 1 the
                       opponent's; bless and use maiden 0 speed / 1 warrior; victory 0 military / 1 economic /
                       2 snail; else 0
  ev_dt       float32  ts_t - ts_{t-1} in the full event stream (seconds, centisecond-exact)
  ev_ts_prev  float32  ts_{t-1}: the time of the previous event in the full stream
  ev_dt_lag   float32  ts_{t-1} - ts_{t-2} (0 when t-1 is the first event)
  snail_lag   float32  feature 49 (snail position) extrapolated to ts_{t-1} instead of ts_t

**snail_lag fixes a leak.** Feature 49 is the snail position extrapolated to the time of event t
(fast_materialize._vectorize_state: x + (ts_t - last_touch) * v), so the state carries ts_t whenever the snail
moves. A history model can read the wait for event t off the snail's advance since s_{t-1}; a state-only model
cannot. Every next-event model replaces feature 49 with snail_lag, which uses only times <= ts_{t-1}. (The
caches predate the 2026-12-18 famine respawn, so feature 51 has no time dependence there.)

Alignment is checked per game: same state count and timestamps equal to the cache's (within 6 ms, the CSV path
of tourn2026 does not round to centiseconds). A split with any disagreeing game gets no sidecar and is listed as
unaligned in events/../../events_meta.json; per the plan, its rows are never patched.

The class table (event_classes.json, next to this file) maps (op, team, sub) to class ids. It is built once from
the train split of the first cache this runs on (state_seq/cache_scale/n25000 for the committed file): keys with
under 0.1% of train events merge into 'other', and a key merges only together with its team-swap partner, so the
table is closed under the swap. The six victory keys (team x condition) are always kept. swap_class_perm() is the class permutation of symmetry.swap_teams.

usage: python state_seq/build_events.py --cache state_seq/cache_scale/n25000 [--splits train,val,...] [--workers 16]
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
from build_data import QF, SPLITS, TOURN_2026, TOURN_OLD, data_path, load_split  # noqa: E402
from fast_materialize import SCREEN_WIDTH  # noqa: E402

CLASS_TABLE = os.path.join(HERE, 'event_classes.json')
EV_ARRAYS = ('ev_op', 'ev_team', 'ev_sub', 'ev_dt', 'ev_ts_prev', 'ev_dt_lag', 'snail_lag')
SOURCES = {'train': QF, 'val': QF, 'tourn_old': TOURN_OLD, 'tourn2026': TOURN_2026}
MIN_FRAC = 0.001
TS_TOL = 0.006
OP_NAMES = {EC.OP_GAMESTART: 'gamestart', EC.OP_MAPSTART: 'mapstart', EC.OP_SPAWN: 'spawn',
            EC.OP_CARRY_FOOD: 'carry_food', EC.OP_BERRY_DEPOSIT: 'deposit', EC.OP_BERRY_KICK_IN: 'kick_in',
            EC.OP_BLESS_MAIDEN: 'bless_maiden', EC.OP_USE_MAIDEN: 'use_maiden', EC.OP_GET_ON_SNAIL: 'snail_on',
            EC.OP_SNAIL_EAT: 'snail_eat', EC.OP_GET_OFF_SNAIL: 'snail_off', EC.OP_SNAIL_ESCAPE: 'snail_escape',
            EC.OP_PLAYER_KILL: 'kill', EC.OP_VICTORY: 'victory'}
SUB_NAMES = {EC.OP_PLAYER_KILL: ('queen', 'soldier', 'worker'), EC.OP_BERRY_KICK_IN: ('own', 'opp'),
             EC.OP_BLESS_MAIDEN: ('speed', 'warrior'), EC.OP_USE_MAIDEN: ('speed', 'warrior'),
             EC.OP_VICTORY: ('military', 'economic', 'snail')}
TEAM_NAMES = ('blue', 'gold', 'none')
FAMILIES = {'kill': (EC.OP_PLAYER_KILL,), 'berry': (EC.OP_CARRY_FOOD, EC.OP_BERRY_DEPOSIT, EC.OP_BERRY_KICK_IN),
            'snail': (EC.OP_GET_ON_SNAIL, EC.OP_SNAIL_EAT, EC.OP_GET_OFF_SNAIL, EC.OP_SNAIL_ESCAPE),
            'maiden': (EC.OP_BLESS_MAIDEN, EC.OP_USE_MAIDEN), 'victory': (EC.OP_VICTORY,),
            'other': (EC.OP_GAMESTART, EC.OP_MAPSTART, EC.OP_SPAWN)}
# Δt buckets (seq_model's, fit on 598K gaps) plus Δt = 0: bucket 0 is dt == 0, bucket j >= 1 is
# DT_EDGES[j-2] < dt <= DT_EDGES[j-1] (DT_EDGES[-1] = inf).
DT_EDGES = (0.05, 0.15, 0.35, 0.65, 1.0, 1.5, 2.5)
N_DT = len(DT_EDGES) + 2


def dt_bucket(dt):
    dt = np.asarray(dt, np.float64)
    b = 1 + np.searchsorted(np.asarray(DT_EDGES), dt - 1e-9, side='left')  # (0, .05] -> 1, ..., > 2.5 -> 8
    return np.where(dt < 0.005, 0, b).astype(np.int64)


def event_fields(opcode, payload, gs, maiden_types):
    """(team, sub) of one event, from the state BEFORE its mutation."""
    if opcode in (EC.OP_CARRY_FOOD,):
        return payload % 2, 0
    if opcode == EC.OP_BERRY_DEPOSIT:
        return (payload & 0xF) % 2, 0
    if opcode == EC.OP_BERRY_KICK_IN:
        pid = (payload >> 1) & 0xF
        return pid % 2, 0 if (payload & 1) else 1
    if opcode == EC.OP_BLESS_MAIDEN:
        midx = payload >> 1
        return (0 if payload & 1 else 1), int(maiden_types[midx] != 'maiden_speed')
    if opcode == EC.OP_USE_MAIDEN:
        midx, pid = payload >> 4, payload & 0xF
        return pid % 2, int(maiden_types[midx] != 'maiden_speed')
    if opcode in (EC.OP_GET_ON_SNAIL, EC.OP_GET_OFF_SNAIL, EC.OP_SNAIL_ESCAPE):
        return (payload & 0xF) % 2, 0
    if opcode == EC.OP_SNAIL_EAT:
        return ((payload >> 4) & 0xF) % 2, 0
    if opcode == EC.OP_PLAYER_KILL:
        killer, killed = payload >> 4, payload & 0xF
        if killed <= 2:
            sub = 0
        else:
            w = gs.teams[killed % 2].workers[(killed - 3) // 2]
            sub = 1 if w.has_wings else 2
        return killer % 2, sub
    if opcode == EC.OP_VICTORY:
        return payload >> 2, payload & 0x3
    if opcode == EC.OP_SPAWN:
        return (payload >> 1) % 2, 0
    return 2, 0


def walk_events(encoded):
    """Per kept event (rel_ts > 5): dict of EV_ARRAYS values plus 'ts', or None if the game has no victory or
    fails to decode (materialize_entries drops those games too)."""
    header = encoded[0]
    map_idx, _, _ = EC.game_version.unpack_header(header)
    maiden_types = EC._MAIDEN_TYPES[EC.MAP_NAMES[map_idx]]
    rows = {k: [] for k in EV_ARRAYS + ('ts',)}
    prev_ts, prev_dt = 0.0, 0.0
    victory = False
    try:
        for rel_ts, op, payload, gs in EC.walk_game_events(encoded):
            dt = rel_ts - prev_ts
            if rel_ts > 5.0:
                team, sub = event_fields(op, payload, gs, maiden_types)
                ss = gs.snail_state
                gold_sym = 1.0 if gs.map_info.gold_on_left else -1.0
                x_prev = ss.snail_x + (prev_ts - ss.last_touch_timestamp) * ss.snail_velocity
                rows['ev_op'].append(op); rows['ev_team'].append(team); rows['ev_sub'].append(sub)
                rows['ev_dt'].append(round(dt, 2)); rows['ev_ts_prev'].append(prev_ts)
                rows['ev_dt_lag'].append(round(prev_dt, 2))
                rows['snail_lag'].append((x_prev / SCREEN_WIDTH - 0.5) * gold_sym)
                rows['ts'].append(rel_ts)
            victory |= op == EC.OP_VICTORY
            prev_ts, prev_dt = rel_ts, dt
    except Exception:
        return None
    return rows if victory else None


def _walk_chunk(args):
    path, wanted = args
    wanted = set(int(x) for x in wanted)
    return {g: walk_events(e) for g, e in packed_games.read_packed_games(path) if g in wanted}


def walk_split(path, game_ids, workers):
    chunks = np.array_split(np.asarray(game_ids), max(1, min(len(game_ids) // 500, 4 * workers)))
    jobs = [(path, c) for c in chunks if len(c)]
    out = {}
    if workers > 1 and len(jobs) > 1:
        with Pool(workers) as pool:
            for d in pool.imap_unordered(_walk_chunk, jobs):
                out.update(d)
    else:
        for j in jobs:
            out.update(_walk_chunk(j))
    return out


# ---------------------------------------------------------------- class table

def key_of(op, team, sub):
    return f'{OP_NAMES[int(op)]}:{TEAM_NAMES[int(team)]}:{int(sub)}'


def swap_key(k):
    op, team, sub = k.split(':')
    return ':'.join((op, {'blue': 'gold', 'gold': 'blue', 'none': 'none'}[team], sub))


def raw_codes(op, team, sub):
    """One int per (op, team, sub): op * 16 + team * 4 + sub."""
    return np.asarray(op, np.int64) * 16 + np.asarray(team, np.int64) * 4 + np.asarray(sub, np.int64)


def code_key(c):
    return key_of(c // 16, (c // 4) % 4, c % 4)


def build_class_table(op, team, sub, min_frac=MIN_FRAC):
    codes, counts = np.unique(raw_codes(op, team, sub), return_counts=True)
    freq = {code_key(c): n / counts.sum() for c, n in zip(codes, counts)}
    # victory keys never merge: one per game, so each condition is rare, but they are the game's end
    keep = sorted(k for k, f in freq.items() if k.startswith('victory:') or
                  (f >= min_frac and freq.get(swap_key(k), 0) >= min_frac))
    keep += sorted(swap_key(k) for k in keep if k.startswith('victory:') and swap_key(k) not in keep)
    keep = sorted(set(keep) | {f'victory:{t}:{c}' for t in ('blue', 'gold') for c in range(3)})
    classes = keep + ['other']
    return dict(classes=classes, min_frac=min_frac, train_freq={k: freq[k] for k in sorted(freq, key=freq.get, reverse=True)},
                merged=sorted(k for k in freq if k not in keep))


def load_class_table(path=CLASS_TABLE):
    return json.load(open(path))


def class_index(table):
    """dict raw code -> class id over every possible (op, team, sub); unknown keys -> 'other'."""
    cid = {k: i for i, k in enumerate(table['classes'])}
    other = cid['other']
    return {op * 16 + t * 4 + s: cid.get(key_of(op, t, s), other)
            for op in OP_NAMES for t in range(3) for s in range(4)}


def classes_of(op, team, sub, table):
    idx = class_index(table)
    lut = np.full(16 * 16, -1, np.int64)
    for c, i in idx.items():
        lut[c] = i
    out = lut[raw_codes(op, team, sub)]
    assert (out >= 0).all()
    return out


def swap_class_perm(table):
    """perm[c] = class of the team-swapped event (an involution; 'other' maps to itself)."""
    cls = table['classes']
    cid = {k: i for i, k in enumerate(cls)}
    return np.array([cid[swap_key(k)] if k != 'other' else cid['other'] for k in cls], np.int64)


def class_family(table):
    """Family name (FAMILIES) of each class; 'other' -> 'other'."""
    rev = {OP_NAMES[o]: f for f, ops in FAMILIES.items() for o in ops}
    return [rev[k.split(':')[0]] if k != 'other' else 'other' for k in table['classes']]


# ---------------------------------------------------------------- build

def build_split(cache, name, workers):
    d = load_split(name, ['game_offsets', 'game_ids', 'timestamps'], out=cache)
    off = np.asarray(d['game_offsets']); gids = np.asarray(d['game_ids'])[off[:-1]]
    ts_cache = np.asarray(d['timestamps'], np.float64)
    walked = walk_split(data_path(SOURCES[name]), gids, workers)
    n = int(off[-1])
    arrs = {k: np.zeros(n, np.int8 if k in ('ev_op', 'ev_team', 'ev_sub') else np.float32) for k in EV_ARRAYS}
    bad = []
    for i, g in enumerate(gids):
        r = walked.get(int(g))
        s, e = off[i], off[i + 1]
        if r is None or len(r['ts']) != e - s or np.abs(np.asarray(r['ts']) - ts_cache[s:e]).max() > TS_TOL:
            bad.append(dict(game=int(g), cache_states=int(e - s), walked=None if r is None else len(r['ts'])))
            continue
        for k in EV_ARRAYS:
            arrs[k][s:e] = r[k]
    return arrs, bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', required=True)
    ap.add_argument('--splits', default=','.join(SPLITS))
    ap.add_argument('--workers', type=int, default=min(os.cpu_count() or 1, 16))
    ap.add_argument('--class-table', default=CLASS_TABLE)
    a = ap.parse_args(argv)
    meta_path = os.path.join(a.cache, 'events_meta.json')
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {'splits': {}}
    splits = a.splits.split(',')
    if not os.path.exists(a.class_table) and 'train' in splits:  # train first: it defines the class table
        splits = ['train'] + [s for s in splits if s != 'train']
    for name in splits:
        t0 = time.time()
        arrs, bad = build_split(a.cache, name, a.workers)
        out = os.path.join(a.cache, name, 'events')
        info = dict(states=int(len(arrs['ev_op'])), bad_games=len(bad), bad_examples=bad[:5],
                    seconds=round(time.time() - t0, 1))
        if bad:
            info['aligned'] = False
            print(f'{name}: {len(bad)} games disagree with the cache (e.g. {bad[:3]}): NO sidecar written; '
                  f'{name} is excluded from next-event metrics', flush=True)
            if os.path.isdir(out):
                for f in os.listdir(out):
                    os.remove(os.path.join(out, f))
                os.rmdir(out)
        else:
            info['aligned'] = True
            os.makedirs(out, exist_ok=True)
            for k, v in arrs.items():
                np.save(os.path.join(out, k + '.npy'), v)
            # the snail fix only changes feature 49 while the snail moves: check it against the cache
            f49 = np.asarray(load_split(name, ['features'], out=a.cache)['features'][:, 49], np.float64)
            moved = np.abs(f49 - arrs['snail_lag']) > 1e-4
            info['snail_lag_changed_frac'] = float(moved.mean())
            if name == 'train' and not os.path.exists(a.class_table):
                tab = build_class_table(arrs['ev_op'], arrs['ev_team'], arrs['ev_sub'])
                tab['built_from'] = os.path.relpath(os.path.join(a.cache, 'train'), REPO)
                json.dump(tab, open(a.class_table, 'w'), indent=1)
                print(f'class table: {len(tab["classes"])} classes -> {a.class_table}', flush=True)
            tab = load_class_table(a.class_table)
            c = classes_of(arrs['ev_op'], arrs['ev_team'], arrs['ev_sub'], tab)
            freq = np.bincount(c, minlength=len(tab['classes'])) / len(c)
            info['class_freq'] = {k: round(float(f), 5) for k, f in zip(tab['classes'], freq)}
            info['dt_bucket_freq'] = [round(float(f), 5) for f in
                                      np.bincount(dt_bucket(arrs['ev_dt']), minlength=N_DT) / len(c)]
            info['other_frac'] = float(freq[-1])
            print(f'{name}: {info["states"]} states aligned, snail_lag differs on {info["snail_lag_changed_frac"]:.1%}, '
                  f'{info["seconds"]}s', flush=True)
            for k, f in sorted(info['class_freq'].items(), key=lambda kv: -kv[1]):
                print(f'    {k:<28} {f:8.4%}')
            print('    dt buckets:', info['dt_bucket_freq'], flush=True)
        meta['splits'][name] = info
        json.dump(meta, open(meta_path, 'w'), indent=1)


if __name__ == '__main__':
    main()

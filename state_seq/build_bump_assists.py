#!/usr/bin/env python3
"""Bump assists for the games of a pooled cache (cache_scale/queens), from the raw HiveMind event CSVs.

The packed games files have no 'glance' (bump) events, so this reads unfiltered_partitioned/gameevents_*.csv.gz.
A glance names the two players who touched (no direction). A bump assist is credited when a player is killed
(playerKill) or eaten (snailEat) within --window seconds after an opponent who is not the killer / rider bumped
them: the most recent such glance before the death names the assister.

Why 1.0 s: over 1.17M kills, the gap from the victim's last glance with an opponent other than the killer to the
death is ~3x the long-gap baseline in the first 0.25 s, ~1.7x at 0.75-1.0 s and close to baseline by 1.5 s.

Also writes every glance of those games to <cache>/all/glances.npz (game_id, cs, a, b: the two pids), for snail
repels / resists (build_intents.walk_intents), and gate delays to <cache>/all/gate_delays.npz (game_id, cs, bumper,
victim): an opposing non-queen bumps a player with an open gate reservation (reserveMaiden, not yet used or
unreserved), who unreserves within --gate-window seconds without using the gate. walk_intents checks the bumper is a
drone. Over 15.9k such bumps, 97% end in an unreserve, 79% within 0.2 s.

Writes <cache>/all/bump_assists.npz, one row per credited death: game_id, cs (centiseconds after gamestart, as the
codec), op (event_codec.OP_PLAYER_KILL or OP_SNAIL_EAT), killer, victim, assister (pids 1-10), gap (s); plus
meta in bump_assists.json (counts, games found).

usage: python state_seq/build_bump_assists.py [--cache state_seq/cache_scale/queens] [--window 1.0]
"""
import argparse
import csv
import datetime
import glob
import gzip
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
import event_codec as EC  # noqa: E402

RAW = '/home/rrenaud/KQuity/unfiltered_partitioned'
KEEP = ('gamestart', 'glance', 'playerKill', 'snailEat', 'reserveMaiden', 'unreserveMaiden', 'useMaiden')
_WANTED = None


def _init(wanted):
    global _WANTED
    _WANTED = wanted


def _read(path):
    """{game_id: [(datetime, type, values)]} of the wanted games' gamestart / glance / kill / eat events."""
    out = {}
    with gzip.open(path, 'rt', newline='') as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if row[2] not in KEEP:
                continue
            g = int(row[4])
            if g in _WANTED:
                out.setdefault(g, []).append((datetime.datetime.fromisoformat(row[1]), row[2], row[3]))
    return out


def assists_of(events, window, gate_window=0.5):
    """([(cs, op, killer, victim, assister, gap)], [(cs, a, b)] glances, [(cs, bumper, victim)] gate delays) for one
    game's raw events."""
    events.sort(key=lambda e: e[0])
    t0 = next((dt for dt, e, _ in events if e == 'gamestart'), None)
    if t0 is None:
        return None
    out, glances, delays, res, pend = [], [], [], set(), []
    for dt, e, v in events:
        vals = v.strip('{}').split(',')
        t = (dt - t0).total_seconds()
        if e == 'reserveMaiden':
            res.add(int(vals[2]))
        elif e in ('unreserveMaiden', 'useMaiden'):
            p = int(vals[-1])
            res.discard(p)
            for x in [x for x in pend if x[2] == p]:
                pend.remove(x)
                if e == 'unreserveMaiden' and t - x[0] <= gate_window:
                    delays.append((max(0, int(round(x[0] * 100))), x[1], p))
        if e == 'glance':
            a, b = (int(vals[2]), int(vals[3])) if len(vals) >= 4 else (int(vals[0]), int(vals[1]))
            glances.append((t, a, b))
            for vic, bum in ((a, b), (b, a)):
                if vic in res and bum % 2 != vic % 2 and bum > 2 and not any(x[2] == vic for x in pend):
                    pend.append((t, bum, vic))
        elif e in ('playerKill', 'snailEat'):
            killer, victim = int(vals[2]), int(vals[3])
            res.discard(victim)
            pend = [x for x in pend if x[2] != victim]
            for tb, a, b in reversed(glances):
                if t - tb > window:
                    break
                if victim not in (a, b):
                    continue
                o = b if a == victim else a
                if o % 2 != victim % 2 and o != killer:
                    out.append((max(0, int(round(t * 100))), EC.OP_PLAYER_KILL if e == 'playerKill' else EC.OP_SNAIL_EAT,
                                killer, victim, o, t - tb))
                    break
    return out, [(max(0, int(round(t * 100))), a, b) for t, a, b in glances], delays


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', default=os.path.join(HERE, 'cache_scale', 'queens'))
    ap.add_argument('--window', type=float, default=1.0)
    ap.add_argument('--gate-window', type=float, default=0.5)
    ap.add_argument('--workers', type=int, default=min(os.cpu_count() or 1, 32))
    ap.add_argument('--limit-files', type=int, default=0, help='smoke test: only the first N CSV files')
    a = ap.parse_args(argv)
    t0 = time.time()
    d = os.path.join(a.cache, 'all')
    off = np.load(os.path.join(d, 'game_offsets.npy'))
    gid = np.load(os.path.join(d, 'game_ids.npy'), mmap_mode='r')[off[:-1]].astype(np.int64)
    wanted = set(gid.tolist())
    files = sorted(glob.glob(os.path.join(RAW, 'gameevents_*.csv.gz')))
    if a.limit_files:
        files = files[:a.limit_files]
    ev = {}
    with Pool(a.workers, initializer=_init, initargs=(wanted,)) as pool:
        for r in pool.imap_unordered(_read, files, chunksize=4):
            for g, e in r.items():
                ev.setdefault(g, []).extend(e)       # a game may span files
    print(f'read {len(files)} files: {len(ev)} of {len(wanted)} cache games, {time.time() - t0:.0f}s', flush=True)
    rows, gl, gd, no_start = [], [], [], 0
    for g, e in ev.items():
        r = assists_of(e, a.window, a.gate_window)
        if r is None:
            no_start += 1; continue
        rows += [(g,) + x for x in r[0]]
        gl += [(g,) + x for x in r[1]]
        gd += [(g,) + x for x in r[2]]
    R = np.array(rows, dtype=[('game_id', np.int64), ('cs', np.int32), ('op', np.int8), ('killer', np.int8),
                              ('victim', np.int8), ('assister', np.int8), ('gap', np.float32)])
    stem = os.path.join(d, 'bump_assists' + (f'_limit{a.limit_files}' if a.limit_files else ''))
    np.savez(stem + '.npz', **{k: R[k] for k in R.dtype.names})
    Gl = np.array(gl, dtype=[('game_id', np.int64), ('cs', np.int32), ('a', np.int8), ('b', np.int8)])
    np.savez(os.path.join(d, 'glances' + (f'_limit{a.limit_files}' if a.limit_files else '') + '.npz'),
             **{k: Gl[k] for k in Gl.dtype.names})
    Gd = np.array(gd, dtype=[('game_id', np.int64), ('cs', np.int32), ('bumper', np.int8), ('victim', np.int8)])
    np.savez(os.path.join(d, 'gate_delays' + (f'_limit{a.limit_files}' if a.limit_files else '') + '.npz'),
             **{k: Gd[k] for k in Gd.dtype.names})
    q = R['assister'] <= 2
    info = dict(window=a.window, files=len(files), cache_games=len(wanted), games_found=len(ev), games_no_gamestart=no_start,
                glances=len(Gl), gate_window=a.gate_window, gate_delays=len(Gd), assists=len(R), by_queen=int(q.sum()), by_worker=int((~q).sum()),
                on_kill=int((R['op'] == EC.OP_PLAYER_KILL).sum()), on_eat=int((R['op'] == EC.OP_SNAIL_EAT).sum()),
                victim_queen=int((R['victim'] <= 2).sum()), seconds=round(time.time() - t0, 1),
                finished=time.strftime('%Y-%m-%d %H:%M:%S %Z', time.localtime()))
    json.dump(info, open(stem + '.json', 'w'), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == '__main__':
    main()

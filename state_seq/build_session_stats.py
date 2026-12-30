#!/usr/bin/env python3
"""Per-seat summaries of every recorded game, in cabinet order: the inputs of the cross-game memory (session_memory.py).

Uses the full unfiltered game table, not the quality-filtered pool: the game before a pool game is often not in the pool.

Writes state_seq/cache_scale/sessions/:
  games.npz   one row per game, sorted by (cabinet, start): game_id, cabinet, start, end (unix s), blue_win, cond (0 military,
              1 economic, 2 snail), map (0-3, 4 other), chain (True = usable as history: overlapping records are duplicates of
              one game under two ids, 99.6% with the same winner, so all but the first are left out), has_stats (the
              game has events), gold_on_left (from its gamestart event; False without events)
  stats.npy   uint8 (n_games, 10, len(STATS)) counts per seat, clipped at 255
Seat order (SEATS): blue queen, blue workers by seat role, gold queen, gold workers by seat role (seat_roles.py), so a slot
means the same seat habits for both teams and the team swap is a roll by 5.

usage: python state_seq/build_session_stats.py [--workers 28] [--limit-files 4 --out DIR]
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
from seat_roles import ROLE_FROM_PID_SLOT, ROLES  # noqa: E402

RAW = os.path.join(REPO, 'unfiltered_partitioned')
OUT = os.path.join(HERE, 'cache_scale', 'sessions')
SEATS = tuple(f'{t}_{s}' for t in ('blue', 'gold') for s in ('queen',) + ROLES)
SLOT = np.array([-1, 5, 0, 6, 1, 7, 2, 8, 3, 9, 4])  # pid -> pid slot; one_file puts them in role order at the end
STATS = ('bot', 'kill_queen', 'kill_soldier', 'kill_worker', 'die_queen', 'die_soldier', 'die_worker', 'pickup', 'deposit',
         'kick_in', 'speed', 'wings', 'snail_on', 'snail_dist', 'snail_eat', 'eaten')
S = {k: i for i, k in enumerate(STATS)}
SNAIL_UNIT = 20  # snail_dist is in units of 20 px, so a full crossing (~800 px) is 40
EVENTS = ('spawn', 'gamestart', 'playerKill', 'carryFood', 'berryDeposit', 'berryKickIn', 'useMaiden', 'getOnSnail',
          'getOffSnail', 'snailEat')


def one_file(path):
    """(game ids, gold_on_left, uint8 (n, 10, S)) of one gameevents csv."""
    d = pd.read_csv(path, usecols=['id', 'event_type', 'values', 'game_id'], dtype={'values': str})
    d = d[d.event_type.isin(EVENTS)].sort_values(['game_id', 'id'], kind='stable')
    gid, g = np.unique(d.game_id.to_numpy(), return_inverse=True)
    n = np.zeros((len(gid), 10, len(STATS)), np.float64)
    et, v = d.event_type.to_numpy(), d['values'].str.strip('{}')
    start = np.full(len(gid), -1)  # row of gamestart; earlier events are the lobby
    gs = np.flatnonzero(et == 'gamestart'); start[g[gs]] = gs
    live = np.arange(len(d)) > start[g]
    gol = np.zeros(len(gid), bool); gol[g[gs]] = (v.iloc[gs].str.split(',').str[1] == 'True').to_numpy()

    def rows(kind, lobby=False):
        m = (et == kind) & (live | lobby)
        p = v[m].str.split(',', expand=True)
        return g[m], p, np.flatnonzero(m)

    def pid(col):
        x = pd.to_numeric(col, errors='coerce').fillna(0).to_numpy().astype(int)
        return SLOT[np.where((x >= 1) & (x <= 10), x, 0)]

    def add(gg, slot, stat, w=1.0):
        ok = slot >= 0
        np.add.at(n, (gg[ok], slot[ok], stat if np.isscalar(stat) else stat[ok]), w if np.isscalar(w) else w[ok])

    gg, p, _ = rows('spawn', lobby=True)
    if len(gg):  # a seat is a bot if its last spawn event says so
        last = pd.DataFrame(dict(g=gg, s=pid(p[0]), b=(p[1] == 'True').to_numpy())).query('s >= 0').drop_duplicates(['g', 's'], keep='last')
        n[last.g, last.s, S['bot']] = last.b
    gg, p, _ = rows('playerKill')
    if len(gg):
        t = p[4].map({'Queen': 0, 'Soldier': 1, 'Worker': 2}).fillna(2).to_numpy().astype(int)
        add(gg, pid(p[2]), S['kill_queen'] + t); add(gg, pid(p[3]), S['die_queen'] + t)
    for kind, col, stat in (('carryFood', 0, 'pickup'), ('berryDeposit', 2, 'deposit'), ('berryKickIn', 2, 'kick_in'),
                            ('snailEat', 2, 'snail_eat'), ('snailEat', 3, 'eaten'), ('getOnSnail', 2, 'snail_on')):
        gg, p, _ = rows(kind)
        if len(gg):
            add(gg, pid(p[col]), S[stat])
    gg, p, _ = rows('useMaiden')
    if len(gg):
        add(gg, pid(p[3]), np.where(p[2] == 'maiden_speed', S['speed'], S['wings']))
    m = np.isin(et, ('getOnSnail', 'getOffSnail')) & live  # distance ridden: x at each off minus x at the on before it
    if m.any():
        p = v[m].str.split(',', expand=True); x = pd.to_numeric(p[0], errors='coerce').fillna(0).to_numpy()
        on, gg = et[m] == 'getOnSnail', g[m]
        k = np.flatnonzero(~on[1:] & on[:-1] & (gg[1:] == gg[:-1]))
        add(gg[k], pid(p[2])[k], S['snail_dist'], np.abs(x[k + 1] - x[k]) / SNAIL_UNIT)
    n = np.take_along_axis(n, ROLE_FROM_PID_SLOT[gol.astype(int)][:, :, None], 1)
    return gid, gol, np.minimum(np.round(n), 255).astype(np.uint8)


def game_table():
    g = pd.read_csv(os.path.join(RAW, 'game.csv'))
    for c in ('start', 'end'):
        g[c] = pd.to_datetime(g[c + '_time'], utc=True, format='ISO8601').astype('datetime64[ns, UTC]').astype('int64') / 1e9
    g = g.sort_values(['cabinet_id', 'start', 'id'], kind='stable').reset_index(drop=True)
    cab, s, e = (g[c].to_numpy() for c in ('cabinet_id', 'start', 'end'))
    chain = np.zeros(len(g), bool)
    last_end, last_cab = 0.0, -1
    for i in range(len(g)):
        if cab[i] != last_cab or s[i] >= last_end:
            chain[i] = True; last_cab, last_end = cab[i], e[i]
    return dict(game_id=g.id.to_numpy(), cabinet=cab, start=s, end=e, blue_win=(g.winning_team == 'blue').to_numpy(),
                cond=g.win_condition.map({'military': 0, 'economic': 1, 'snail': 2}).fillna(0).to_numpy().astype(np.int8),
                map=g.map_name.map({'map_day': 0, 'map_night': 1, 'map_dusk': 2, 'map_twilight': 3}).fillna(4).to_numpy().astype(np.int8),
                chain=chain)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--workers', type=int, default=28)
    ap.add_argument('--limit-files', type=int, default=0)
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args(argv)
    t0 = time.time()
    T = game_table()
    print(f'{len(T["game_id"])} games, {(~T["chain"]).sum()} overlapping records left out of the chain, {time.time() - t0:.0f}s', flush=True)
    files = sorted(f for f in os.listdir(RAW) if f.startswith('gameevents_'))
    files = [os.path.join(RAW, f) for f in files][:a.limit_files or None]
    order = np.argsort(T['game_id']); ids = T['game_id'][order]
    stats = np.zeros((len(ids), 10, len(STATS)), np.uint8); seen = np.zeros(len(ids), bool)
    gold_on_left = np.zeros(len(ids), bool)
    with Pool(a.workers) as pool:
        for i, (gid, gol, n) in enumerate(pool.imap_unordered(one_file, files)):
            j = np.searchsorted(ids, gid); ok = (j < len(ids)) & (ids[np.minimum(j, len(ids) - 1)] == gid)
            stats[order[j[ok]]] = n[ok]; gold_on_left[order[j[ok]]] = gol[ok]; seen[order[j[ok]]] = True
            if i % 200 == 0:
                print(f'{i + 1}/{len(files)} files, {time.time() - t0:.0f}s', flush=True)
    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, 'games.npz'), has_stats=seen, gold_on_left=gold_on_left, **T)
    np.save(os.path.join(a.out, 'stats.npy'), stats)
    print(f'stats for {seen.sum()} of {len(ids)} games, {time.time() - t0:.0f}s')
    print('mean per seat (rows = SEATS order)\n' + pd.DataFrame(stats[seen].reshape(-1, 10, len(STATS)).mean(0), index=SEATS, columns=STATS).round(2).to_string())


if __name__ == '__main__':
    main()

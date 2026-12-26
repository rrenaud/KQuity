#!/usr/bin/env python3
"""Worker identities for the queen cache (build_queen_cache.py), for per-player style models (player_style.py).

Per game, the HiveMind user id on each worker seat, in intent-slot order (build_intents.slot_of):
  columns 0-3 = slots 1-4 (blue workers, pids 4, 6, 8, 10), columns 4-7 = slots 6-9 (gold workers, pids 3, 5, 7, 9).
Seats are fixed for the whole game (the features sort workers by power instead; the intent targets do not).

Sources:
  login   a HiveMind login on the seat (unfiltered_partitioned/usergame.csv, position_id = pid)
  corpus  KQTrueSkill's corpus lists each team's drones but not their seats. Where exactly one seat of a team
          has no login and exactly one of the team's corpus drones is not logged in on another seat, that drone
          takes the seat. Corpus ids <= 0 (players without a HiveMind account) are skipped, as for queens.
Both go through KQTrueSkill's data/account_merges.csv.

Writes <cache>/all/workers.npy (int64 (n_games, 8), -1 unknown) and workers_how.npy (int8: 0 unknown,
1 login, 2 corpus), and prints coverage.

usage: python state_seq/build_worker_ids.py [--cache state_seq/cache_scale/queens]
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from build_intents import slot_of  # noqa: E402
from build_queen_cache import KQTS, merges  # noqa: E402

W_SLOTS = (1, 2, 3, 4, 6, 7, 8, 9)
COL = {s: i for i, s in enumerate(W_SLOTS)}


def main(argv=None):
    import pandas as pd
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', default=os.path.join(HERE, 'cache_scale', 'queens'))
    ap.add_argument('--kqtrueskill', default=KQTS)
    a = ap.parse_args(argv)
    d = os.path.join(a.cache, 'all')
    off = np.load(os.path.join(d, 'game_offsets.npy'))
    gid = np.load(os.path.join(d, 'game_ids.npy'), mmap_mode='r')[off[:-1]].astype(np.int64)
    row = {int(g): i for i, g in enumerate(gid)}
    mg = merges(a.kqtrueskill)
    W = np.full((len(gid), 8), -1, np.int64); how = np.zeros((len(gid), 8), np.int8)

    ug = pd.read_csv(os.path.join(REPO, 'unfiltered_partitioned', 'usergame.csv'))
    ug = ug[ug.position_id.between(3, 10) & ug.game_id.isin(row)].drop_duplicates(['game_id', 'position_id'], keep='last')
    for g, pos, u in zip(ug.game_id.astype(int), ug.position_id.astype(int), ug.user_id.astype(int)):
        c = COL[slot_of(pos)]
        W[row[g], c], how[row[g], c] = mg.get(u, u), 1

    c = pd.read_csv(os.path.join(a.kqtrueskill, 'data', 'corpus', 'games.csv.gz'), low_memory=False,
                    usecols=['id', 'blue_drones', 'gold_drones'])
    c = c[c.id.isin(row)]
    filled = 0
    for g, bd, gd in zip(c.id.astype(int), c.blue_drones, c.gold_drones):
        r = row[g]
        for cols, s in ((slice(0, 4), bd), (slice(4, 8), gd)):
            if not isinstance(s, str):
                continue
            drones = {mg.get(int(x), int(x)) for x in s.split() if int(x) > 0}
            seats = W[r, cols]
            empty = np.flatnonzero(seats < 0)
            rest = drones - set(seats.tolist())
            if len(empty) == 1 and len(rest) == 1:
                W[r, cols.start + empty[0]], how[r, cols.start + empty[0]] = rest.pop(), 2
                filled += 1
    np.save(os.path.join(d, 'workers.npy'), W); np.save(os.path.join(d, 'workers_how.npy'), how)
    known = W >= 0
    u, n = np.unique(W[known], return_counts=True)
    print(f'{len(gid)} games, {8 * len(gid)} worker seats: {known.mean():.1%} known '
          f'({(how == 1).sum()} login, {filled} corpus fill); games with >= 1 known worker {known.any(1).mean():.1%}; '
          f'{len(u)} users, >= 50 seat-games {(n >= 50).sum()}, >= 200 {(n >= 200).sum()}; '
          f'seat-games by users with >= 200: {n[n >= 200].sum() / (8 * len(gid)):.1%} of seats')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""gold_on_left of every game in the session table: what turns a seat (pid) into a seat role (seat_roles.py).

Read from the header bytes of the packed datasets. Games in none of them (session_memory.py's histories use the full game
table) take the value of the nearest known game in time on the same cabinet: it is a cabinet setting that almost never
changes (the script prints how often that rule is right on the known games). Cabinets without a known game get False,
the common value.

Writes state_seq/cache_scale/sessions/gold_on_left.npz: game_id (sorted), gold_on_left, how (0 header, 1 cabinet, 2 default).

usage: python state_seq/build_gold_on_left.py --data ~/projects/KQ_hivemind_data [--out DIR]
"""
import argparse
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
SESS = os.path.join(HERE, 'cache_scale', 'sessions')


def nearest(cab, t, known, val, leave_out=False):
    """Per game: val of the nearest known game in time on its cabinet, and whether there is one. Input sorted by (cab, t).
    leave_out: a known game may not use itself."""
    n = len(cab); ix = np.arange(n)
    prev = np.maximum.accumulate(np.where(known, ix, -1))
    nxt = np.minimum.accumulate(np.where(known, ix, n)[::-1])[::-1]
    if leave_out:
        prev, nxt = np.r_[-1, prev[:-1]], np.r_[nxt[1:], n]
    p, q = np.maximum(prev, 0), np.minimum(nxt, n - 1)
    okp, okq = (prev >= 0) & (cab[p] == cab), (nxt < n) & (cab[q] == cab)
    dp, dq = np.where(okp, t - t[p], np.inf), np.where(okq, t[q] - t, np.inf)
    return np.where(dp <= dq, val[p], val[q]), okp | okq


def load(gids, sess=SESS):
    """gold_on_left (bool) of these game ids."""
    f = os.path.join(sess, 'gold_on_left.npz')
    if not os.path.exists(f):
        raise SystemExit(f'{f} is missing: run state_seq/build_gold_on_left.py')
    z = np.load(f)
    j = np.minimum(np.searchsorted(z['game_id'], gids), len(z['game_id']) - 1)
    if not (z['game_id'][j] == gids).all():
        raise ValueError(f'{(z["game_id"][j] != gids).sum()} games are not in {f}')
    return z['gold_on_left'][j]


def main(argv=None):
    import packed_games
    from game_version import unpack_header
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True); ap.add_argument('--out', default=SESS)
    a = ap.parse_args(argv)
    head = {}
    for f in sorted(glob.glob(os.path.join(a.data, '*', 'encoded', '*.kqg'))):
        head.update((g, unpack_header(b[0])[1]) for g, b in packed_games.read_packed_games(f))
    T = np.load(os.path.join(SESS, 'games.npz'))
    gid, cab, t = T['game_id'], T['cabinet'], T['start']                     # sorted by (cabinet, start)
    known = np.isin(gid, np.fromiter(head, np.int64, len(head)))
    val = np.array([head.get(int(g), False) for g in gid])
    loo, ok = nearest(cab, t, known, val, leave_out=True)
    m = known & ok
    print(f'{len(gid)} games, {known.sum()} with a header; nearest-game rule on known games: '
          f'{(loo[m] != val[m]).sum()} of {m.sum()} wrong')
    fill, ok = nearest(cab, t, known, val)
    gol = np.where(known, val, fill & ok)
    how = np.where(known, 0, np.where(ok, 1, 2)).astype(np.int8)
    print(f'filled from the cabinet {(how == 1).sum()}, default {(how == 2).sum()}; gold on the left {gol.mean():.1%}')
    o = np.argsort(gid)
    np.savez(os.path.join(a.out, 'gold_on_left.npz'), game_id=gid[o], gold_on_left=gol[o], how=how[o])


if __name__ == '__main__':
    main()

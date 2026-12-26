#!/usr/bin/env python3
"""Leak check for the per-seat worker state (seat_state.npy) behind the players_v2 worker head.

1. Alignment: per team, the seat flags sorted by power (wings + 0.5 speed + 0.25 food, as fast_materialize) must
   equal the power-sorted worker block of the feature row at the same index t, and should match row t+1 less often
   (otherwise the seat state would describe the state after event t, which the next-action target includes).
2. Seat-flags-only baselines on the players_v2 fold-0 test rows: P(action | seat class) and
   P(action | seat class, is_bot, food, speed, wings), counted on the other folds' games. If the flags alone land
   near the head model's worker NCE, the head's gain is the seat information itself, not something hidden.

usage: python state_seq/seat_leak_check.py [--run state_seq/runs/players_v2] [--fold 0]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from player_style import W_CLASS, WSLOT  # noqa: E402

CACHE = os.path.join(HERE, 'cache_scale', 'queens', 'all')


def power(f):                      # f (..., 4) = is_bot, food, speed, wings
    return f[..., 3] + 0.5 * f[..., 2] + 0.25 * f[..., 1]


def sorted_block(S):               # S (n, 4, 4) one team's seats -> (n, 16) power-sorted like the features
    o = np.argsort(power(S.astype(np.float32)), axis=1, kind='stable')
    return np.take_along_axis(S, o[:, :, None], 1).reshape(len(S), 16)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', default=os.path.join(HERE, 'runs', 'players_v2'))
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--head-cfgs', default='q+ctx+time+head,qw+ctx+time+head,qw+ctx+time+head+seat')
    a = ap.parse_args(argv)
    off = np.load(os.path.join(CACHE, 'game_offsets.npy'))
    gid = np.load(os.path.join(CACHE, 'game_ids.npy'), mmap_mode='r')[off[:-1]].astype(np.int64)
    S = np.load(os.path.join(CACHE, 'seat_state.npy'), mmap_mode='r')
    F = np.load(os.path.join(CACHE, 'features60_lag.npy'), mmap_mode='r')
    A = np.load(os.path.join(CACHE, 'intents_skd', 'int_next.npy'), mmap_mode='r')
    n = int(off[-1])
    out = {}

    # 1. alignment on a sample of games (rows t vs t+1 within a game)
    rng = np.random.default_rng(0)
    gs = rng.choice(len(gid), 5000, replace=False)
    rows = np.concatenate([np.arange(off[g], off[g + 1] - 1) for g in gs])
    st = np.asarray(S[rows]); ft = np.asarray(F[rows][:, :40]); ft1 = np.asarray(F[rows + 1][:, :40])
    res = {}
    for team, (s0, f0) in enumerate(((0, 4), (4, 24))):
        blk = sorted_block(st[:, s0:s0 + 4])
        same = (blk == ft[:, f0:f0 + 16]).all(1).mean()
        nxt = (blk == ft1[:, f0:f0 + 16]).all(1).mean()
        res[('blue', 'gold')[team]] = dict(match_row_t=float(same), match_row_t1=float(nxt))
    out['alignment'] = dict(games=len(gs), rows=len(rows), **res)
    print('alignment (seat flags sorted by power == feature worker block):', json.dumps(res))

    # 2. seat-flags-only baselines
    tz = np.load(os.path.join(a.run, f'{a.head_cfgs.split(",")[0]}_f{a.fold}.npz'))
    te_rows, known = tz['rows'], tz['known'][:, WSLOT]
    te_g = np.zeros(len(gid), bool); te_g[tz['games']] = True
    g_of_row = np.repeat(np.arange(len(gid)), np.diff(off))
    tr_mask = ~te_g[g_of_row] & (gid[g_of_row] % 5 != a.fold)
    K = 26
    entropy_ref = dict(workers_known=2.6327, workers_all=2.6033)   # base-rate entropies from the players_v2 report

    def keys(Srows, flags):
        cls = np.broadcast_to(W_CLASS, (len(Srows), 8))
        if not flags:
            return cls.astype(np.int64)
        f = Srows.astype(np.int64)
        return cls * 16 + f[..., 0] * 8 + f[..., 1] * 4 + f[..., 2] * 2 + f[..., 3]

    for name, flags in (('class', False), ('class+flags', True)):
        nk = 4 * (16 if flags else 1)
        C = np.zeros((nk, K))
        tr_rows = np.flatnonzero(tr_mask)
        for c in np.array_split(tr_rows, 40):
            k = keys(np.asarray(S[c]), flags).ravel()
            y = np.asarray(A[c][:, WSLOT]).astype(np.int64).ravel()
            np.add.at(C, (k, y), 1)
        Pm = (C + 0.5) / (C + 0.5).sum(1, keepdims=True)
        ce = np.empty((len(te_rows), 8), np.float32)
        for sl in np.array_split(np.arange(len(te_rows)), 20):
            r = te_rows[sl]
            k = keys(np.asarray(S[r]), flags)
            y = np.asarray(A[r][:, WSLOT]).astype(np.int64)
            ce[sl] = -np.log(Pm[k, y])
        out[name] = dict(workers_known=float(ce[known].mean() / entropy_ref['workers_known']),
                         workers_all=float(ce.mean() / entropy_ref['workers_all']))
        print(f'{name:<12} NCE workers known {out[name]["workers_known"]:.4f}  all {out[name]["workers_all"]:.4f}')

    for cfg in ['q+ctx+time'] + a.head_cfgs.split(','):
        p = os.path.join(a.run, f'{cfg}_f{a.fold}.npz')
        if os.path.exists(p):
            ce = np.load(p)['ce'][:, WSLOT].astype(np.float32)
            out[cfg] = dict(workers_known=float(ce[known].mean() / entropy_ref['workers_known']),
                            workers_all=float(ce.mean() / entropy_ref['workers_all']))
            print(f'{cfg:<24} NCE workers known {out[cfg]["workers_known"]:.4f}  all {out[cfg]["workers_all"]:.4f}')
    with open(os.path.join(a.run, f'seat_leak_check_f{a.fold}.json'), 'w') as f:
        json.dump(out, f, indent=1)


if __name__ == '__main__':
    main()

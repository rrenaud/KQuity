#!/usr/bin/env python3
"""Per-game evaluation sums of player_style.py runs (and of the older queen-only runs, queens_*, still in state_seq/runs), small enough to check into git.

The run directories (state_seq/runs, outside git) keep a per-row test file per config and fold, <cfg>_f<k>.npz
(millions of rows: per-slot CE, actions, known flags; ~100 MB each). This writes, for each one,
state_seq/run_evals/<run>/<cfg>_f<k>.npz with per test game (in the order of `games`, cache game indices):

  n            (G,)               test states of the game
  known        (G, S) bool        slot has an embedding (constant within a game)
  <ce>_sum     (G, S) float32     per-slot sum over the game's states of each per-row loss array (ce, main_ce,
                                  hidden_ce, ...), S = its slot count; 1-D arrays (main_ne, ...) give (G,)
  w_form_ce_sum (G, 2, 3) float32 player_style runs: worker CE summed by known (0) / unknown (1) and the worker's
  w_form_n      (G, 2, 3) int32   form at the state (drone, warrior, speed warrior; seat_state before the event)
  w_user, w_user_ce_sum (U, 3), w_user_n (U, 3), w_user_games (U,): per known worker (user id), by form
  pnew_sum     (G, 2, k) float32  runs with p_new: summed predicted probability of each new action on queen (0) /
  new_n        (G, 2, k) int32    worker (1) slots, and how often it was the target, for per-game calibration
  act_hist     (S, A) int64       target-action counts over all test rows (one table, not per game)

NCE of a slice = sum(<ce>_sum over its games and slots) / sum(states) / the role's base-rate entropy (in
results_<run>.json). Paired game bootstraps resample rows of these arrays. Also copies each run's *.json (config,
training curve, timings) and emb_*.npz (learned embeddings).

usage: python state_seq/export_run_evals.py [--runs 'players_*,queens_*,qsm_*'] [--skip smoke]
"""
import argparse
import fnmatch
import os
import re
import shutil

import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, 'runs')
CACHE = os.path.join(HERE, 'cache_scale', 'queens', 'all')
WSLOT = [1, 2, 3, 4, 6, 7, 8, 9]


def export_one(src, dst, off, S, W):
    z = np.load(src)
    rows, games = z['rows'], z['games']
    if len(rows) == 0:
        raise KeyError('no test rows (a fit on all games)')
    gi = np.searchsorted(games, np.searchsorted(off, rows, 'right') - 1)
    G = len(games)
    out = dict(games=games, n=np.bincount(gi, minlength=G).astype(np.int32))
    kn = z['known'].astype(bool)
    first = np.r_[0, np.flatnonzero(np.diff(gi)) + 1]
    out['known'] = kn[first]
    for k in z.files:
        a = z[k]
        if k in ('rows', 'act', 'known', 'games', 'p_new', 'new_actions') or a.shape[:1] != rows.shape or a.dtype.kind != 'f':
            continue
        a = a.astype(np.float64)
        out[f'{k}_sum'] = (np.stack([np.bincount(gi, a[:, j], G) for j in range(a.shape[1])], 1) if a.ndim == 2
                           else np.bincount(gi, a, G)).astype(np.float32)
    act = z['act'].astype(np.int64)
    info = src[:-4] + '.json'
    acts = json.load(open(info)).get('actions') if os.path.exists(info) else None
    A = max(int(act.max()) + 1, len(acts or []))
    out['act_hist'] = np.stack([np.bincount(act[:, j], minlength=A) for j in range(act.shape[1])])
    if 'ce' in z.files and z['ce'].shape[1] == 10:                    # player_style: worker sums by form
        ce = z['ce'][:, WSLOT].astype(np.float64)
        Sr = np.asarray(S[rows])
        form = (Sr[..., 3] > 0).astype(np.int64) * (1 + (Sr[..., 2] > 0))
        kw = kn[:, WSLOT]
        key = (gi[:, None] * 2 + (~kw)) * 3 + form                     # (game, known 0 / unknown 1, form)
        out['w_form_ce_sum'] = np.bincount(key.ravel(), ce.ravel(), G * 6).reshape(G, 2, 3).astype(np.float32)
        out['w_form_n'] = np.bincount(key.ravel(), minlength=G * 6).reshape(G, 2, 3).astype(np.int32)
        # per known worker (HiveMind user id), by form: all their test states
        U = W[np.searchsorted(off, rows, 'right') - 1]                  # (n, 8) user ids in slot order
        m = kw & (U >= 0)
        uu, inv = np.unique(U[m], return_inverse=True)
        k2 = inv * 3 + form[m]
        out['w_user'] = uu
        out['w_user_ce_sum'] = np.bincount(k2, ce[m], len(uu) * 3).reshape(-1, 3).astype(np.float32)
        out['w_user_n'] = np.bincount(k2, minlength=len(uu) * 3).reshape(-1, 3).astype(np.int32)
        ug = np.unique(np.c_[inv, np.broadcast_to(gi[:, None], m.shape)[m]], axis=0)[:, 0]
        out['w_user_games'] = np.bincount(ug, minlength=len(uu)).astype(np.int32)
    if 'p_new' in z.files:                                              # new-action calibration per game and role
        p = z['p_new'].astype(np.float64); k = p.shape[2]
        names = [str(x) for x in z['new_actions']]
        new_idx = np.array([acts.index(x) for x in names])
        out['new_actions'] = z['new_actions']
        role = np.isin(np.arange(10), WSLOT).astype(np.int64)            # 0 queen slots, 1 worker slots
        key = ((gi[:, None] * 2 + role)[..., None] * k + np.arange(k))
        out['pnew_sum'] = np.bincount(key.ravel(), p.ravel(), G * 2 * k).reshape(G, 2, k).astype(np.float32)
        hit = (act[..., None] == new_idx).astype(np.float64)
        out['new_n'] = np.bincount(key.ravel(), hit.ravel(), G * 2 * k).reshape(G, 2, k).astype(np.int32)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    np.savez_compressed(dst, **out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', default='players_*,queens_*,qsm_*')
    ap.add_argument('--skip', default='smoke,limit')
    ap.add_argument('--out', default=os.path.join(HERE, 'run_evals'))
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args(argv)
    off = np.load(os.path.join(CACHE, 'game_offsets.npy'))
    S = np.load(os.path.join(CACHE, 'seat_state.npy'), mmap_mode='r')
    W = np.load(os.path.join(CACHE, 'workers.npy'))
    pats, skip = a.runs.split(','), [s for s in a.skip.split(',') if s]
    for run in sorted(os.listdir(RUNS)):
        d = os.path.join(RUNS, run)
        if not os.path.isdir(d) or not any(fnmatch.fnmatch(run, p) for p in pats) or any(s in run for s in skip):
            continue
        for f in sorted(os.listdir(d)):
            src, dst = os.path.join(d, f), os.path.join(a.out, run, f)
            if f.endswith('.json') or (f.startswith('emb_') and f.endswith('.npz')):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(src, dst)
            elif re.search(r'_f-?\d+\.npz$', f) and not f.startswith(('emb_', 'bucket_stats_')):
                if os.path.exists(dst) and not a.force:
                    continue
                try:
                    export_one(src, dst, off, S, W)
                except KeyError as e:   # not a per-row test file
                    print(f'  skip {run}/{f}: {e}')
                    continue
                print(f'{run}/{f}: {os.path.getsize(dst) / 1e6:.2f} MB', flush=True)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Early-weighted leaf occupancy. Weight per state = dt * f(t), normalized per game:
  exp30 / exp60: f = exp(-t / tau), tau in seconds since gamestart
  lin:           f = 1 - t / duration
  Lt:            f = 1 (uniform time; duplicates the main cache, kept so another model's output is complete)
Also stores win-prob trajectory summaries T (same definition as extract.py).
LEAF_FLOORS=0.25,0.5 replaces the weightings with linear decay to that floor (keys lin25, lin50).
LEAF_MODEL / LEAF_OUT env vars select another win-prob model and output dir.
Game ids/order follow the main cache (leaf_game_rep/cache/<set>/<shard>.npz).
Output: leaf_game_rep/cache_early/<set>/<shard>.npz
"""
import glob
import os
import sys
from multiprocessing import Pool

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extract  # noqa: E402
from extract import CACHE, REPO, SETS, _model, leaf_offsets, drop_unknown_map_games  # noqa: E402
from fast_materialize import fast_materialize  # noqa: E402

OUT = os.environ.get('LEAF_OUT', os.path.join(REPO, 'leaf_game_rep', 'cache_early'))
FLOORS = [float(x) for x in os.environ['LEAF_FLOORS'].split(',')] if os.environ.get('LEAF_FLOORS') else None
WEIGHTS = {'Lt': lambda t, d: np.ones_like(t),
           'exp30': lambda t, d: np.exp(-t / 30), 'exp60': lambda t, d: np.exp(-t / 60),
           'lin': lambda t, d: np.clip(1 - t / max(d, 1e-6), 0, 1)}


if FLOORS:  # linear decay to a floor: f = 1 - (1 - x) * t / duration; key 'lin<100x>'
    WEIGHTS = {f'lin{int(round(x * 100))}': (lambda x: lambda t, d: 1 - (1 - x) * np.clip(t / max(d, 1e-6), 0, 1))(x)
               for x in FLOORS}


def trajectory(raw, wt, dur):
    p = 1 / (1 + np.exp(-raw))
    sgn = np.sign(p - 0.5)
    lc = int(np.sum(sgn[1:] * sgn[:-1] < 0))
    return [np.sum(wt * np.abs(raw)), np.sum(wt * np.abs(p - 0.5)), np.sum(wt * np.minimum(p, 1 - p)),
            lc, lc / max(dur, 1.0), np.std(p),
            np.max(np.abs(np.diff(p))) if len(p) > 1 else 0.0, np.sum(np.abs(np.diff(p))),
            np.sum(wt * (p > 0.5)), float(np.mean(np.abs(p - 0.5) < 0.15)), len(p)]


def process(args):
    set_name, path = args
    base = os.path.basename(path).replace('.csv.gz', '.npz')
    out = os.path.join(OUT, set_name, base)
    if os.path.exists(out):
        return out
    ref = np.load(os.path.join(CACHE, set_name, base))['game_ids']
    states, _, gids, ts = fast_materialize(drop_unknown_map_games(path, set_name))
    b = _model(); offs = leaf_offsets(b)
    cols = b.predict(states, pred_leaf=True).astype(np.int64) + offs[:-1][None, :]
    raw = b.predict(states, raw_score=True)
    traj = []
    T = cols.shape[1]
    starts = np.flatnonzero(np.r_[True, gids[1:] != gids[:-1]])
    ends = np.r_[starts[1:], len(gids)]
    span = {g: (s, e) for g, s, e in zip(gids[starts], starts, ends)}
    acc = {k: ([], [], []) for k in WEIGHTS}
    for r, g in enumerate(ref):
        s, e = span[g]
        t = ts[s:e].astype(np.float64)
        dt = np.maximum(np.diff(np.r_[t, t[-1]]), 0)
        if dt.sum() <= 0:
            dt = np.ones_like(dt)
        traj.append(trajectory(raw[s:e], dt / dt.sum(), t[-1]))
        uq, inv = np.unique(cols[s:e].ravel(), return_inverse=True)
        for k, f in WEIGHTS.items():
            w = dt * f(t, t[-1])
            w = w / w.sum() if w.sum() > 0 else np.full(len(w), 1 / len(w))
            acc[k][0].append(np.full(len(uq), r)); acc[k][1].append(uq)
            acc[k][2].append(np.bincount(inv, weights=np.repeat(w, T)))
    shape = (len(ref), int(offs[-1]))
    save = {'game_ids': ref, 'shape': np.array(shape), 'traj': np.array(traj, dtype=np.float32)}
    for k, (rr, cc, ww) in acc.items():
        M = sp.csr_matrix((np.concatenate(ww), (np.concatenate(rr), np.concatenate(cc))),
                          shape=shape, dtype=np.float32)
        save.update({f'{k}_data': M.data, f'{k}_indices': M.indices, f'{k}_indptr': M.indptr})
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out + '.tmp.npz', **save)
    os.replace(out + '.tmp.npz', out)
    return out


if __name__ == '__main__':
    os.chdir(REPO)
    jobs = []
    for name, pat in SETS.items():
        if os.environ.get('LEAF_SETS') and name not in os.environ['LEAF_SETS'].split(','):
            continue
        files = sorted(glob.glob(pat)) if name != 'tournament' else \
            [os.path.join(REPO, '..', 'KQ_hivemind_data', pat)]
        jobs += [(name, f) for f in files]
    with Pool(3) as pool:
        for i, o in enumerate(pool.imap_unordered(process, jobs)):
            print(i, o, flush=True)

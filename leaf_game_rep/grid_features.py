#!/usr/bin/env python3
"""Gridded event-location histograms as game quality features, and a quality-classifier screen.

Per game, from raw events, counts on a fine grid (16 x 8 cells of 120 x 135 px over the 1920 x 1080 screen):
  2D: worker kills, soldier kills, queen kills, glances (bumps), berry kick-ins, gate uses;
  1D (x only, 16 bins; the snail track is one row): get on snail, snail eats a drone, snail escape.
x is put in the acting team's frame: mirrored so that team's hive is on the left (actor = killer, first
glancer, kicker, gate user, rider). Team = pid % 2 (0 blue, 1 gold); blue's hive is on the left unless
gold_on_left. Maps differ in layout; the map one-hots in the hand features let trees condition on it.

The screen sums fine cells into coarser grids and turns counts into per-type shares (each type's cells sum
to 1; all zero when the type never happens; the hand features already hold the totals).

usage: python leaf_game_rep/grid_features.py extract
       python leaf_game_rep/grid_features.py screen           # per-type share grids
       python leaf_game_rep/grid_features.py screen pooled    # one grid of all events: shares, counts, per minute
"""
import csv
import glob
import gzip
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from death_features import parse_ts  # noqa: E402

OUT = os.path.join(HERE, 'cache_grid')
W, H = 1920.0, 1080.0
NX, NY = 16, 8
T2 = ['kill_worker', 'kill_soldier', 'kill_queen', 'glance', 'kick_in', 'use_gate']
T1 = ['snail_on', 'snail_eat', 'snail_escape']
SETS = ['unf_train', 'unf_eval', 'logged_in', 'unf_fresh', 'tourn2026']


def game_counts(events):
    """events: list of (ts, type, values) sorted by time -> flat int vector, or None."""
    g2 = np.zeros((len(T2), NX, NY), np.int32)
    g1 = np.zeros((len(T1), NX), np.int32)
    gold_left = None
    won = False
    for _, et, v in events:
        try:
            if et == 'mapstart':
                gold_left = v[1] == 'True'
                continue
            if et == 'victory':
                won = True
                continue
            if gold_left is None:
                continue
            if et == 'playerKill':
                x, y, pid, k = int(v[0]), int(v[1]), int(v[2]), {'Worker': 0, 'Soldier': 1, 'Queen': 2}.get(v[4])
            elif et == 'glance':
                x, y, pid, k = int(v[0]), int(v[1]), int(v[2]), 3
            elif et == 'berryKickIn':
                x, y, pid, k = int(v[0]), int(v[1]), int(v[2]), 4
            elif et == 'useMaiden':
                x, y, pid, k = int(v[0]), int(v[1]), int(v[3]), 5
            elif et in ('getOnSnail', 'snailEat', 'snailEscape'):
                x, y, pid, k = int(v[0]), 0, int(v[2]), {'getOnSnail': 0, 'snailEat': 1, 'snailEscape': 2}[et]
            else:
                continue
        except (ValueError, IndexError):
            continue
        if k is None:
            continue
        own_left = (pid % 2 == 1) == gold_left  # gold actor & gold on left, or blue actor & blue on left
        xr = x if own_left else W - x
        ix = min(max(int(xr / W * NX), 0), NX - 1)
        if et in ('getOnSnail', 'snailEat', 'snailEscape'):
            g1[k, ix] += 1
        else:
            iy = min(max(int(y / H * NY), 0), NY - 1)
            g2[k, ix, iy] += 1
    if gold_left is None or not won:
        return None
    return np.r_[g2.ravel(), g1.ravel()]


def shard(args):
    set_name, path = args
    out = os.path.join(OUT, set_name, os.path.basename(path).replace('.csv.gz', '.npz'))
    if os.path.exists(out):
        return out
    games = {}
    with gzip.open(path, 'rt') as f:
        r = csv.reader(f); next(r)
        for row in r:
            games.setdefault(int(row[4]), []).append((parse_ts(row[1]), row[2], row[3].strip('{}').split(',')))
    gids, F = [], []
    for g, ev in games.items():
        ev.sort(key=lambda e: e[0])
        c = game_counts(ev)
        if c is not None:
            gids.append(g); F.append(c)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + '.tmp.npz'
    np.savez(tmp, game_ids=np.array(gids), F=np.array(F, dtype=np.uint16))
    os.replace(tmp, out)
    return out


def extract():
    from extract import SETS as PATS
    os.chdir(REPO)
    jobs = [(n, f) for n in SETS for f in sorted(glob.glob(PATS[n]))]
    with Pool(4) as p:
        for i, o in enumerate(p.imap_unordered(shard, jobs)):
            if i % 10 == 0:
                print(i, '/', len(jobs), o, flush=True)


def coarse(F, fx, fy):
    """Sum fine cells into (NX/fx) x (NY/fy) cells, then per-type shares."""
    n = len(F)
    a = F[:, :len(T2) * NX * NY].reshape(n, len(T2), NX // fx, fx, NY // fy, fy).sum((3, 5)).reshape(n, len(T2), -1)
    b = F[:, len(T2) * NX * NY:].reshape(n, len(T1), NX // fx, fx).sum(3)
    out = []
    for m in (a, b):
        m = m.astype(np.float32)
        s = m.sum(2, keepdims=True)
        out.append(np.divide(m, s, out=np.zeros_like(m), where=s > 0).reshape(n, -1))
    return np.hstack(out)


def pooled(F, fx, fy):
    """All located events in one grid (snail events go in the bottom row): raw counts per cell."""
    n = len(F)
    a = F[:, :len(T2) * NX * NY].reshape(n, len(T2), NX, NY).sum(1).astype(np.float32)
    a[:, :, 0] += F[:, len(T2) * NX * NY:].reshape(n, len(T1), NX).sum(1)
    return a.reshape(n, NX // fx, fx, NY // fy, fy).sum((2, 4)).reshape(n, -1)


def per_type_counts(F, fx, fy):
    n = len(F)
    a = F[:, :len(T2) * NX * NY].reshape(n, len(T2), NX // fx, fx, NY // fy, fy).sum((3, 5)).reshape(n, -1)
    b = F[:, len(T2) * NX * NY:].reshape(n, len(T1), NX // fx, fx).sum(3).reshape(n, -1)
    return np.hstack([a, b]).astype(np.float32)


def shares(m):
    s = m.sum(1, keepdims=True)
    return np.divide(m, s, out=np.zeros_like(m), where=s > 0)


def screen():
    import lightgbm as lgb
    import sklearn.metrics
    import sklearn.model_selection
    from experiment import PARAMS, N
    D = {}
    for n in SETS:
        fs = sorted(glob.glob(os.path.join(HERE, 'cache', n, '*.npz')))
        g = np.concatenate([np.load(f)['game_ids'] for f in fs])
        Q = np.vstack([np.load(f)['Q'] for f in fs])
        gs = sorted(glob.glob(os.path.join(OUT, n, '*.npz')))
        dg = np.concatenate([np.load(f)['game_ids'] for f in gs])
        dF = np.vstack([np.load(f)['F'] for f in gs])
        pos = {x: i for i, x in enumerate(dg)}
        miss = sum(x not in pos for x in g)
        G = np.array([dF[pos[x]] if x in pos else np.zeros(dF.shape[1], np.uint16) for x in g])
        print(f'{n}: {len(g)} games, {miss} without grid counts', flush=True)
        D[n] = {'gid': g, 'Q': Q, 'G': G}
    hold = np.r_[np.load(os.path.join(HERE, 'cache', 'tournament', 'late_tournament_game_events.npz'))['game_ids'],
                 D['tourn2026']['gid']]
    for n in ['unf_train', 'logged_in']:
        k = np.flatnonzero(~np.isin(D[n]['gid'], hold))[:N]
        D[n] = {a: v[k] for a, v in D[n].items()}

    # where things happen, by group (share of each type's events in own half / middle quarter of x)
    lab = {'unf_train': 'unfiltered', 'logged_in': 'logged-in', 'tourn2026': '2026 tournament'}
    print('\nshare of events in the actor\'s own half of the screen (pooled over games):')
    for n in lab:
        F = D[n]['G'].astype(np.float64)
        a = F[:, :len(T2) * NX * NY].reshape(-1, len(T2), NX, NY).sum((0, 3))
        b = F[:, len(T2) * NX * NY:].reshape(-1, len(T1), NX).sum(0)
        m = np.vstack([a, b])
        print(f'  {lab[n]:<16}' + ', '.join(f'{t} {m[i, :NX // 2].sum() / max(m[i].sum(), 1):.2f}'
                                              for i, t in enumerate(T2 + T1)))

    grids = {'4x2': (4, 4), '8x4': (2, 2), '16x8': (1, 1)}
    y = np.r_[np.zeros(N), np.ones(N)]
    G = {}
    if MODE == 'pooled':
        mins = {n: np.maximum(D[n]['Q'][:, 0], 1.0)[:, None] / 60 for n in SETS}  # duration_seconds
        for k, f in grids.items():
            P = {n: pooled(D[n]['G'], *f) for n in SETS}
            G[f'pooled share {k}'] = {n: shares(P[n]) for n in SETS}
            if k == '8x4':
                G['pooled count 8x4'] = P
                G['pooled per-min 8x4'] = {n: P[n] / mins[n] for n in SETS}
        G['per-type count 8x4'] = {n: per_type_counts(D[n]['G'], 2, 2) for n in SETS}
    else:
        G = {f'grid{k}': {n: coarse(D[n]['G'], *f) for n in SETS} for k, f in grids.items()}
    arms = {'Q': lambda n: D[n]['Q']}
    for k in G:
        arms[f'Q+{k}'] = (lambda k: lambda n: np.hstack([D[n]['Q'], G[k][n]]))(k)
    if MODE == 'pooled':
        arms['pooled share 8x4 only'] = lambda n: G['pooled share 8x4'][n]
    else:
        arms['grid8x4 only'] = lambda n: G['grid8x4'][n]
    res = {a: [] for a in arms}
    nseeds = 10
    for seed in range(nseeds):
        tr, va = sklearn.model_selection.train_test_split(np.arange(2 * N), test_size=0.2, random_state=seed, stratify=y)
        for a, fx in arms.items():
            X = np.vstack([fx('unf_train'), fx('logged_in')])
            dtr = lgb.Dataset(X[tr], y[tr])
            m = lgb.train(dict(PARAMS, seed=seed), dtr, 500, valid_sets=[lgb.Dataset(X[va], y[va], reference=dtr)],
                          callbacks=[lgb.early_stopping(20, verbose=False)])
            st = m.predict(fx('tourn2026'))
            r = {'auc': sklearn.metrics.roc_auc_score(y[va], m.predict(X[va]))}
            for ue in ('unf_fresh', 'unf_eval'):
                su = m.predict(fx(ue))
                for rec in (.99, .95):
                    r[f'{ue}@{int(rec * 100)}'] = float((su >= np.percentile(st, 100 * (1 - rec))).mean())
            if a.startswith('Q+'):
                gi = m.feature_importance('gain')
                r['grid_gain_share'] = float(gi[69:].sum() / gi.sum())
            res[a].append(r)
        print('seed', seed, 'done', flush=True)
    print(f'\npass rate and paired delta vs Q (pp, +- SE), {nseeds} seeds, anchor = 2026 tournament; lower is better')
    for a, rs in res.items():
        row = f'{a:<26} dims {arms[a]("tourn2026").shape[1]:>4}  AUC {np.mean([r["auc"] for r in rs]):.4f}'
        for m_ in ['unf_fresh@95', 'unf_fresh@99', 'unf_eval@95']:
            v = np.array([r[m_] for r in rs]) * 100; b = np.array([r[m_] for r in res['Q']]) * 100
            row += f'  {m_} {v.mean():.2f}% {(v - b).mean():+.2f}±{(v - b).std(ddof=1) / np.sqrt(nseeds):.2f}'
        print(row)
    print('\nshare of total split gain taken by the added features:')
    for a, rs in res.items():
        if a.startswith('Q+'):
            print(f"  {a:<26} {np.mean([r['grid_gain_share'] for r in rs]):.1%}")


MODE = sys.argv[2] if len(sys.argv) > 2 else 'per-type'

if __name__ == '__main__':
    {'extract': extract, 'screen': screen}[sys.argv[1]]()

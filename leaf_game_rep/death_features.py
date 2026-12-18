#!/usr/bin/env python3
"""Where do speed drones die? Per-game death-location features, and a quality-classifier screen.

From raw events: follow each drone's gate uses (speed / wings) and deaths, so a drone kill can be marked as a
speed-drone death. The kill event's killer position stands in for where the victim died (kills are contact).
Distances wrap horizontally (the map is 1920 px around). Gate x flips when gold is not on the left; hive holes
keep their positions and switch owner.

Per game (NaN when there are no such deaths):
  sd_deaths, sd_death_rate (per minute), and for speed-drone deaths the mean distance to the nearest gate,
  nearest wings gate, own hive and enemy hive, and the share within 150 px of a gate / 250 px of either hive;
  the same mean distances for plain-drone deaths as a contrast.

usage: python leaf_game_rep/death_features.py extract   # per-shard features into cache_deaths/
       python leaf_game_rep/death_features.py screen    # Q vs Q + death features, fresh holdout, 10 seeds
"""
import csv
import glob
import gzip
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
OUT = os.path.join(HERE, 'cache_deaths')
W = 1920.0
MAPS = json.load(open(os.path.join(REPO, 'map_structure_info.json')))
NAMES = ['sd_deaths', 'sd_death_rate', 'sd_dist_gate', 'sd_dist_wings_gate', 'sd_dist_own_hive',
         'sd_dist_enemy_hive', 'sd_frac_near_gate', 'sd_frac_near_hive',
         'drone_dist_gate', 'drone_dist_own_hive', 'drone_dist_enemy_hive']


def geometry(map_name, gold_on_left):
    info = MAPS[map_name]
    gates = [(t, (W - x) if not gold_on_left else x, y) for t, x, y in info['maiden_info']]
    left = np.mean(info['left_berries'], axis=0); right = np.mean(info['right_berries'], axis=0)
    hive = {'gold': left if gold_on_left else right, 'blue': right if gold_on_left else left}
    return gates, hive


def dist(x, y, px, py):
    dx = abs(x - px); dx = min(dx, W - dx)
    return float(np.hypot(dx, y - py))


def game_features(events):
    """events: list of (ts_seconds, type, values list) sorted by time."""
    geo = None; t0 = None; tend = None
    speed = {}
    sd, dr = [], []
    for ts, et, v in events:
        if et == 'mapstart':
            if v[0] not in MAPS:
                return None
            geo = geometry(v[0], v[1] == 'True')
        elif et == 'gamestart':
            t0 = ts
        elif et == 'victory':
            tend = ts
        elif et == 'useMaiden':
            pid = int(v[3])
            if v[2] == 'maiden_speed':
                speed[pid] = True
        elif et == 'playerKill' and geo is not None:
            x, y, victim, cat = int(v[0]), int(v[1]), int(v[3]), v[4]
            if cat != 'Worker':
                speed.pop(victim, None)
                continue
            gates, hive = geo
            team = 'blue' if victim % 2 == 0 else 'gold'
            other = 'gold' if team == 'blue' else 'blue'
            d_gate = min(dist(x, y, gx, gy) for _, gx, gy in gates)
            d_wing = min(dist(x, y, gx, gy) for t, gx, gy in gates if t == 'maiden_wings')
            d_own = dist(x, y, *hive[team]); d_enemy = dist(x, y, *hive[other])
            (sd if speed.get(victim) else dr).append((d_gate, d_wing, d_own, d_enemy))
            speed.pop(victim, None)
    if geo is None or t0 is None or tend is None:
        return None
    dur = max(tend - t0, 1.0)
    nan = float('nan')
    a = np.array(sd) if sd else None
    b = np.array(dr) if dr else None
    return [len(sd), len(sd) / dur * 60,
            *(a.mean(axis=0).tolist() if a is not None else [nan] * 4),
            float((a[:, 0] < 150).mean()) if a is not None else nan,
            float((np.minimum(a[:, 2], a[:, 3]) < 250).mean()) if a is not None else nan,
            *(b[:, [0, 2, 3]].mean(axis=0).tolist() if b is not None else [nan] * 3)]


def parse_ts(s):
    import datetime
    return datetime.datetime.fromisoformat(s.replace('+00', '+00:00')).timestamp()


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
        f = game_features(ev)
        if f is not None:
            gids.append(g); F.append(f)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, game_ids=np.array(gids), F=np.array(F, dtype=np.float32))
    return out


def extract():
    sys.path.insert(0, HERE)
    from extract import SETS
    os.chdir(REPO)
    jobs = []
    for name, pat in SETS.items():
        files = sorted(glob.glob(pat)) if name != 'tournament' else \
            [os.path.join(REPO, '..', 'KQ_hivemind_data', pat)]
        jobs += [(name, f) for f in files]
    with Pool(4) as p:
        for i, o in enumerate(p.imap_unordered(shard, jobs)):
            if i % 20 == 0:
                print(i, o, flush=True)


def screen():
    import lightgbm as lgb
    import sklearn.metrics
    import sklearn.model_selection
    sys.path.insert(0, HERE)
    from experiment import PARAMS, N
    sets = ['unf_train', 'logged_in', 'unf_eval', 'unf_fresh', 'tourn2026']
    D = {}
    for n in sets:
        g = np.concatenate([np.load(f)['game_ids'] for f in sorted(glob.glob(os.path.join(HERE, 'cache', n, '*.npz')))])
        Q = np.vstack([np.load(f)['Q'] for f in sorted(glob.glob(os.path.join(HERE, 'cache', n, '*.npz')))])
        dg = np.concatenate([np.load(f)['game_ids'] for f in sorted(glob.glob(os.path.join(OUT, n, '*.npz')))])
        dF = np.vstack([np.load(f)['F'] for f in sorted(glob.glob(os.path.join(OUT, n, '*.npz')))])
        pos = {x: i for i, x in enumerate(dg)}
        Dm = np.array([dF[pos[x]] if x in pos else np.full(len(NAMES), np.nan, np.float32) for x in g])
        D[n] = {'gid': g, 'Q': Q, 'D': Dm}
    hold = np.r_[np.load(os.path.join(HERE, 'cache', 'tournament', 'late_tournament_game_events.npz'))['game_ids'],
                 D['tourn2026']['gid']]
    for n in ['unf_train', 'logged_in']:
        k = np.flatnonzero(~np.isin(D[n]['gid'], hold))[:N]
        D[n] = {a: v[k] for a, v in D[n].items()}
    lab = {'unf_train': 'unfiltered', 'logged_in': 'logged-in', 'tourn2026': '2026 tournament'}
    print('median of per-game means (games with >= 1 speed-drone death):')
    for n in ['unf_train', 'logged_in', 'tourn2026']:
        Dm = D[n]['D']
        has = ~np.isnan(Dm[:, 2])
        print(f'  {lab[n]:<16} games with a speed-drone death {has.mean():.0%}; ' + ', '.join(
            f'{NAMES[j]} {np.nanmedian(Dm[:, j]):.2f}' for j in [0, 2, 3, 4, 5, 6, 7, 8, 9, 10]))
    y = np.r_[np.zeros(N), np.ones(N)]
    arms = {'Q': lambda d: d['Q'], 'Q+deaths': lambda d: np.hstack([d['Q'], d['D']]),
            'deaths only': lambda d: d['D']}
    res = {a: [] for a in arms}
    imp = np.zeros(69 + len(NAMES))
    for seed in range(10):
        tr, va = sklearn.model_selection.train_test_split(np.arange(2 * N), test_size=0.2, random_state=seed, stratify=y)
        for a, fx in arms.items():
            X = np.vstack([fx(D['unf_train']), fx(D['logged_in'])])
            dtr = lgb.Dataset(X[tr], y[tr])
            m = lgb.train(dict(PARAMS, seed=seed), dtr, 500, valid_sets=[lgb.Dataset(X[va], y[va], reference=dtr)],
                          callbacks=[lgb.early_stopping(20, verbose=False)])
            if a == 'Q+deaths':
                imp += m.feature_importance('gain')
            st = m.predict(fx(D['tourn2026']))
            r = {'auc': sklearn.metrics.roc_auc_score(y[va], m.predict(X[va]))}
            for ue in ('unf_fresh', 'unf_eval'):
                su = m.predict(fx(D[ue]))
                for rec in (.99, .95):
                    r[f'{ue}@{int(rec*100)}'] = float((su >= np.percentile(st, 100 * (1 - rec))).mean())
            res[a].append(r)
    print('\npass rate and paired delta vs Q (pp, +- SE), 10 seeds, anchor = 2026 tournament; lower is better')
    for a, rs in res.items():
        row = f'{a:<12} AUC {np.mean([r["auc"] for r in rs]):.4f}'
        for m_ in ['unf_fresh@95', 'unf_fresh@99', 'unf_eval@95']:
            v = np.array([r[m_] for r in rs]) * 100; b = np.array([r[m_] for r in res['Q']]) * 100
            row += f'  {m_} {v.mean():.2f}% {(v - b).mean():+.2f}±{(v - b).std(ddof=1) / np.sqrt(10):.2f}'
        print(row)
    sys.path.insert(0, REPO)
    from game_quality_classifier.game_quality_features import FEATURE_COLUMNS
    names = FEATURE_COLUMNS + NAMES
    order = np.argsort(-imp)
    rank = {names[i]: r + 1 for r, i in enumerate(order)}
    print('\nimportance rank (gain, of 80) of the death features in Q+deaths: ' +
          ', '.join(f'{n} #{rank[n]}' for n in NAMES))


if __name__ == '__main__':
    {'extract': extract, 'screen': screen}[sys.argv[1]]()

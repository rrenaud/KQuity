#!/usr/bin/env python3
"""One-change-at-a-time benchmark behind the "Modelling decision ablations" page.

Reference: LightGBM on all 60 features, 182K pre-2026 quality-filtered games, 10% of states, Blue/Gold
symmetry augmentation, lr 0.05, leaves = 8*(n/5000)^0.47, early stopping (40) on 10% of the games.
Every other arm changes one thing. Within a seed all arms share sampled states, validation games and game
subsets, so arm differences are paired. Every run writes runs/<arm>_s<seed>.npz (per-game mean loss for
each eval game) and .json (config, trees, totals, loss by game clock), so runs resume and results can be
resampled. Several processes can share the queue (an O_EXCL .lock file claims a task).

  python run.py --threads 14 [--limit N --out runs_limitN] [--only REGEX]
"""
import argparse, json, os, re, subprocess, sys, time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd, lightgbm as lgb
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path.insert(0, str(ROOT))
from symmetry import SWAP_PERM_60, SWAP_SIGN_60
C = HERE / 'cache'; EV = ('tourn', 'competitive', 'casual')
RATINGS = Path.home() / 'scratch/kquity-skill/player_ratings/pregame_ratings_prod_all.parquet'
BUCKETS = [0, 30, 60, 90, 120, 180, 300, 1e9]

slots = lambda off: [b + 4 * w + off for b in (4, 24) for w in range(4)]
G = {
    'eggs': [0, 20], 'berries_raw': [1, 21], 'berries_adj': [52, 53], 'berries_all': [1, 21, 52, 53],
    'warrior_counts': [2, 3, 22, 23], 'worker_slots': [*range(4, 20), *range(24, 40)],
    'workers_all': [*range(2, 20), *range(22, 40)], 'wings_all': [2, 3, 22, 23, *slots(3)],
    'military': [2, 3, 22, 23, *slots(2), *slots(3)],
    'speed_slots': slots(2), 'speed_all': [3, 23, *slots(2)], 'carrying_berry': slots(1), 'bots': slots(0),
    'gates': [*range(40, 45)], 'map': [*range(45, 49)], 'snail_pos': [49], 'snail_vel': [50], 'snail_all': [49, 50],
    'berries_left': [51], 'hist_all': [*range(54, 60)], 'hist_uplost': [54, 55],
    'hist_soldier': [56, 57], 'hist_queen': [58, 59],
}
PAIR = ['berries_all', 'eggs', 'wings_all', 'speed_all', 'carrying_berry', 'gates', 'snail_all', 'hist_all']
ALL = list(range(60)); N = 182447

def arms():
    a = {'ref': {}}
    a['nosym'] = dict(sym=0)
    a['feat52'] = dict(cols=ALL[:52])
    a['skill'] = dict(skill=1)
    a['catboost'] = dict(algo='cat'); a['fixed100x100'] = dict(algo='fixed')
    for k in (.01, .025, .05, .2, .4): a[f'keep{k}'] = dict(keep=k)
    a['unfiltered'] = dict(src='unf'); a['old_half'] = dict(half='old'); a['new_half'] = dict(half='new')
    for i in range(1, 8):
        a[f'n{i}'] = dict(shrink=i); a[f'n{i}_nosym'] = dict(shrink=i, sym=0)
    for k, v in G.items():
        a['loo_' + k] = dict(cols=[c for c in ALL if c not in v]); a['only_' + k] = dict(cols=v)
    for i, p in enumerate(PAIR):                             # two groups left out together: do they cover for each other?
        for q in PAIR[i + 1:]: a[f'pair_{p}+{q}'] = dict(cols=[c for c in ALL if c not in G[p] + G[q]])
    return a

def game_loss(p, y, inv, cnt):
    p = np.clip(p, 1e-7, 1 - 1e-7); ll = -np.where(y == 1, np.log(p), np.log1p(-p))
    return ll, np.bincount(inv, weights=ll) / cnt

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--threads', type=int, default=14); ap.add_argument('--limit', type=int)
    ap.add_argument('--out', default='runs'); ap.add_argument('--only', default='.'); ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--rounds', type=int, default=4000)
    ap.add_argument('--evals', default=','.join(EV)); ap.add_argument('--stride', type=int, default=1, help='score every k-th test state'); ap.add_argument('--lean', action='store_true', help='per-game losses only: no TTA, no saved predictions'); ar = ap.parse_args()
    out = HERE / ar.out; out.mkdir(exist_ok=True)
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    rt = pd.read_parquet(RATINGS).set_index('game_id')
    rt['known'] = 10 - rt[[c for c in rt.columns if c.endswith('_anon')]].sum(axis=1)
    rt = rt[['skill_logit_blue', 'known']].astype(np.float32)
    D = {s: [np.load(C / f'{s}_{k}.npy', mmap_mode='r' if k == 'X' else None) for k in 'Xyg'] for s in ('qf', 'unf')}
    E = {}
    for k in ar.evals.split(','):
        X, y, g, t = [np.load(C / f'eval_{k}_{c}.npy', mmap_mode='r' if c == 'X' else None) for c in 'Xygt']
        if ar.stride > 1: X, y, g, t = (np.ascontiguousarray(v[::ar.stride]) for v in (X, y, g, t))
        ids, inv, cnt = np.unique(g, return_inverse=True, return_counts=True)
        E[k] = dict(X=X, y=y, inv=inv, cnt=cnt, ids=ids, b=np.digitize(t, BUCKETS) - 1, S=rt.reindex(g).to_numpy(np.float32))
        if not (C / f'eval_{k}_games.npz').exists():
            np.savez(C / f'eval_{k}_games.npz', ids=ids, cnt=cnt)
    A = arms(); tasks = [(s, a) for s in map(int, ar.seeds.split(',')) for a in A if re.search(ar.only, a)]
    for s, a in tasks:
        tag = out / f'{a}_s{s}'
        try: os.close(os.open(f'{tag}.lock', os.O_CREAT | os.O_EXCL))
        except FileExistsError: continue
        c = A[a]; t0 = time.time(); start = datetime.now(ZoneInfo('America/Los_Angeles')).isoformat(timespec='seconds')
        X, y, g = D[c.get('src', 'qf')]
        ids = np.unique(g); rng = np.random.default_rng([s, 1])
        order = rng.permutation(ids)                       # nested subsets: the first n games
        if ar.limit: order = order[:ar.limit]
        if 'half' in c: q = np.sort(order); order = q[:len(q) // 2] if c['half'] == 'old' else q[-(len(q) // 2):]; order = np.random.default_rng([s, 4]).permutation(order)
        n = len(order) >> c.get('shrink', 0); games = order[:n]
        val_g = games[np.random.default_rng([s, 2]).random(n) < .1]
        keep = np.random.default_rng([s, 3]).random(len(y)) < c.get('keep', .1) / .5
        keep &= np.isin(g, games); val = np.isin(g, val_g)
        cols = c.get('cols', ALL); sk = c.get('skill', 0)
        def build(m):
            i = np.flatnonzero(m); x = X[i]; yy = y[i].astype(np.float32); S = rt.reindex(g[i]).to_numpy(np.float32) if sk else None
            f = lambda x, S: np.hstack([x[:, cols], S]) if sk else x[:, cols]
            if not c.get('sym', 1): return f(x, S), yy
            S2 = S * np.float32([-1, 1]) if sk else None
            return np.concatenate([f(x, S), f(x[:, SWAP_PERM_60] * SWAP_SIGN_60, S2)]), np.concatenate([yy, 1 - yy])
        algo = c.get('algo', 'lgb'); fixed = algo == 'fixed'
        Xt, yt = build(keep if fixed else keep & ~val); Xv, yv = build(keep & val)
        nl = 100 if fixed else int(np.clip(round(8 * (n / 5000) ** .47), 4, 128))
        if algo == 'cat':
            from catboost import CatBoostClassifier
            m = CatBoostClassifier(iterations=ar.rounds, depth=7, learning_rate=.05, thread_count=ar.threads, random_seed=s,
                                   allow_writing_files=False, early_stopping_rounds=40)
            m.fit(Xt, yt, eval_set=(Xv, yv), verbose=False); trees = int(m.tree_count_); pred = lambda x: m.predict_proba(x)[:, 1]
        else:
            p = dict(objective='binary', verbosity=-1, num_leaves=nl, learning_rate=.1 if fixed else .05, num_threads=ar.threads, seed=s)
            dt = lgb.Dataset(Xt, yt)
            m = lgb.train(p, dt, 100) if fixed else lgb.train(p, dt, ar.rounds, [lgb.Dataset(Xv, yv, reference=dt)],
                                                              callbacks=[lgb.early_stopping(40, verbose=False)])
            trees = 100 if fixed else int(m.best_iteration); pred = lambda x: m.predict(x, num_iteration=trees, num_threads=ar.threads)
        fit_s = time.time() - t0; r = dict(arm=a, seed=s, config={k: v for k, v in c.items()}, n_games=int(n), train_rows=len(yt), leaves=nl,
                                           trees=trees, fit_seconds=round(fit_s, 1), start_pacific=start, commit=commit, threads=ar.threads, eval={})
        z = {}
        for k, e in E.items():
            f = lambda x, S: np.hstack([x[:, cols], S]) if sk else x if cols is ALL else x[:, cols]
            p = pred(f(e['X'], e['S'])); vs = {'': p}
            if a in ('ref', 'nosym') and not ar.lean:                      # symmetrized inference
                vs['_tta'] = .5 * (p + 1 - pred(f(e['X'][:, SWAP_PERM_60] * SWAP_SIGN_60, None)))
            if a in ('ref', 'catboost', 'skill') and not ar.lean: np.save(C / f'pred_{ar.out}_{a}_s{s}_{k}.npy', p.astype(np.float32))
            if sk: vs['_hidden'] = pred(f(e['X'], np.full_like(e['S'], np.nan)))
            for suf, pp in vs.items():
                ll, gl = game_loss(pp, e['y'], e['inv'], e['cnt']); z[k + suf] = gl.astype(np.float32)
                r['eval'][k + suf] = dict(game_mn=1e3 * gl.mean(), state_mn=1e3 * ll.mean(), acc=float(((pp > .5) == e['y']).mean()),
                    bucket_sum=np.bincount(e['b'], ll, 7).tolist(), bucket_n=np.bincount(e['b'], minlength=7).tolist())
        np.savez(f'{tag}.npz', **z); r['total_seconds'] = round(time.time() - t0, 1); json.dump(r, open(f'{tag}.json', 'w'))
        print(datetime.now(ZoneInfo('America/Los_Angeles')).strftime('%H:%M:%S'), f'{a}_s{s}', f'n={n} L={nl} T={trees}',
              ' '.join(f"{k}={v['game_mn']:.2f}" for k, v in r['eval'].items()), f'{fit_s:.0f}+{time.time()-t0-fit_s:.0f}s', flush=True)

if __name__ == '__main__':
    main(); print('QUEUE DONE', flush=True); sys.stdout.flush(); os._exit(0)

#!/usr/bin/env python3
"""Downstream test: does the sqrt-leaf quality classifier pick better win-probability training data?

Time split at 2026-01-16 (as temporal_quality/generalization.py --split time):
  1. prep    -- train two 5-bag quality classifiers (80% bootstrap, seeds 0-4) on the leaf_game_rep training
                set: Q = 69 hand features, QH = Q + SVD-32 of sqrt(exp60-weighted leaf shares) of the
                preferred win-prob model. The SVD is fit on the classifier's training games only.
  2. pool    -- score every game in unfiltered shards 000-925 (all before the cutoff) with both; store a
                seeded 20% subsample of each game's states for win-prob training. Holdout games excluded.
  3. train   -- per classifier, take the top F of the pool by score; train the preferred recipe (90% state
                drop, symmetry augmentation, 100 leaves / 100 trees) for 3 seeds (each seed keeps a
                different half of the stored 20%).
  4. eval    -- log loss over all states of: the fresh 2026 late-tournament holdout (1,231 games),
                the 693 old late-tournament games, and 5K fresh 2026 unfiltered games. Paired game
                bootstrap of QH - Q (seed-averaged per-game loss), milli-nats.

usage: python leaf_game_rep/downstream.py {prep|pool|train|all}

DS_ARMS picks the classifiers (default "Q,QH:exp60"): "Q" = hand features, "QH:<w>" = hand + SVD-32 of
sqrt(leaf shares under weighting w), "H:<w>" = the SVD features alone. w is exp60 or lin0 (linear decay to 0).
The first arm is the baseline for deltas. DS_TAG names the output dir (default: downstream).
"""
import glob
import json
import os
import pickle
import sys
from multiprocessing import Pool

import lightgbm as lgb
import numpy as np
import scipy.sparse as sp
import sklearn.model_selection
from sklearn.decomposition import TruncatedSVD

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO); sys.path.insert(0, HERE)
from fast_materialize import fast_materialize  # noqa: E402
from game_quality_classifier.game_quality_features import compute_quality_features, FEATURE_COLUMNS  # noqa: E402
from symmetry import swap_teams  # noqa: E402
from extract import drop_unknown_map_games, leaf_offsets  # noqa: E402
from experiment import PARAMS, N  # noqa: E402

ARMS = os.environ.get('DS_ARMS', 'Q,QH:exp60').split(',')
WEIGHTINGS = sorted({a.split(':')[1] for a in ARMS if ':' in a})
WKEY = {'exp60': 'exp60', 'lin0': 'lin'}  # key in cache_early


def wfun(w, t):
    if w == 'exp60':
        return np.exp(-t / 60)
    if w == 'lin0':
        return np.clip(1 - t / max(t[-1], 1e-6), 0, 1)
    raise ValueError(w)


def arm_X(arm, Q, H):
    if arm == 'Q':
        return Q
    kind, w = arm.split(':')
    return H[w] if kind == 'H' else np.hstack([Q, H[w]])


def akey(arm):
    return arm.replace(':', '_')


OUT = os.path.join(HERE, os.environ.get('DS_TAG', 'downstream'))
POOL = os.path.join(OUT, 'pool')
PREF = os.path.join(REPO, 'current_preferred_model.mdl')
BAGS, SEEDS, FRACS = 5, 3, [0.2, 0.1]
KEEP = 0.2  # stored share of states per pool game; each win-prob seed uses half of it (= 90% drop)


def load_cls_sets():
    def load(name):
        parts = []
        for f in sorted(glob.glob(os.path.join(HERE, 'cache_early', name, '*.npz'))):
            z = np.load(f); m = np.load(os.path.join(HERE, 'cache', name, os.path.basename(f)))
            parts.append((z['game_ids'], m['Q'], {w: sp.csr_matrix(
                (z[f'{WKEY[w]}_data'], z[f'{WKEY[w]}_indices'], z[f'{WKEY[w]}_indptr']), shape=tuple(z['shape']))
                for w in WEIGHTINGS}))
        return (np.concatenate([p[0] for p in parts]), np.vstack([p[1] for p in parts]),
                {w: sp.vstack([p[2][w] for p in parts]).tocsr() for w in WEIGHTINGS})
    hold = holdout_ids()
    sets = {}
    for n in ['unf_train', 'logged_in']:
        g, q, L = load(n)
        keep = np.flatnonzero(~np.isin(g, hold))[:N]
        sets[n] = (g[keep], q[keep], {w: M[keep] for w, M in L.items()})
    return sets


def holdout_ids():
    old = np.load(os.path.join(HERE, 'cache', 'tournament', 'late_tournament_game_events.npz'))['game_ids']
    new = [int(x) for x in open(os.path.join(REPO, '..', 'KQ_hivemind_data', 'late_tournament_games_2026',
                                             'wide_gt7teams_last10_game_ids.txt')) if x.strip()]
    return np.r_[old, np.array(new, dtype=np.int64)]


def prep():
    os.makedirs(OUT, exist_ok=True)
    sets = load_cls_sets()
    svd, H = {}, {}
    for w in WEIGHTINGS:
        Lall = sp.vstack([sets['unf_train'][2][w], sets['logged_in'][2][w]]).sqrt()
        svd[w] = TruncatedSVD(32, random_state=0).fit(Lall)
        H[w] = svd[w].transform(Lall).astype(np.float32)
    Q = np.vstack([sets['unf_train'][1], sets['logged_in'][1]])
    y = np.r_[np.zeros(N), np.ones(N)]
    models = {a: [] for a in ARMS}
    for arm in ARMS:
        X = arm_X(arm, Q, H)
        for seed in range(BAGS):  # same split/bag logic as train_and_evaluate(bag_fraction=0.8)
            tr, va = sklearn.model_selection.train_test_split(np.arange(2 * N), test_size=0.2,
                                                              random_state=seed, stratify=y)
            rng = np.random.RandomState(seed + 1_000_000)
            tr = tr[rng.choice(len(tr), size=int(len(tr) * 0.8), replace=True)]
            dtr = lgb.Dataset(X[tr], y[tr])
            m = lgb.train(dict(PARAMS, seed=seed), dtr, 500,
                          valid_sets=[lgb.Dataset(X[va], y[va], reference=dtr)],
                          callbacks=[lgb.early_stopping(20, verbose=False)])
            models[arm].append(m.model_to_string())
        print(arm, 'trained', flush=True)
    pickle.dump({'svd': svd, 'models': models}, open(os.path.join(OUT, 'prep.pkl'), 'wb'))


_W = None


def _init():
    global _W
    d = pickle.load(open(os.path.join(OUT, 'prep.pkl'), 'rb'))
    b = lgb.Booster(model_file=PREF)
    _W = {'svd': d['svd'], 'pref': b, 'offs': leaf_offsets(b), 'hold': holdout_ids(),
          'cls': {a: [lgb.Booster(model_str=s) for s in ms] for a, ms in d['models'].items()}}


def game_features(path, tag):
    """Q, sqrt-exp60 SVD features and materialized states for every game in a CSV."""
    path = drop_unknown_map_games(path, tag)
    qf = compute_quality_features(path).set_index('game_id')
    X, y, g, ts = fast_materialize(path)
    b, offs = _W['pref'], _W['offs']
    cols = b.predict(X, pred_leaf=True).astype(np.int64) + offs[:-1][None, :]
    T = cols.shape[1]
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]]); ends = np.r_[starts[1:], len(g)]
    gids, rr, cc, spans = [], [], [], []
    ww = {w: [] for w in WEIGHTINGS}
    for s, e in zip(starts, ends):
        if g[s] not in qf.index:
            continue
        t = ts[s:e].astype(np.float64)
        dt = np.maximum(np.diff(np.r_[t, t[-1]]), 0)
        if dt.sum() <= 0:
            dt = np.ones_like(dt)
        uq, inv = np.unique(cols[s:e].ravel(), return_inverse=True)
        rr.append(np.full(len(uq), len(gids))); cc.append(uq)
        for wn in WEIGHTINGS:
            w = dt * wfun(wn, t)
            w = w / w.sum() if w.sum() > 0 else np.full(len(w), 1 / len(w))
            ww[wn].append(np.bincount(inv, weights=np.repeat(w, T)))
        gids.append(g[s]); spans.append((s, e))
    rr, cc = np.concatenate(rr), np.concatenate(cc)
    H = {}
    for wn in WEIGHTINGS:
        L = sp.csr_matrix((np.concatenate(ww[wn]), (rr, cc)), shape=(len(gids), int(offs[-1])))
        H[wn] = _W['svd'][wn].transform(L.sqrt()).astype(np.float32)
    gids = np.array(gids)
    Q = qf.loc[gids, FEATURE_COLUMNS].values.astype(np.float32)
    return gids, Q, H, X, y, g, spans


def pool_shard(path):
    out = os.path.join(POOL, os.path.basename(path).replace('.csv.gz', '.npz'))
    if os.path.exists(out):
        return out
    gids, Q, H, X, y, g, spans = game_features(path, 'pool')
    sc = {a: np.mean([m.predict(arm_X(a, Q, H)) for m in ms], axis=0) for a, ms in _W['cls'].items()}
    rng = np.random.default_rng(int(os.path.basename(path)[11:-7]))
    keep = np.zeros(len(g), bool)
    for s, e in spans:
        keep[s:e] = rng.random(e - s) < KEEP
    keep &= ~np.isin(g, _W['hold'])
    ok = ~np.isin(gids, _W['hold'])
    np.savez(out + '.tmp.npz', gids=gids[ok], **{f'score_{akey(a)}': v[ok] for a, v in sc.items()},
             X=X[keep].astype(np.float32), y=y[keep], g=g[keep])
    os.replace(out + '.tmp.npz', out)
    return out


def eval_set(name, path, max_games=None):
    """All states of an eval set: (X, y, game_id)."""
    cache = os.path.join(OUT, f'eval_{name}.npz')
    if os.path.exists(cache):
        z = np.load(cache)
        return z['X'], z['y'], z['g']
    Xs, ys, gs = [], [], []
    for p in sorted(glob.glob(path)):
        p = drop_unknown_map_games(p, 'eval')
        X, y, g, _ = fast_materialize(p)
        Xs.append(X); ys.append(y); gs.append(g)
    X, y, g = np.vstack(Xs), np.concatenate(ys), np.concatenate(gs)
    if max_games:
        keep = np.isin(g, np.unique(g)[:max_games])
        X, y, g = X[keep], y[keep], g[keep]
    np.savez(cache, X=X, y=y, g=g)
    return X, y, g


def per_game_loss(p, y, g):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    ll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    u, inv, cnt = np.unique(g, return_inverse=True, return_counts=True)
    return u, np.bincount(inv, weights=ll), cnt  # per-game sum of state losses and state counts


def train_eval():
    files = sorted(glob.glob(os.path.join(POOL, '*.npz')))
    gids = np.concatenate([np.load(f)['gids'] for f in files])
    score = {a: np.concatenate([np.load(f)[f'score_{akey(a)}'] for f in files]) for a in ARMS}
    print(f'pool: {len(gids)} games from {len(files)} shards', flush=True)
    X = np.vstack([np.load(f)['X'] for f in files]); y = np.concatenate([np.load(f)['y'] for f in files])
    g = np.concatenate([np.load(f)['g'] for f in files])
    print(f'stored states: {len(y)}', flush=True)
    evals = {
        'tourn2026': eval_set('tourn2026', os.path.join(HERE, 'cache', 'fresh', 'tourn2026.csv.gz')),
        'tourn_old': eval_set('tourn_old', os.path.join(REPO, '..', 'KQ_hivemind_data', 'late_tournament_games',
                                                        'late_tournament_game_events.csv.gz')),
        'unf_fresh': eval_set('unf_fresh', os.path.join(REPO, 'unfiltered_partitioned', 'gameevents_10[0-4][23].csv.gz'),
                              max_games=5000),
    }
    res = {}
    for frac in FRACS:
        k = int(len(gids) * frac)
        sel = {a: gids[np.argsort(-score[a], kind='stable')[:k]] for a in score}
        ov = {a: len(np.intersect1d(sel[ARMS[0]], sel[a])) / k for a in ARMS[1:]}
        print(f'\ntop {frac:.0%} = {k} games; overlap with {ARMS[0]}: ' +
              ', '.join(f'{a} {v:.1%}' for a, v in ov.items()), flush=True)
        res[frac] = {'k': k, 'overlap': ov, 'loss': {}}
        for a in ARMS:
            in_sel = np.isin(g, sel[a])
            idx = np.flatnonzero(in_sel)
            for seed in range(SEEDS):
                rng = np.random.default_rng(seed)
                sub = idx[rng.random(len(idx)) < 0.5]
                Xt, yt = X[sub], y[sub]
                Xs, ys = swap_teams(Xt, yt)
                m = lgb.train({'num_leaves': 100, 'objective': 'binary', 'metric': 'binary_logloss',
                               'boosting': 'gbdt', 'verbose': -1, 'seed': seed, 'num_threads': 4},
                              lgb.Dataset(np.vstack([Xt, Xs]), np.r_[yt, ys]), num_boost_round=100)
                for e, (Xe, ye, ge) in evals.items():
                    u, s_, c = per_game_loss(m.predict(Xe), ye, ge)
                    res[frac]['loss'].setdefault(e, {}).setdefault(a, []).append(s_)
                    res[frac]['loss'][e]['games'] = u; res[frac]['loss'][e]['counts'] = c
                print(f'  {a} seed {seed}: {len(sub)} states; ' + ', '.join(
                    f'{e} {res[frac]["loss"][e][a][-1].sum() / res[frac]["loss"][e]["counts"].sum() * 1000:.2f}'
                    for e in evals), flush=True)
    report(res, evals)


def report(res, evals):
    rng = np.random.default_rng(0)
    out = {}
    base = ARMS[0]
    print(f'\nlog loss (milli-nats per state), mean over seeds; delta = arm - {base}; negative = arm better')
    print(f"{'arm':<11} {'set':<11} {'top':>5} {base:>9} {'arm':>9} {'delta':>8} {'seed SD':>8} {'95% game bootstrap':>22}")
    for frac, r in res.items():
      for arm in ARMS[1:]:
        for e in evals:
            L = r['loss'][e]; c = L['counts']
            q = np.mean(L[base], axis=0); h = np.mean(L[arm], axis=0)  # per-game summed loss, seed-avg
            lq, lh = q.sum() / c.sum() * 1000, h.sum() / c.sum() * 1000
            per_seed = [(hs.sum() - qs.sum()) / c.sum() * 1000 for qs, hs in zip(L[base], L[arm])]
            n = len(c); bs = []
            for _ in range(2000):
                i = rng.integers(0, n, n)
                bs.append((h[i].sum() - q[i].sum()) / c[i].sum() * 1000)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            out[f'{arm}|{e}@{frac}'] = dict(base=lq, arm=lh, delta=lh - lq, seed_sd=float(np.std(per_seed, ddof=1)),
                                            ci=[float(lo), float(hi)], k=r['k'], overlap=r['overlap'][arm], games=n)
            print(f'{arm:<11} {e:<11} {frac:>5.0%} {lq:>9.2f} {lh:>9.2f} {lh - lq:>+8.2f} {np.std(per_seed, ddof=1):>8.2f} '
                  f'[{lo:+7.2f}, {hi:+7.2f}]  ({n} games)')
    json.dump(out, open(os.path.join(HERE, f'results_{os.path.basename(OUT)}.json'), 'w'), indent=1)


def pool():
    os.makedirs(POOL, exist_ok=True)
    shards = [p for p in sorted(glob.glob(os.path.join(REPO, 'unfiltered_partitioned', 'gameevents_*.csv.gz')))
              if int(os.path.basename(p)[11:-7]) <= 925]
    with Pool(4, initializer=_init) as pl:
        for i, o in enumerate(pl.imap_unordered(pool_shard, shards)):
            if i % 25 == 0:
                print(i, '/', len(shards), o, flush=True)


if __name__ == '__main__':
    os.chdir(REPO)
    step = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if step in ('prep', 'all'):
        prep()
    if step in ('pool', 'all'):
        pool()
    if step in ('train', 'all'):
        train_eval()

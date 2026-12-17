"""Active-learning test: do games picked by leaf-count EPIG improve tournament predictions
more than games picked by BALD or at random?

Per seed:
  1. Train a base win-probability GBM on n_base random quality-filtered games.
  2. Score each candidate game (the rest of the qf sample + rejected logged-in games) under the
     base model's diagonal Laplace leaf posterior (see epig.py):
         BALD(g) = 1/2 sum_l h_gl / Pi_l                       (information about leaf values)
         EPIG(g) = 1/2 sum_l a_l (1/Pi_l - 1/(Pi_l + h_gl))     (information about target labels)
     Pi_l = 1 + H_l from the base model's own training rows; a_l from the target set
     (late_tournament_games); h_gl the game's p(1-p)-weighted leaf visits.
  3. For each strategy pick k games, retrain from scratch on base + picks, and score log-loss
     on the eval set (late_tournament_games_2026 wide holdout, never used for selection)
     and on the target set.

Strategies (bald/epig also in a _norm form that counts each game's outcome once,
not once per state): random (whole pool), random_qf (pool minus rejected games: controls for EPIG
merely avoiding them), bald, epig (top-k), epig_power (sample k with p ~ EPIG, Gumbel top-k;
a cheap guard against picking k near-duplicates).

Presets: fast (~30 s total) and full. Writes WORK/al_<preset>.json.
"""
import argparse
import json
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import scipy.sparse as sp

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from symmetry import swap_teams  # noqa: E402

WORK = os.path.join(REPO, 'leaf_embedding', 'work')
PRESETS = {
    'fast': dict(n_base=1500, n_pool_qf=5000, n_pool_rej=1000, ks=[500], trees=20, leaves=15,
                 seeds=[0, 1, 2, 3], symaug=False, target_games=300, eval_games=400),
    'full': dict(n_base=8000, n_pool_qf=32000, n_pool_rej=8000, ks=[1000, 4000], trees=100, leaves=100,
                 seeds=[0, 1, 2, 3, 4], symaug=True, target_games=None, eval_games=None),
}
STRATS = ['random', 'random_qf', 'bald', 'epig', 'epig_power', 'bald_norm', 'epig_norm', 'epig_norm_power']


def logloss(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


class Cache:
    def __init__(self):
        z = np.load(os.path.join(WORK, 'al_cache.npz'))
        self.S, self.Y, self.off = z['states'], z['labels'], z['offsets']
        self.groups = z['groups']
        names = list(z['group_names'])
        self.gi = {n: np.flatnonzero(self.groups == names.index(n)) for n in names}

    def rows(self, games):
        return np.concatenate([np.arange(self.off[g], self.off[g + 1]) for g in games])

    def xy(self, games):
        r = self.rows(games)
        return self.S[r], self.Y[r]


def train(X, y, cfg, seed):
    if cfg['symaug']:
        Xs, ys = swap_teams(X, y)
        X, y = np.concatenate([X, Xs]), np.concatenate([y, ys])
    params = dict(objective='binary', num_leaves=cfg['leaves'], learning_rate=0.1, min_data_in_leaf=20,
                  verbose=-1, seed=seed, num_threads=os.cpu_count())
    return lgb.train(params, lgb.Dataset(X, y.astype(np.float32)), cfg['trees']), X


def leaf_cols(model, X, cfg):
    lv = model.predict(X, pred_leaf=True).astype(np.int32)
    return lv + np.arange(lv.shape[1], dtype=np.int32) * cfg['leaves']


def leaf_hess(model, X, cfg, C=300_000):
    """Per-state leaf columns are big (states x trees): yield (row offset, cols, p(1-p)) chunk by chunk."""
    for i in range(0, len(X), C):
        p = model.predict(X[i:i + C])
        yield i, leaf_cols(model, X[i:i + C], cfg), p * (1 - p)


def scores(model, Xtrain, cache, pool, target, cfg):
    nc, T = cfg['trees'] * cfg['leaves'], cfg['trees']
    H = np.zeros(nc)
    for _, c, q in leaf_hess(model, Xtrain, cfg):
        H += np.bincount(c.ravel(), np.repeat(q, T), nc)
    Pi = 1.0 + H
    Xt, _ = cache.xy(target)
    a = np.zeros(nc)
    for _, c, q in leaf_hess(model, Xt, cfg):
        a += np.bincount(c.ravel(), np.repeat(q, T), nc)
    a /= len(Xt)
    r = cache.rows(pool)
    gidx = np.repeat(np.arange(len(pool)), cache.off[pool + 1] - cache.off[pool])
    h = sp.csr_matrix((len(pool), nc))
    for i, c, q in leaf_hess(model, cache.S[r], cfg):
        g = gidx[i:i + len(q)]
        h = h + sp.csr_matrix((np.repeat(q, T).astype(np.float32), (np.repeat(g, T).astype(np.int32), c.ravel())),
                              shape=(len(pool), nc))
    h = h.tocoo()
    h.sum_duplicates()
    out = {}
    n_states = (cache.off[pool + 1] - cache.off[pool]).astype(np.float64)
    # raw: one row per state, as training sees it. norm: the game's one outcome counted once
    # (its visits divided by its state count), so long games are not credited per state.
    for tag, hd in (('', h.data), ('_norm', h.data / n_states[h.row])):
        out['bald' + tag] = 0.5 * np.bincount(h.row, hd / Pi[h.col], len(pool))
        out['epig' + tag] = 0.5 * np.bincount(h.row, a[h.col] * (1 / Pi[h.col] - 1 / (Pi[h.col] + hd)), len(pool))
    return out


def pick(strat, k, sc, is_rej, rng):
    n = len(is_rej)
    if strat.endswith('_power'):
        g = rng.gumbel(size=n)
        return np.argsort(-(np.log(np.maximum(sc[strat[:-6]], 1e-300)) + g))[:k]
    if strat in sc:
        return np.argsort(-sc[strat])[:k]
    if strat == 'random':
        return rng.choice(n, k, replace=False)
    if strat == 'random_qf':
        return rng.choice(np.flatnonzero(~is_rej), k, replace=False)
    raise ValueError(strat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preset', choices=list(PRESETS), default='fast')
    a = ap.parse_args()
    cfg = PRESETS[a.preset]
    t0 = time.time()
    cache = Cache()
    rng0 = np.random.default_rng(123)
    target = cache.gi['target'] if cfg['target_games'] is None else rng0.choice(cache.gi['target'], cfg['target_games'], replace=False)
    evalg = cache.gi['eval'] if cfg['eval_games'] is None else rng0.choice(cache.gi['eval'], cfg['eval_games'], replace=False)
    Xe, ye = cache.xy(evalg)
    Xt, yt = cache.xy(target)
    out = dict(preset=a.preset, cfg=cfg, runs=[])
    for seed in cfg['seeds']:
        rng = np.random.default_rng(seed)
        qf = rng.permutation(cache.gi['qf'])
        base = qf[:cfg['n_base']]
        pool = np.r_[qf[cfg['n_base']:cfg['n_base'] + cfg['n_pool_qf']],
                     rng.choice(cache.gi['rej'], cfg['n_pool_rej'], replace=False)]
        is_rej = np.r_[np.zeros(cfg['n_pool_qf'], bool), np.ones(cfg['n_pool_rej'], bool)]
        Xb, yb = cache.xy(base)
        m0, Xb_aug = train(Xb, yb, cfg, seed)
        base_res = dict(eval=logloss(ye, m0.predict(Xe)), target=logloss(yt, m0.predict(Xt)))
        sc = scores(m0, Xb_aug, cache, pool, target, cfg)
        run = dict(seed=seed, base=base_res, picks={})
        print(f'seed {seed} base {base_res} ({time.time() - t0:.1f}s)', flush=True)
        for k in cfg['ks']:
            for s in STRATS:
                idx = pick(s, k, sc, is_rej, np.random.default_rng(seed * 1000 + k))
                X, y = cache.xy(np.r_[base, pool[idx]])
                m, _ = train(X, y, cfg, seed)
                r = dict(eval=logloss(ye, m.predict(Xe)), target=logloss(yt, m.predict(Xt)),
                         share_rej=float(is_rej[idx].mean()),
                         states_per_game=float(np.mean(cache.off[pool[idx] + 1] - cache.off[pool[idx]])))
                run['picks'][f'{s}@{k}'] = r
                print(f'  k={k} {s:10s} eval {r["eval"]:.5f} target {r["target"]:.5f} '
                      f'rej {r["share_rej"]:.2f} len {r["states_per_game"]:.0f} ({time.time() - t0:.1f}s)', flush=True)
        out['runs'].append(run)
    out['seconds'] = time.time() - t0
    # summary: mean and std over seeds of log-loss change vs random
    summ = {}
    for key in out['runs'][0]['picks']:
        for split in ('eval', 'target'):
            v = np.array([r['picks'][key][split] for r in out['runs']])
            rk = 'random@' + key.split('@')[1]
            d = v - np.array([r['picks'][rk][split] for r in out['runs']])
            summ.setdefault(key, {})[split] = dict(mean=float(v.mean()), std=float(v.std()),
                                                  vs_random=float(d.mean()), vs_random_std=float(d.std()))
    out['summary'] = summ
    json.dump(out, open(os.path.join(WORK, f'al_{a.preset}.json'), 'w'), indent=1)
    print(json.dumps(summ, indent=1))
    print(f'total {out["seconds"]:.1f}s')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Stability of the worker style map across the 5 CV fits of player_style.py (emb_<cfg>_f{0..4}.npz).

Players: the workers on the worker map (results_<run>_<emb f0>_workermap.json) that have an embedding in every fold.
Each fold's embedding is centred over those players. For every pair of folds:
  rsa      Spearman of the upper triangles of the two player x player cosine matrices (rotation-free)
  cka      linear CKA of the two centred embeddings
  reid     after an orthogonal Procrustes map from fold j onto fold i, the share of players whose closest player
           (cosine) in fold i is themselves; chance 1/n
  self_cos per-player cosine with themselves after that map (median), vs the median cosine to other players
  nn@8     overlap of the 8 nearest neighbours (cosine), as on the page; chance 8/(n-1). Also on the embedding with
           the drone rating (+ has-rating) and warrior time regressed out ("nns", the page's second table)
  ari_k    adjusted Rand index of k-means (k = 2..8, 50 inits) fitted separately on each fold. Reference: ARI of
           k-means on the same fold with a different seed (how much k-means alone moves)
  pc       |Spearman| of PC1..4 scores between folds (PCs are sign- and rotation-ambiguous; only PC1 is well separated)
Per player: Procrustes self-cosine averaged over pairs, against seat-games (terciles).

Caveat: the training sets of two folds share 3 of 5 parts of the games (75% of each fit), so agreement here is an
upper bound on what disjoint data would give.

usage: python state_seq/worker_stability.py --run players_v2 --cfg qw_ctx_time_head_seat
"""
import argparse
import itertools
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def cos_mat(X):
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    return Xn @ Xn.T


def knn(X, k):
    C = cos_mat(X); np.fill_diagonal(C, -9)
    return np.argsort(-C, 1)[:, :k]


def resid(X, Z):
    Z1 = np.c_[np.ones(len(Z)), Z]
    return X - Z1 @ np.linalg.lstsq(Z1, X, rcond=None)[0]


def procrustes(A, B):
    """Orthogonal R minimising |B R - A|."""
    U, _, Vt = np.linalg.svd(B.T @ A)
    return U @ Vt


def main(argv=None):
    from scipy.stats import spearmanr
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', default='players_v2')
    ap.add_argument('--cfg', default='qw_ctx_time_head_seat')
    ap.add_argument('--folds', default='0,1,2,3,4')
    ap.add_argument('--knn', type=int, default=8)
    ap.add_argument('--embs', default='', help='instead of --run/--folds: comma-separated label=path.npz embeddings to compare')
    ap.add_argument('--map', default='', help='worker map json giving the players (default: the --run fold-0 map)')
    ap.add_argument('--out', default='', help='output stem name (default from --run/--cfg)')
    a = ap.parse_args(argv)
    if a.embs:
        paths = dict(x.split('=', 1) for x in a.embs.split(','))
    else:
        paths = {int(f): os.path.join(HERE, 'runs', a.run, f'emb_{a.cfg}_f{f}.npz') for f in a.folds.split(',')}
    folds = list(paths)
    wm = json.load(open(a.map or os.path.join(HERE, f'results_{a.run}_emb_{a.cfg}_f0_workermap.json')))
    ids = [w['id'] for w in wm['workers']]
    emb = {}
    for f, path in paths.items():
        z = np.load(path)
        emb[f] = {int(u): (e, int(g)) for u, e, g in zip(z['w_user_id'], z['w_emb'], z['w_games'])}
    n_map = len(ids)
    ids = [u for u in ids if all(u in emb[f] for f in folds)]
    W = {w['id']: w for w in wm['workers']}
    n = len(ids)
    X = {f: np.array([emb[f][u][0] for u in ids], float) for f in folds}
    X = {f: x - x.mean(0) for f, x in X.items()}
    G = np.array([np.mean([emb[f][u][1] for f in folds]) for u in ids])
    mu = np.array([np.nan if W[u]['rating'] is None else W[u]['rating'] for u in ids])
    has = ~np.isnan(mu)
    Z = np.c_[np.where(has, mu, np.nanmean(mu)), has, [W[u]['wings'] for u in ids]]
    Xr = {f: resid(x, Z) for f, x in X.items()}
    iu = np.triu_indices(n, 1)
    k = a.knn
    nn = {f: knn(X[f], k) for f in folds}
    nnr = {f: knn(Xr[f], k) for f in folds}
    ks = range(2, 9)
    lab = {(f, kk): KMeans(kk, n_init=50, random_state=0).fit_predict(X[f]) for f in folds for kk in ks}
    lab_seed = {(f, kk): KMeans(kk, n_init=50, random_state=1).fit_predict(X[f]) for f in folds for kk in ks}
    P = {}
    for f in folds:
        _, _, Vt = np.linalg.svd(X[f], full_matrices=False)
        P[f] = X[f] @ Vt[:4].T

    def cka(A, B):
        return float(np.linalg.norm(A.T @ B) ** 2 / (np.linalg.norm(A.T @ A) * np.linalg.norm(B.T @ B)))

    pairs, selfc = [], np.zeros(n)
    for i, j in itertools.combinations(folds, 2):
        Ci, Cj = cos_mat(X[i]), cos_mat(X[j])
        Xj = X[j] @ procrustes(X[i], X[j])
        C = cos_mat(np.r_[X[i], Xj])[:n, n:]          # rows fold i, cols fold j (aligned)
        sc = np.diag(C); selfc += sc
        oth = C[~np.eye(n, dtype=bool)]
        pairs.append(dict(
            pair=[i, j],
            rsa=float(spearmanr(Ci[iu], Cj[iu])[0]),
            rsa_resid=float(spearmanr(cos_mat(Xr[i])[iu], cos_mat(Xr[j])[iu])[0]),
            cka=cka(X[i], X[j]),
            reid=float(np.mean(np.argmax(C, 0) == np.arange(n))),
            self_cos=float(np.median(sc)), other_cos=float(np.median(oth)),
            nn=float(np.mean([len(set(nn[i][p]) & set(nn[j][p])) / k for p in range(n)])),
            nn_resid=float(np.mean([len(set(nnr[i][p]) & set(nnr[j][p])) / k for p in range(n)])),
            ari={kk: float(adjusted_rand_score(lab[i, kk], lab[j, kk])) for kk in ks},
            pc=[float(abs(spearmanr(P[i][:, c], P[j][:, c])[0])) for c in range(4)]))
    selfc /= len(pairs)
    ari_seed = {kk: float(np.mean([adjusted_rand_score(lab[f, kk], lab_seed[f, kk]) for f in folds])) for kk in ks}
    m = lambda key: float(np.mean([p[key] for p in pairs]))
    rng = lambda key: (min(p[key] for p in pairs), max(p[key] for p in pairs))
    L = [f'{a.embs or (a.run + " " + a.cfg)}: {n} of {n_map} map workers with an embedding in all of {folds}; '
         f'{len(pairs)} pairs. Mean [min, max] over pairs.', '']
    if a.embs:
        L += [f'  pair {p["pair"]}: rsa {p["rsa"]:.3f}, rsa_resid {p["rsa_resid"]:.3f}, cka {p["cka"]:.3f}, reid {p["reid"]:.3f}, '
              f'self_cos {p["self_cos"]:.3f}, nn {p["nn"]:.3f}, nn_resid {p["nn_resid"]:.3f}, ari5 {p["ari"][5]:.2f}, '
              f'pc {", ".join(f"{v:.2f}" for v in p["pc"])}' for p in pairs] + ['']
    for key, desc in [('rsa', 'cosine-matrix Spearman (RSA)'), ('rsa_resid', 'RSA, rating + warrior time regressed out'),
                      ('cka', 'linear CKA'), ('reid', f're-identification after Procrustes (chance {1 / n:.3f})'),
                      ('self_cos', 'median self cosine after Procrustes'), ('other_cos', 'median cosine to other players'),
                      ('nn', f'{k}-NN overlap (chance {k / (n - 1):.3f})'), ('nn_resid', f'{k}-NN overlap, regressed out')]:
        lo, hi = rng(key)
        L.append(f'  {desc:<48} {m(key):.3f} [{lo:.3f}, {hi:.3f}]')
    L.append('  |Spearman| of PC scores: ' + ', '.join(
        f'PC{c + 1} {np.mean([p["pc"][c] for p in pairs]):.2f}' for c in range(4)))
    L.append('')
    L.append('  k-means ARI      ' + ' '.join(f'k={kk:<5}' for kk in ks))
    L.append('  across folds     ' + ' '.join(f'{np.mean([p["ari"][kk] for p in pairs]):<7.2f}' for kk in ks))
    L.append('  same fold, seed  ' + ' '.join(f'{ari_seed[kk]:<7.2f}' for kk in ks))
    L.append('')
    t = np.quantile(G, [1 / 3, 2 / 3])
    terc = np.digitize(G, t)
    for c in range(3):
        s = terc == c
        L.append(f'  seat-games tercile {c + 1} ({int(G[s].min())}-{int(G[s].max())} games, {int(s.sum())} workers): '
                 f'mean self cosine {selfc[s].mean():.3f}')
    L.append(f'  Spearman(self cosine, games) {spearmanr(selfc, G)[0]:+.2f}')
    o = np.argsort(selfc)
    L.append('  least stable: ' + ', '.join(f'{W[ids[p]]["name"]} {selfc[p]:.2f} ({int(G[p])}g)' for p in o[:8]))
    txt = '\n'.join(L)
    print(txt)
    stem = os.path.join(HERE, f'results_{a.out}_worker_stability' if a.out else f'results_{a.run}_{a.cfg}_worker_stability')
    open(stem + '.txt', 'w').write(txt + '\n')
    json.dump(dict(run=a.run, cfg=a.cfg, folds=folds, n=n, pairs=pairs, ari_seed=ari_seed,
                   players=[dict(id=u, name=W[u]['name'], games=float(g), self_cos=float(s)) for u, g, s in zip(ids, G, selfc)]),
              open(stem + '.json', 'w'), indent=1)


if __name__ == '__main__':
    main()

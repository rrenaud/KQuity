#!/usr/bin/env python3
"""Size-vs-KL harness for compressing the preferred win-probability model.

Steps (see README.md):
  1. lossless re-encoding (shared split table + DAG back-references)
  2. leaf-value codebook (traffic/curvature-weighted k-means, then LS refit)
  3. global L1 leaf refit on the leaf-indicator design (Ren et al. 2015 style),
     optionally followed by step 2 quantization

Every variant is encoded with forest_codec, decoded from bytes, and its
decoded predictions are checked against the values the metrics are computed
from, so each reported size is the size of a model that really reproduces
the reported numbers.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import lightgbm as lgb  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.linear_model import Lasso  # noqa: E402
from scipy.sparse.linalg import lsqr  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from event_codec import read_packed_games, materialize_entries  # noqa: E402
from packed_games import read_game_ids  # noqa: E402
from symmetry import swap_teams  # noqa: E402
from model_compression import forest_codec as fc  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(REPO, 'current_preferred_model.mdl')
DATA = os.environ.get('KQ_DATA', '/home/user/KQ_hivemind_data')
QF = os.path.join(DATA, 'quality_filtered/encoded/all_games.kqg')
HOLDOUT = os.path.join(DATA, 'late_tournament_games/encoded/all_games.kqg')


def sigmoid(z: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return 1.0 / (1.0 + np.exp(-z))


def bernoulli_kl(p: npt.NDArray[np.float64], q: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    eps = 1e-12
    p = np.clip(p, eps, 1 - eps); q = np.clip(q, eps, 1 - eps)
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))


# ---------------------------------------------------------------- data

def prepare_data(cache: str, seed: int, n_games: int, n_states: int) -> dict:
    path = os.path.join(cache, f'data_seed{seed}_g{n_games}_s{n_states}.npz')
    if os.path.exists(path):
        return dict(np.load(path))
    rng = np.random.default_rng(seed)
    ho_ids = set(read_game_ids(HOLDOUT).tolist())
    qf_ids = read_game_ids(QF)
    pick = rng.permutation(len(qf_ids))
    pick = [i for i in pick if qf_ids[i] not in ho_ids][:2 * n_games]
    which = {int(qf_ids[i]): ('fit' if k < n_games else 'eval') for k, i in enumerate(pick)}
    split = {'fit': [], 'eval': []}
    for gid, data in read_packed_games(QF):
        if gid in which:
            split[which[gid]].append((gid, data))
    out = {}
    for name, entries in split.items():
        X, y, g, _ = materialize_entries(entries)
        sX, sy = swap_teams(X, y)
        X = np.concatenate([X, sX]); y = np.concatenate([y, sy]); g = np.concatenate([g, g])
        keep = rng.choice(len(y), size=min(n_states, len(y)), replace=False)
        keep.sort()
        out[f'{name}_X'], out[f'{name}_y'], out[f'{name}_g'] = X[keep], y[keep], g[keep]
        print(f'  {name}: {len(entries)} games -> {len(keep):,} of {len(y):,} sym-aug states')
    X, y, g, _ = materialize_entries(list(read_packed_games(HOLDOUT)))
    sX, sy = swap_teams(X, y)
    out['tour_X'] = np.concatenate([X, sX]); out['tour_y'] = np.concatenate([y, sy])
    out['tour_g'] = np.concatenate([g, g])
    print(f'  tour: {len(set(g.tolist()))} games -> {len(out["tour_y"]):,} sym-aug states')
    os.makedirs(cache, exist_ok=True)
    np.savez(path, **out)
    return out


# ---------------------------------------------------------------- model views

class Teacher:
    """Teacher logits and leaf assignments on each evaluation set."""

    def __init__(self, data: dict) -> None:
        self.bst = lgb.Booster(model_file=MODEL)
        self.trees = fc.parse_lgb_model(MODEL)
        self.n_trees = len(self.trees)
        self.n_leaves = np.array([len(t.leaf_value) for t in self.trees])
        self.offset = np.concatenate([[0], np.cumsum(self.n_leaves)[:-1]])
        self.leaf_values = np.concatenate([t.leaf_value for t in self.trees])
        self.sets = {}
        for name in ('fit', 'eval', 'tour'):
            X = data[f'{name}_X']
            z = self.bst.predict(X, raw_score=True)
            leaves = self.bst.predict(X, pred_leaf=True).astype(np.int64) + self.offset
            self.sets[name] = dict(X=X, y=data[f'{name}_y'], z=z, leaves=leaves)
            # pred_leaf + gather-sum must reproduce LightGBM's own score
            assert np.allclose(self.leaf_values[leaves].sum(1), z, atol=1e-9)

    def student_logits(self, name: str, leaf_vals: npt.NDArray[np.float64],
                       intercept: float = 0.0) -> npt.NDArray[np.float64]:
        return leaf_vals[self.sets[name]['leaves']].sum(1) + intercept

    def per_tree(self, flat: npt.NDArray) -> list[list]:
        return [list(flat[o:o + n]) for o, n in zip(self.offset, self.n_leaves)]


def leaf_traffic_weight(t: Teacher) -> npt.NDArray[np.float64]:
    """Sum over fit states of p(1-p) per leaf: the 2nd-order KL weight."""
    s = t.sets['fit']
    p = sigmoid(s['z'])
    w = p * (1 - p)
    tot = np.zeros(len(t.leaf_values))
    tot += np.bincount(s['leaves'].ravel(), weights=np.repeat(w, t.n_trees),
                       minlength=len(tot))
    return tot


# ---------------------------------------------------------------- metrics

def evaluate(t: Teacher, forest: fc.Forest, label: str, step: str, params: dict,
             use_refs: bool = True, verify_rows: int = 20000) -> dict:
    blob, st = fc.encode(forest, use_refs=use_refs)
    flat = fc.decode(blob)
    lv = params.pop('_leaf_vals')  # per-leaf values exactly as stored in `forest`
    intercept = forest.intercept
    res = dict(label=label, step=step, **params, **st)
    for name in ('eval', 'tour', 'fit'):
        s = t.sets[name]
        zs = t.student_logits(name, lv, intercept)
        if name != 'fit':
            # check against the decoded bytes on a subsample
            idx = np.linspace(0, len(zs) - 1, min(verify_rows, len(zs))).astype(np.int64)
            zd = flat.predict_raw(s['X'][idx])
            err = float(np.abs(zd - zs[idx]).max())
            assert err < 1e-6, (label, name, err)
        p, q = sigmoid(s['z']), sigmoid(zs)
        kl = bernoulli_kl(p, q)
        dz = np.abs(zs - s['z'])
        res[f'{name}_kl_mean'] = float(kl.mean())
        res[f'{name}_kl_p99'] = float(np.quantile(kl, 0.99))
        res[f'{name}_dlogit_max'] = float(dz.max())
        res[f'{name}_dp_p99'] = float(np.quantile(np.abs(p - q), 0.99))
        if name == 'tour':
            y = s['y'].astype(np.float64)
            qq = np.clip(q, 1e-12, 1 - 1e-12)
            res['tour_logloss'] = float(-np.mean(y * np.log(qq) + (1 - y) * np.log(1 - qq)))
            res['tour_brier'] = float(np.mean((q - y) ** 2))
            res['tour_auc'] = float(roc_auc_score(y, q))
    print(f'  {label:<34} {st["lzma_bytes"]:>8,} B (ac~{st["ac_est_bytes"]:,})  KL(eval)={res["eval_kl_mean"]:.2e}'
          f'  KL(tour)={res["tour_kl_mean"]:.2e}  logloss(tour)={res["tour_logloss"]:.5f}'
          f'  nodes={st["n_unique_nodes"]:,} refs={st["n_refs"]}')
    return res


def forest_from_values(t: Teacher, vals: npt.NDArray[np.float64], mode: int,
                       codes: npt.NDArray[np.int64] | None = None,
                       codebook: npt.NDArray[np.float32] | None = None,
                       intercept: float = 0.0) -> tuple[fc.Forest, npt.NDArray[np.float64]]:
    """Build a forest whose leaves hold `vals` at storage precision.

    Returns the forest and the per-leaf values exactly as stored, with
    constant trees folded into the intercept by build_forest.
    """
    if mode == fc.LEAF_CODE:
        assert codes is not None and codebook is not None
        keys = [int(c) for c in codes]
        stored = codebook[codes].astype(np.float64)
    elif mode == fc.LEAF_F32:
        stored = vals.astype(np.float32).astype(np.float64)
        keys = list(stored)
    else:
        stored = vals.astype(np.float64)
        keys = list(stored)
    f = fc.build_forest(t.trees, t.per_tree(np.array(keys, dtype=object)), mode,
                        codebook, float(np.float32(intercept)), drop_constant_trees=False)
    return f, stored


# ---------------------------------------------------------------- step 2

def kmeans_codebook(vals: npt.NDArray[np.float64], weight: npt.NDArray[np.float64], K: int,
                    seed: int, fixed_zero: bool) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    if fixed_zero:
        nz = vals != 0
        codes = np.zeros(len(vals), np.int64)
        c_nz, cb_nz = kmeans_codebook(vals[nz], weight[nz], K - 1, seed, False)
        codes[nz] = c_nz + 1
        return codes, np.concatenate([[0.0], cb_nz])
    uniq = np.unique(vals)
    if len(uniq) <= K:
        return np.searchsorted(uniq, vals), uniq
    km = KMeans(n_clusters=K, n_init=4, random_state=seed)
    km.fit(vals.reshape(-1, 1), sample_weight=weight + 1e-9)
    cb = km.cluster_centers_.ravel()
    order = np.argsort(cb)
    rank = np.empty(K, np.int64); rank[order] = np.arange(K)
    return rank[km.labels_], cb[order]


def refit_codebook(t: Teacher, codes: npt.NDArray[np.int64], codebook: npt.NDArray[np.float64],
                   fixed_zero: bool) -> tuple[npt.NDArray[np.float64], float]:
    """Weighted LS for the K codebook values (+ intercept) against teacher logits.

    Weight p(1-p) makes the squared logit error a 2nd-order KL approximation.
    """
    s = t.sets['fit']
    K = len(codebook)
    p = sigmoid(s['z'])
    w = p * (1 - p)
    G = np.zeros((K + 1, K + 1)); rhs = np.zeros(K + 1)
    for lo in range(0, len(w), 100_000):  # chunked normal equations: bounded memory
        hit = codes[s['leaves'][lo:lo + 100_000]]  # (chunk, trees)
        n = len(hit)
        A = np.zeros((n, K + 1))
        rows = np.arange(n)
        for j in range(hit.shape[1]):
            A[rows, hit[:, j]] += 1.0  # one index per row per tree: no duplicates
        A[:, K] = 1.0
        Aw = A * w[lo:lo + n, None]
        G += Aw.T @ A
        rhs += Aw.T @ s['z'][lo:lo + n]
    if fixed_zero:  # code 0 is pinned to 0.0
        G = G[1:, 1:]; rhs = rhs[1:]
    sol, *_ = np.linalg.lstsq(G, rhs, rcond=None)
    cb = np.concatenate([[0.0], sol[:-1]]) if fixed_zero else sol[:-1]
    return cb, float(sol[-1])


def quantize(t: Teacher, vals: npt.NDArray[np.float64], weight: npt.NDArray[np.float64], K: int,
             seed: int, refit: bool, base_intercept: float = 0.0) -> tuple[fc.Forest, npt.NDArray[np.float64]]:
    fixed_zero = bool(np.mean(vals == 0) > 0.01)
    codes, cb = kmeans_codebook(vals, weight, K, seed, fixed_zero)
    intercept = base_intercept
    if refit:
        cb, b = refit_codebook(t, codes, cb, fixed_zero)
        intercept = b
    cb32 = cb.astype(np.float32)
    return forest_from_values(t, vals, fc.LEAF_CODE, codes, cb32, intercept)


# ---------------------------------------------------------------- step 3

def leaf_design(t: Teacher, name: str) -> tuple[sp.csr_matrix, npt.NDArray[np.float64]]:
    s = t.sets[name]
    n = len(s['z'])
    p = sigmoid(s['z'])
    sw = np.sqrt(p * (1 - p))
    X = sp.csr_matrix((np.repeat(sw, t.n_trees), s['leaves'].ravel(),
                       np.arange(n + 1) * t.n_trees), shape=(n, len(t.leaf_values)))
    return X, s['z'] * sw


def lasso_path(t: Teacher, alphas: list[float]) -> list[tuple[float, npt.NDArray[np.float64], float]]:
    X, y = leaf_design(t, 'fit')
    model = Lasso(alpha=alphas[0], fit_intercept=False, warm_start=True,
                  max_iter=2000, tol=1e-6, selection='cyclic')
    model.coef_ = t.leaf_values.copy()  # warm start from the teacher itself
    out = []
    for a in sorted(alphas, reverse=True):
        t0 = time.time()
        model.set_params(alpha=a)
        model.fit(X, y)
        beta = model.coef_.copy()
        print(f'  lasso alpha={a:.1e}: {np.count_nonzero(beta):,} nonzero leaves'
              f' ({time.time() - t0:.0f}s, {model.n_iter_} iters)')
        out.append((a, beta, 0.0))
    return out


def relaxed_refit(t: Teacher, beta: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Relaxed lasso: keep the lasso's support, refit those leaves without L1.

    The design is rank-deficient (each tree's indicators sum to 1), so LSQR
    started from the lasso solution picks the nearby least-squares solution.
    """
    X, y = leaf_design(t, 'fit')
    sup = np.flatnonzero(beta)
    Xs = X[:, sup]
    x0 = beta[sup]
    r = lsqr(Xs, y - Xs @ x0, damp=1e-4, atol=1e-10, btol=1e-10, iter_lim=2000)
    out = np.zeros_like(beta)
    out[sup] = x0 + r[0]
    return out


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-games', type=int, default=6000)
    ap.add_argument('--n-states', type=int, default=1_000_000)
    ap.add_argument('--cache', default=os.environ.get('KQ_COMPRESSION_CACHE', '/tmp/kq_compression_cache'))
    ap.add_argument('--out', default=None)
    ap.add_argument('--steps', default='1,2,3')
    ap.add_argument('--alphas', default='3e-6,1e-5,3e-5,1e-4,3e-4')
    ap.add_argument('--codebooks', default='4,8,16,32,64,128,256')
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    steps = set(args.steps.split(','))
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   f'results_seed{args.seed}.json')

    print('Preparing data...')
    data = prepare_data(args.cache, args.seed, args.n_games, args.n_states)
    t = Teacher(data)
    del data
    w = leaf_traffic_weight(t)
    results: list[dict] = []
    tour = t.sets['tour']
    q = sigmoid(tour['z']); y = tour['y'].astype(np.float64)
    teacher_ref = dict(
        mdl_text_bytes=os.path.getsize(MODEL),
        tour_logloss=float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))),
        tour_brier=float(np.mean((q - y) ** 2)), tour_auc=float(roc_auc_score(y, q)),
        n_fit=int(len(t.sets['fit']['z'])), n_eval=int(len(t.sets['eval']['z'])),
        n_tour=int(len(tour['z'])))
    print(f'Teacher: {teacher_ref}')

    def run(label, step, forest, stored, use_refs=True, **params):
        params['_leaf_vals'] = stored
        results.append(evaluate(t, forest, label, step, params, use_refs=use_refs))

    if '1' in steps:
        print('Step 1: lossless / near-lossless re-encoding')
        for mode, mname in [(fc.LEAF_F64, 'f64'), (fc.LEAF_F32, 'f32')]:
            f, stored = forest_from_values(t, t.leaf_values, mode)
            run(f'1 tree {mname} leaves', '1', f, stored, use_refs=False, leaf_bits=64 if mode == 0 else 32)
            run(f'1 dag {mname} leaves', '1', f, stored, use_refs=True, leaf_bits=64 if mode == 0 else 32)

    if '2' in steps:
        print('Step 2: leaf codebook')
        for K in [int(k) for k in args.codebooks.split(',')]:
            for refit in (False, True):
                f, stored = quantize(t, t.leaf_values, w, K, args.seed, refit)
                run(f'2 K={K}{" +refit" if refit else ""}', '2', f, stored, K=K, refit=refit)

    if '3' in steps:
        print('Step 3: L1 global leaf refit')
        for a, beta, _ in lasso_path(t, [float(x) for x in args.alphas.split(',')]):
            nnz = int(np.count_nonzero(beta))
            f, stored = forest_from_values(t, beta, fc.LEAF_F32)
            run(f'3 lasso a={a:.0e} f32', '3', f, stored, alpha=a, nnz_leaves=nnz)
            rb = relaxed_refit(t, beta)
            f, stored = forest_from_values(t, rb, fc.LEAF_F32)
            run(f'3 relaxed a={a:.0e} f32', '3r', f, stored, alpha=a, nnz_leaves=nnz)
            for K in (16, 32, 64):
                f, stored = quantize(t, rb, w, K, args.seed, refit=True)
                run(f'3 relaxed a={a:.0e} K={K} +refit', '3r+2', f, stored, alpha=a, K=K, nnz_leaves=nnz)

    with open(out, 'w') as fh:
        json.dump(dict(args=vars(args), teacher=teacher_ref, results=results), fh, indent=1)
    print(f'Wrote {out}')


if __name__ == '__main__':
    main()

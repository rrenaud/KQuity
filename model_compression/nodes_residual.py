#!/usr/bin/env python3
"""Step 5b: hierarchical (subtree) group lasso over node deltas + residual GBDT.

Reparametrize each teacher tree by node deltas: every non-root node n has a
coefficient delta_n, and a state's contribution from a tree is the sum of the
deltas on its root-to-leaf path. All roots fold into one global intercept b0.
Leaf values are then x = P @ delta (P: leaf-by-node path matrix).

Penalty: tree-structured group lasso (Jenatton et al. 2011). For every split
node s the group G_s holds all non-root nodes strictly below s; penalty
lam * sum_s ||delta[G_s]||_2. Groups are nested, so the zero pattern is a
union of subtrees: zeroing G_s collapses split s into a leaf. The prox is
exact: group soft-thresholding applied from the deepest groups up.

Loss: second-order KL, 0.5 * mean_i p_i(1-p_i) (z_i - zhat_i)^2 over ALL fit
states. Every fit state hits exactly one leaf per tree, so the loss is a
quadratic in the 10,001 leaf values (+ intercept) with Gram matrix
G = A^T W A / n and h = A^T W z / n (A: leaf indicators). G is built once
(chunked sparse products) and every solver iteration is one dense 10k x 10k
matvec, independent of the number of rows. Solver: FISTA with gradient
restart; convergence is logged as the gradient-mapping norm and objective.

After the solve, a relaxed refit solves the unpenalized least squares on the
surviving (pruned) leaves exactly (dense Cholesky on M^T G M, tiny ridge
toward the lasso values). A small residual GBDT (cross_entropy, label =
teacher probability, init_score = linear-part logit) is then boosted on the
fit set. Everything is encoded as one forest_codec forest (linear trees with
derived leaf values + residual trees), optionally with a shared leaf
codebook (k-means + LS refit over the combined leaves), decoded and checked.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time

import numpy as np
import numpy.typing as npt
import scipy.linalg as sla
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import lightgbm as lgb  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from model_compression import forest_codec as fc  # noqa: E402
from model_compression import harness as H  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CACHE = '/tmp/claude-0/s/487055421255/scratchpad/cache'


# ---------------------------------------------------------------- node structure

class NodeTree:
    """Unified node indexing over all teacher trees.

    Tree t, internal node i -> base[t] + i; leaf j -> base[t] + n_int[t] + j.
    """

    def __init__(self, trees: list[fc.LgbTree], leaf_offset: npt.NDArray[np.int64]) -> None:
        par, depth, is_leaf, tree_of, leaf_gid = [], [], [], [], []
        self.base = []
        left_u, right_u = [], []  # per unified internal node: children (unified)
        int_ids = []
        u0 = 0
        for t, tr in enumerate(trees):
            ni, nl = len(tr.split_feature), len(tr.leaf_value)
            self.base.append(u0)
            p = np.full(ni + nl, -1, np.int64)
            d = np.zeros(ni + nl, np.int64)
            uid = lambda c: u0 + (int(c) if c >= 0 else ni + ~int(c))  # noqa: E731
            for i in range(ni):  # LightGBM numbers children after parents
                for c in (tr.left[i], tr.right[i]):
                    p[uid(c) - u0] = u0 + i
                left_u.append(uid(tr.left[i])); right_u.append(uid(tr.right[i]))
                int_ids.append(u0 + i)
            order = [0]
            while order:  # BFS depths
                i = order.pop()
                for c in (tr.left[i], tr.right[i]):
                    d[uid(c) - u0] = d[i] + 1
                    if c >= 0:
                        order.append(int(c))
            par.append(p); depth.append(d)
            is_leaf.append(np.r_[np.zeros(ni, bool), np.ones(nl, bool)])
            tree_of.append(np.full(ni + nl, t))
            lg = np.full(ni + nl, -1, np.int64); lg[ni:] = leaf_offset[t] + np.arange(nl)
            leaf_gid.append(lg)
            u0 += ni + nl
        self.n = u0
        self.par = np.concatenate(par); self.depth = np.concatenate(depth)
        self.is_leaf = np.concatenate(is_leaf); self.tree_of = np.concatenate(tree_of)
        self.leaf_gid = np.concatenate(leaf_gid)
        self.is_root = self.par < 0
        self.int_ids = np.array(int_ids, np.int64)
        self.left = np.full(self.n, -1, np.int64); self.right = np.full(self.n, -1, np.int64)
        self.left[self.int_ids] = left_u; self.right[self.int_ids] = right_u
        # internal nodes grouped by depth, deepest first
        dmax = int(self.depth[self.int_ids].max())
        self.levels = [self.int_ids[self.depth[self.int_ids] == d] for d in range(dmax, -1, -1)]
        # leaf-by-node path matrix (non-root nodes only)
        leaves_u = np.flatnonzero(self.is_leaf)
        rows, cols = [], []
        for u in leaves_u:
            g = self.leaf_gid[u]
            v = u
            while self.par[v] >= 0:
                rows.append(g); cols.append(v); v = self.par[v]
        n_leaf = int(self.is_leaf.sum())
        self.P = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_leaf, self.n))
        self.PT = self.P.T.tocsr()
        self.n_leaf = n_leaf
        self.leaves_u = leaves_u

    # ---- group quantities (group G_s = non-root nodes strictly below split s)
    def group_sq(self, v: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        S = np.zeros(self.n)
        for lev in self.levels:
            l, r = self.left[lev], self.right[lev]
            S[lev] = v[l] ** 2 + S[l] + v[r] ** 2 + S[r]
        return S

    def penalty(self, v: npt.NDArray[np.float64]) -> float:
        return float(np.sqrt(self.group_sq(v)[self.int_ids]).sum())

    def prox(self, v: npt.NDArray[np.float64], tau: float) -> npt.NDArray[np.float64]:
        """Exact prox of tau * sum_s ||v[G_s]||: group shrinkage from deepest group up."""
        S = np.zeros(self.n)
        alpha = np.ones(self.n)
        for lev in self.levels:
            l, r = self.left[lev], self.right[lev]
            n2 = v[l] ** 2 + S[l] + v[r] ** 2 + S[r]
            nrm = np.sqrt(n2)
            a = np.where(nrm > tau, 1.0 - tau / np.maximum(nrm, 1e-300), 0.0)
            alpha[lev] = a
            S[lev] = a * a * n2
        cum = np.ones(self.n)  # product of alpha over the node and its ancestors (internal)
        for lev in self.levels[::-1]:
            p = self.par[lev]
            cum[lev] = alpha[lev] * np.where(p >= 0, cum[np.maximum(p, 0)], 1.0)
        out = v.copy()
        nr = ~self.is_root
        out[nr] = v[nr] * cum[self.par[nr]]
        out[self.is_root] = 0.0
        return out

    def kept_splits(self, v: npt.NDArray[np.float64]) -> npt.NDArray[np.bool_]:
        """Per unified node: True for split nodes whose group is nonzero."""
        S = self.group_sq(v)
        k = np.zeros(self.n, bool)
        k[self.int_ids] = S[self.int_ids] > 0
        return k

    def leaf_to_pruned(self, kept: npt.NDArray[np.bool_]) -> npt.NDArray[np.int64]:
        """For each global leaf id: unified id of the node it collapses into.

        A leaf maps to its highest ancestor whose split was collapsed (or to itself).
        Because the support is ancestor-closed, it suffices to walk up while the
        parent is collapsed.
        """
        rep = np.empty(self.n_leaf, np.int64)
        rep[self.leaf_gid[self.leaves_u]] = self.leaves_u
        cur = rep.copy()
        while True:
            p = self.par[cur]
            move = (p >= 0) & ~kept[np.maximum(p, 0)]
            if not move.any():
                return cur
            cur = np.where(move, p, cur)


# ---------------------------------------------------------------- quadratic

def build_gram(leaves: npt.NDArray, z: npt.NDArray[np.float64], n_leaf: int,
               chunk: int = 125_000) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], float]:
    """G = A^T W A / n, h = A^T W z / n, c = z^T W z / (2n); A = [leaf indicators, 1]."""
    n, T = leaves.shape
    p = H.sigmoid(z); w = p * (1 - p)
    D = n_leaf + 1
    G = np.zeros((D, D)); h = np.zeros(D)
    for lo in range(0, n, chunk):
        hi = min(n, lo + chunk); m = hi - lo
        cols = np.concatenate([leaves[lo:hi], np.full((m, 1), n_leaf)], 1).ravel()
        A = sp.csr_matrix((np.repeat(np.sqrt(w[lo:hi]), T + 1), cols,
                           np.arange(m + 1) * (T + 1)), shape=(m, D))
        G += (A.T @ A).toarray()
        h += A.T @ (np.sqrt(w[lo:hi]) * z[lo:hi])
        del A
    return G / n, h / n, float(np.sum(w * z * z) / (2 * n))


class Quad:
    """f(delta, b0) = 0.5 X^T G X - h^T X + c with X = [P delta; b0]."""

    def __init__(self, nt: NodeTree, G, h, c) -> None:
        self.nt, self.G, self.h, self.c = nt, G, h, c
        self.G32 = G.astype(np.float32)  # iterations only (memory-bound matvec)

    def X(self, d, b):
        return np.r_[self.nt.P @ d, b]

    def f_grad(self, d, b):
        X = self.X(d, b)
        GX = (self.G32 @ X.astype(np.float32)).astype(np.float64)
        r = GX - self.h
        f = 0.5 * X @ GX - self.h @ X + self.c
        gd = self.nt.PT @ r[:-1]
        gd[self.nt.is_root] = 0.0
        return f, gd, r[-1]

    def lipschitz(self, iters: int = 60) -> float:
        rng = np.random.default_rng(0)
        d = rng.standard_normal(self.nt.n); d[self.nt.is_root] = 0; b = 1.0
        lam = 1.0
        for _ in range(iters):
            nrm = np.sqrt(d @ d + b * b); d /= nrm; b /= nrm
            X = self.X(d, b); r = self.G @ X
            gd = self.nt.PT @ r[:-1]; gd[self.nt.is_root] = 0.0
            lam = float(np.sqrt(gd @ gd + r[-1] ** 2))
            d, b = gd, r[-1]
        return lam * 1.02


def fista(q: Quad, lam: float, d0, b0, L: float, max_iter: int, tol: float,
          log_every: int = 10, rtol: float = 2e-6) -> tuple[npt.NDArray[np.float64], float, list[dict]]:
    """FISTA + gradient-based adaptive restart (O'Donoghue & Candes 2015).

    Logs objective (loss + lam * penalty) and the gradient-mapping norm
    L * ||x_{k+1} - y_k|| (zero exactly at a minimizer; the prox-gradient
    analogue of the KKT residual).
    """
    nt = q.nt
    x, xb = d0.copy(), float(b0)
    y, yb = x.copy(), xb
    tk = 1.0
    hist = []
    t0 = time.time()
    for k in range(1, max_iter + 1):
        f, gd, gb = q.f_grad(y, yb)
        xn = nt.prox(y - gd / L, lam / L)
        xbn = yb - gb / L
        gm = L * np.sqrt(np.sum((xn - y) ** 2) + (xbn - yb) ** 2)
        # restart if momentum points uphill
        if np.dot(y - xn, xn - x) + (yb - xbn) * (xbn - xb) > 0:
            tk = 1.0
        tn = 0.5 * (1 + np.sqrt(1 + 4 * tk * tk))
        beta = (tk - 1) / tn
        y = xn + beta * (xn - x); yb = xbn + beta * (xbn - xb)
        x, xb, tk = xn, xbn, tn
        if k % log_every == 0 or k == 1:
            fx = q.f_grad(x, xb)[0]
            pen = nt.penalty(x)
            hist.append(dict(it=k, loss=float(fx), pen=float(pen), obj=float(fx + lam * pen),
                             grad_map=float(gm), t=round(time.time() - t0, 1)))
        if k % 50 == 0 and len(hist) >= 6 and \
                abs(hist[-6]['obj'] - hist[-1]['obj']) < rtol * abs(hist[-1]['obj']):
            break
        if gm < tol:
            fx = q.f_grad(x, xb)[0]; pen = nt.penalty(x)
            hist.append(dict(it=k, loss=float(fx), pen=float(pen), obj=float(fx + lam * pen),
                             grad_map=float(gm), t=round(time.time() - t0, 1)))
            break
    return x, xb, hist


def teacher_deltas(nt: NodeTree, leaf_values, leaf_w) -> tuple[npt.NDArray[np.float64], float]:
    """Exact node-delta representation of the teacher (node value = weighted mean of its leaves)."""
    val = np.zeros(nt.n); wt = np.zeros(nt.n)
    lu = nt.leaves_u
    wt[lu] = leaf_w[nt.leaf_gid[lu]] + 1e-12
    val[lu] = leaf_values[nt.leaf_gid[lu]] * wt[lu]
    for lev in nt.levels:  # deepest first: accumulate weighted sums
        l, r = nt.left[lev], nt.right[lev]
        val[lev] = val[l] + val[r]; wt[lev] = wt[l] + wt[r]
    mean = val / wt
    d = np.zeros(nt.n)
    nr = ~nt.is_root
    d[nr] = mean[nr] - mean[nt.par[nr]]
    return d, float(mean[nt.is_root].sum())


def relaxed_refit(q: Quad, d: npt.NDArray[np.float64], b: float,
                  ridge: float = 1e-7) -> tuple[npt.NDArray[np.float64], float, int]:
    """Exact LS on the pruned leaves; tiny ridge pulls rarely-visited leaves to the lasso value."""
    nt = q.nt
    kept = nt.kept_splits(d)
    rep = nt.leaf_to_pruned(kept)  # per global leaf
    uniq, m_of_leaf = np.unique(rep, return_inverse=True)
    m = len(uniq)
    x_lasso = nt.P @ d
    prior = np.bincount(m_of_leaf, weights=x_lasso, minlength=m) / np.bincount(m_of_leaf, minlength=m)
    M = sp.csr_matrix((np.ones(nt.n_leaf + 1), (np.r_[np.arange(nt.n_leaf), nt.n_leaf],
                                                np.r_[m_of_leaf, m])), shape=(nt.n_leaf + 1, m + 1))
    MT = M.T.tocsr()
    Gm = (MT @ (MT @ q.G).T).T  # M^T G M (G symmetric)
    Gm = np.ascontiguousarray(Gm)
    hm = MT @ q.h
    Gm[np.arange(m), np.arange(m)] += ridge
    hm[:m] += ridge * prior
    Gm[m, m] += 1e-12
    sol = sla.solve(Gm, hm, assume_a='pos')
    x = sol[:m][m_of_leaf]
    return x, float(sol[m]), int((kept[nt.int_ids]).sum())


def quad_loss(q: Quad, x: npt.NDArray[np.float64], b: float) -> float:
    X = np.r_[x, b]
    return float(0.5 * X @ (q.G @ X) - q.h @ X + q.c)


# ---------------------------------------------------------------- residual GBDT

def train_residual(X, label, init, num_leaves: int, n_trees: int, lr: float, seed: int,
                   forced_bins: str | None) -> lgb.Booster:
    params = dict(objective='cross_entropy', num_leaves=num_leaves, learning_rate=lr,
                  min_data_in_leaf=200, num_threads=2, use_missing=False, zero_as_missing=False,
                  verbose=-1, seed=seed, deterministic=True, force_row_wise=True,
                  feature_pre_filter=False)
    if forced_bins:
        params['forcedbins_filename'] = forced_bins
    ds = lgb.Dataset(X, label=label, init_score=init, params=params, free_raw_data=True)
    return lgb.train(params, ds, num_boost_round=n_trees)


def parse_booster(bst: lgb.Booster, k: int) -> tuple[list[fc.LgbTree], float]:
    """First k trees as LgbTree; single-leaf trees are returned as a constant."""
    txt = bst.model_to_string(num_iteration=k)
    txt = txt.replace('objective=cross_entropy', 'objective=binary sigmoid:1')
    # single-leaf trees have no split arrays; pull them out first
    const = 0.0
    blocks = txt.split('\nTree=')
    head, tails = blocks[0], blocks[1:]
    keep = []
    for b in tails:
        if '\nnum_leaves=1\n' in b:
            lv = [ln for ln in b.split('\n') if ln.startswith('leaf_value=')][0]
            const += float(lv.split('=')[1])
            keep.append(None)
        else:
            keep.append(b)
    with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as fh:
        fh.write(head + ''.join('\nTree=' + b for b in keep if b is not None))
        path = fh.name
    try:
        trees = fc.parse_lgb_model(path)
    finally:
        os.unlink(path)
    assert len(trees) == sum(b is not None for b in keep)
    return trees, const


def write_forced_bins(teacher: list[fc.LgbTree], n_feat: int, path: str) -> list[int]:
    """Forced bin upper bounds = the teacher's own thresholds (so the split table is shared)."""
    by = {}
    for tr in teacher:
        for f, t in zip(tr.split_feature, tr.threshold):
            by.setdefault(int(f), set()).add(float(t))
    spec = [dict(feature=f, bin_upper_bound=sorted(v)) for f, v in sorted(by.items())]
    with open(path, 'w') as fh:
        json.dump(spec, fh)
    return [len(by.get(f, ())) + 1 if f in by else 255 for f in range(n_feat)]


# ---------------------------------------------------------------- combined student

class Student:
    """Linear part (teacher structure, derived leaf values) + residual trees."""

    def __init__(self, t: H.Teacher, lin_vals: npt.NDArray[np.float64], b0: float,
                 res_trees: list[fc.LgbTree], res_const: float, res_leaves: dict) -> None:
        self.t = t
        self.trees = list(t.trees) + res_trees
        self.vals = np.concatenate([lin_vals] + [tr.leaf_value for tr in res_trees])
        self.intercept = b0 + res_const
        n_lin = len(lin_vals)
        nl = [len(tr.leaf_value) for tr in res_trees]
        self.n_leaves = np.r_[t.n_leaves, nl].astype(np.int64)
        self.offset = np.concatenate([[0], np.cumsum(self.n_leaves)[:-1]])
        self.res_off = self.offset[t.n_trees:]
        self.idx = {}
        for name in ('fit', 'eval', 'tour'):
            L = t.sets[name]['leaves']
            if res_trees:
                R = res_leaves[name][:, :len(res_trees)] + self.res_off[None, :]
                L = np.concatenate([L, R.astype(L.dtype)], 1)
            self.idx[name] = L
        assert n_lin == t.offset[-1] + t.n_leaves[-1]

    def traffic(self) -> npt.NDArray[np.float64]:
        z = self.t.sets['fit']['z']; p = H.sigmoid(z); w = p * (1 - p)
        L = self.idx['fit']
        return np.bincount(L.ravel(), weights=np.repeat(w, L.shape[1]), minlength=len(self.vals))

    def build(self, mode: int, vals=None, codes=None, codebook=None, intercept=None):
        """Forest + stored per-leaf values + effective intercept, folding constant trees."""
        vals = self.vals if vals is None else vals
        intercept = self.intercept if intercept is None else intercept
        if mode == fc.LEAF_CODE:
            keys = [int(c) for c in codes]
            stored = codebook[codes].astype(np.float64)
        else:
            stored = vals.astype(np.float32).astype(np.float64)
            keys = list(stored)
        per_tree = [keys[o:o + n] for o, n in zip(self.offset, self.n_leaves)]
        f = fc.build_forest(self.trees, per_tree, mode, codebook, 0.0, drop_constant_trees=False)
        # fold constant trees into the intercept, mirroring build_forest's own folding
        keep, const_trees, icpt = [], [], float(intercept)
        for ti, r in enumerate(f.roots):
            n = f.nodes[r]
            if n[0] == 'L':
                icpt += f.leaf_value(n[1]); const_trees.append(ti)
            else:
                keep.append(r)
        f.roots = keep
        f.intercept = float(np.float32(icpt))
        compact_forest(f)
        stored = stored.copy()
        for ti in const_trees:  # their value now lives in the intercept
            stored[self.offset[ti]:self.offset[ti] + self.n_leaves[ti]] = 0.0
        return f, stored

    def logits(self, name: str, stored, intercept: float) -> npt.NDArray[np.float64]:
        return stored[self.idx[name]].sum(1) + intercept


def compact_forest(f: fc.Forest) -> None:
    """Drop unreachable nodes and split-table entries (collapsed splits must not cost table bytes)."""
    seen = set()
    stack = list(f.roots)
    while stack:
        i = stack.pop()
        if i in seen:
            continue
        seen.add(i)
        n = f.nodes[i]
        if n[0] == 'S':
            stack += [n[2], n[3]]
    order = sorted(seen)  # original order keeps children before parents
    nmap = {o: k for k, o in enumerate(order)}
    used = sorted({f.nodes[i][1] for i in order if f.nodes[i][0] == 'S'})
    smap = {o: k for k, o in enumerate(used)}
    nodes = []
    for i in order:
        n = f.nodes[i]
        nodes.append(n if n[0] == 'L' else ('S', smap[n[1]], nmap[n[2]], nmap[n[3]]))
    f.splits = [f.splits[o] for o in used]
    f.nodes = nodes
    f.roots = [nmap[r] for r in f.roots]


def kmeans_codes(vals, weight, K, seed):
    return H.kmeans_codebook(vals, weight, K, seed, fixed_zero=False)


def refit_codebook(st: Student, codes, K) -> tuple[npt.NDArray[np.float64], float]:
    s = st.t.sets['fit']
    p = H.sigmoid(s['z']); w = p * (1 - p)
    G = np.zeros((K + 1, K + 1)); rhs = np.zeros(K + 1)
    L = st.idx['fit']
    for lo in range(0, len(w), 100_000):
        hit = codes[L[lo:lo + 100_000]]
        n = len(hit)
        rows = np.repeat(np.arange(n), hit.shape[1])
        A = sp.csr_matrix((np.ones(hit.size), (rows, hit.ravel())), shape=(n, K)).toarray()
        A = np.concatenate([A, np.ones((n, 1))], 1)
        Aw = A * w[lo:lo + n, None]
        G += Aw.T @ A
        rhs += Aw.T @ s['z'][lo:lo + n]
    sol, *_ = np.linalg.lstsq(G, rhs, rcond=None)
    return sol[:-1], float(sol[-1])


# ---------------------------------------------------------------- evaluation

def evaluate(st: Student, forest: fc.Forest, stored, label: str, step: str, params: dict,
             verify_rows: int = 20000) -> dict:
    blob, stats = fc.encode(forest, use_refs=True)
    flat = fc.decode(blob)
    icpt = forest.intercept
    res = dict(label=label, step=step, **params, **stats)
    for name in ('eval', 'tour', 'fit'):
        s = st.t.sets[name]
        zs = st.logits(name, stored, icpt)
        if name != 'fit':
            idx = np.linspace(0, len(zs) - 1, min(verify_rows, len(zs))).astype(np.int64)
            zd = flat.predict_raw(s['X'][idx])
            err = float(np.abs(zd - zs[idx]).max())
            assert err < 1e-6, (label, name, err)
            res[f'{name}_verify_maxerr'] = err
        p, q = H.sigmoid(s['z']), H.sigmoid(zs)
        kl = H.bernoulli_kl(p, q)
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
    print(f'  {label:<44} {stats["lzma_bytes"]:>7,} B (ac~{stats["ac_est_bytes"]:,})'
          f'  KL eval={res["eval_kl_mean"]:.2e} fit={res["fit_kl_mean"]:.2e}'
          f' tour={res["tour_kl_mean"]:.2e}  dp99={res["eval_dp_p99"]:.4f}'
          f'  ll={res["tour_logloss"]:.5f}  splits={stats["n_splits_emitted"]:,}'
          f' tbl={stats["n_splits_table"]}', flush=True)
    return res


def run_variants(st: Student, step: str, base_label: str, params: dict, codebooks: list[int],
                 seed: int, results: list[dict], f32: bool = True) -> None:
    if f32:
        f, stored = st.build(fc.LEAF_F32)
        results.append(evaluate(st, f, stored, f'{base_label} f32', step, dict(params, K=0)))
    if not codebooks:
        return
    w = st.traffic()
    for K in codebooks:
        codes, cb = kmeans_codes(st.vals, w, K, seed)
        Keff = len(cb)
        cb, b = refit_codebook(st, codes, Keff)
        cb32 = cb.astype(np.float32)
        f, stored = st.build(fc.LEAF_CODE, codes=codes, codebook=cb32, intercept=b)
        results.append(evaluate(st, f, stored, f'{base_label} K={K} +refit', step + '+2',
                                dict(params, K=K)))


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--cache', default=DEFAULT_CACHE)
    ap.add_argument('--out', default=None)
    ap.add_argument('--lams', default='3e-7,1e-6,3e-6,1e-5,3e-5,1e-4')
    ap.add_argument('--resid-lams', default=None, help='subset of lams that get the residual grid')
    ap.add_argument('--codebooks', default='16,32,64,256')
    ap.add_argument('--resid-codebooks', default='16,32,64')  # total K; K//4 codes go to the residual
    ap.add_argument('--resid-trees', default='5,10,20,40')
    ap.add_argument('--resid-leaves', default='7,15,31')
    ap.add_argument('--resid-lr', type=float, default=0.2)
    ap.add_argument('--no-forced-bins', action='store_true')
    ap.add_argument('--max-iter', type=int, default=3000)
    ap.add_argument('--tol', type=float, default=1e-9)
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    out = args.out or os.path.join(HERE, f'results_nodes_seed{args.seed}.json')
    lams = sorted(float(x) for x in args.lams.split(','))
    resid_lams = (sorted(float(x) for x in args.resid_lams.split(','))
                  if args.resid_lams else lams)
    T0 = time.time()

    data = H.prepare_data(args.cache, args.seed, 6000, 1_000_000)
    t = H.Teacher(data)
    del data
    for s in t.sets.values():
        s['leaves'] = s['leaves'].astype(np.int32)
    tour = t.sets['tour']
    q_ = H.sigmoid(tour['z']); y = tour['y'].astype(np.float64)
    teacher_ref = dict(tour_logloss=float(-np.mean(y * np.log(q_) + (1 - y) * np.log(1 - q_))),
                       tour_brier=float(np.mean((q_ - y) ** 2)), tour_auc=float(roc_auc_score(y, q_)))
    print(f'Teacher: {teacher_ref}  ({time.time() - T0:.0f}s)')

    nt = NodeTree(t.trees, t.offset)
    print(f'Nodes: {nt.n:,} ({len(nt.int_ids):,} splits), max depth {nt.depth.max()}, '
          f'P nnz {nt.P.nnz:,}')
    t1 = time.time()
    G, h, c = build_gram(t.sets['fit']['leaves'], t.sets['fit']['z'], nt.n_leaf)
    q = Quad(nt, G, h, c)
    print(f'Gram built in {time.time() - t1:.0f}s')
    L = q.lipschitz()
    w_leaf = H.leaf_traffic_weight(t)
    d0, b0 = teacher_deltas(nt, t.leaf_values, w_leaf)
    # per leaf: P d0 = leaf - (its tree's root mean); summed over trees the roots give b0
    zq = (nt.P @ d0)[t.sets['tour']['leaves'][:5000]].sum(1) + b0
    assert np.allclose(zq, t.sets['tour']['z'][:5000], atol=1e-8)
    print(f'L = {L:.4g}; teacher loss on quadratic = {quad_loss(q, t.leaf_values, 0.0):.3e}')

    forced = None
    if not args.no_forced_bins:
        forced = os.path.join(tempfile.gettempdir(), f'kq_forced_bins_{os.getpid()}.json')
        write_forced_bins(t.trees, t.sets['fit']['X'].shape[1], forced)

    results: list[dict] = []
    convergence: list[dict] = []
    codebooks = [int(k) for k in args.codebooks.split(',') if k]
    rcodebooks = [int(k) for k in args.resid_codebooks.split(',') if k]
    rtrees = [int(k) for k in args.resid_trees.split(',') if k]
    rleaves = [int(k) for k in args.resid_leaves.split(',') if k]
    fitX = t.sets['fit']['X']
    label_p = H.sigmoid(t.sets['fit']['z'])
    d, b = d0, b0
    for lam in lams:  # small -> large: warm start along the path
        t1 = time.time()
        d, b, hist = fista(q, lam, d, b, L, args.max_iter, args.tol)
        last = hist[-1]
        n_kept = int(nt.kept_splits(d)[nt.int_ids].sum())
        print(f'lam={lam:.0e}: {last["it"]} its, {time.time() - t1:.0f}s, loss={last["loss"]:.3e}, '
              f'obj={last["obj"]:.5e}, grad_map={last["grad_map"]:.2e}, kept splits {n_kept:,}')
        convergence.append(dict(lam=lam, L=L, history=hist, n_kept_splits=n_kept))
        x_l = nt.P @ d
        x_r, b_r, n_kept = relaxed_refit(q, d, b)
        print(f'  relaxed: quad loss {quad_loss(q, x_r, b_r):.3e} (lasso {quad_loss(q, x_l, b):.3e})')
        params = dict(lam=lam, n_kept_splits=n_kept, resid_trees=0, resid_leaves=0)
        # lasso (shrunk) solution, f32 only, for reference
        st = Student(t, x_l, b, [], 0.0, {})
        f, stored = st.build(fc.LEAF_F32)
        results.append(evaluate(st, f, stored, f'5b lasso lam={lam:.0e} f32', '5b-lasso', dict(params, K=0)))
        st = Student(t, x_r, b_r, [], 0.0, {})
        run_variants(st, '5b-nodes', f'5b nodes lam={lam:.0e}', params, codebooks, args.seed, results)
        if lam in resid_lams and rtrees:
            # Residual on top of the *quantized* linear part: the linear leaves get K - Kr
            # codes (k-means + LS refit), the GBDT is boosted from those logits, its leaves get
            # Kr codes of their own, then all K code values are refit jointly.
            st_lin = Student(t, x_r, b_r, [], 0.0, {})
            w_lin = st_lin.traffic()
            for K in rcodebooks:
                Kr = max(2, K // 4)
                codes_l, cb_l = kmeans_codes(x_r, w_lin, K - Kr, args.seed)
                cb_l, b_l = refit_codebook(st_lin, codes_l, len(cb_l))
                xq = cb_l.astype(np.float32).astype(np.float64)[codes_l]
                init = st_lin.logits('fit', xq, b_l)
                for nl in rleaves:
                    t2 = time.time()
                    bst = train_residual(fitX, label_p, init, nl, max(rtrees), args.resid_lr,
                                         args.seed, forced)
                    rl = {name: bst.predict(t.sets[name]['X'], pred_leaf=True).astype(np.int32)
                          for name in ('fit', 'eval', 'tour')}
                    print(f'  residual GBDT K={K} leaves={nl}: {time.time() - t2:.0f}s')
                    for k in rtrees:
                        rt, rc = parse_booster(bst, k)
                        rl_k = {nm: v[:, :k] for nm, v in rl.items()}
                        if len(rt) < k:  # constant trees were folded into rc
                            ntr = bst.dump_model(num_iteration=k)['tree_info']
                            keepc = [i for i, ti in enumerate(ntr) if ti['num_leaves'] > 1]
                            rl_k = {nm: v[:, keepc] for nm, v in rl_k.items()}
                        st2 = Student(t, xq, b_l, rt, rc, rl_k)
                        n_lin = len(xq)
                        w2 = st2.traffic()
                        rv = st2.vals[n_lin:]
                        codes_r, cb_r = kmeans_codes(rv, w2[n_lin:], Kr, args.seed)
                        codes = np.r_[codes_l, codes_r + len(cb_l)]
                        Keff = len(cb_l) + len(cb_r)
                        cb, b = refit_codebook(st2, codes, Keff)
                        f, stored = st2.build(fc.LEAF_CODE, codes=codes, codebook=cb.astype(np.float32),
                                              intercept=b)
                        p2 = dict(params, resid_trees=k, resid_leaves=nl, K=K, K_resid=Kr)
                        results.append(evaluate(st2, f, stored, f'5b nodes lam={lam:.0e} +res{k}x{nl} K={K}',
                                                '5b-nodes+resid', p2))
                    del bst, rl
        with open(out, 'w') as fh:
            json.dump(dict(args=vars(args), teacher=teacher_ref, results=results,
                           convergence=convergence), fh, indent=1)
    if forced:
        os.unlink(forced)
    print(f'Wrote {out} ({time.time() - T0:.0f}s total)')


if __name__ == '__main__':
    main()

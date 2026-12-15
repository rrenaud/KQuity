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


# ---------------------------------------------------------------- teacher (memory-lean)

class LeanTeacher:
    """Same attributes as harness.Teacher, but leaf ids are int16 and computed in chunks
    (harness.Teacher peaks at ~2.5 GB per set; this machine's memory is shared)."""

    def __init__(self, data: dict, chunk: int = 100_000) -> None:
        self.bst = lgb.Booster(model_file=H.MODEL)
        self.trees = fc.parse_lgb_model(H.MODEL)
        self.n_trees = len(self.trees)
        self.n_leaves = np.array([len(t.leaf_value) for t in self.trees])
        self.offset = np.concatenate([[0], np.cumsum(self.n_leaves)[:-1]])
        self.leaf_values = np.concatenate([t.leaf_value for t in self.trees])
        assert self.leaf_values.size < 32767
        self.sets = {}
        for name in ('fit', 'eval', 'tour'):
            X = data[f'{name}_X']
            z = self.bst.predict(X, raw_score=True, num_threads=2)
            leaves = np.empty((len(X), self.n_trees), np.int16)
            for lo in range(0, len(X), chunk):
                lf = self.bst.predict(X[lo:lo + chunk], pred_leaf=True, num_threads=2).astype(np.int64)
                leaves[lo:lo + chunk] = lf + self.offset
            self.sets[name] = dict(X=X, y=data[f'{name}_y'], z=z, leaves=leaves)
            zz = gather_sum(self.leaf_values, [leaves])
            assert np.allclose(zz, z, atol=1e-9)


def gather_sum(vals: npt.NDArray[np.float64], idx_list: list, chunk: int = 100_000) -> npt.NDArray[np.float64]:
    """sum_j vals[idx[i, j]] over the column blocks in idx_list, in row chunks."""
    n = len(idx_list[0])
    out = np.zeros(n)
    for lo in range(0, n, chunk):
        for idx in idx_list:
            if idx.shape[1]:
                out[lo:lo + chunk] += vals[idx[lo:lo + chunk]].sum(1)
    return out


def traffic_weight(idx_list: list, w: npt.NDArray[np.float64], n_vals: int,
                   chunk: int = 100_000) -> npt.NDArray[np.float64]:
    tot = np.zeros(n_vals)
    for idx in idx_list:
        for lo in range(0, len(w), chunk):
            b = idx[lo:lo + chunk]
            tot += np.bincount(b.ravel().astype(np.int64), weights=np.repeat(w[lo:lo + chunk], b.shape[1]),
                               minlength=n_vals)
    return tot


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
        self.leaf_tree = np.empty(n_leaf, np.int64)
        self.leaf_tree[self.leaf_gid[np.flatnonzero(self.is_leaf)]] = self.tree_of[self.is_leaf]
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
               chunk: int = 50_000) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float64], float]:
    """G = A^T W A / n (float32), h = A^T W z / n, c = z^T W z / (2n); A = [leaf indicators, 1]."""
    n, T = leaves.shape
    p = H.sigmoid(z); w = p * (1 - p)
    D = n_leaf + 1
    G = np.zeros((D, D), np.float32); h = np.zeros(D)
    for lo in range(0, n, chunk):
        hi = min(n, lo + chunk); m = hi - lo
        cols = np.concatenate([leaves[lo:hi].astype(np.int32), np.full((m, 1), n_leaf, np.int32)], 1).ravel()
        A = sp.csr_matrix((np.repeat(np.sqrt(w[lo:hi]), T + 1), cols,
                           np.arange(m + 1) * (T + 1)), shape=(m, D))
        C = (A.T @ A).tocoo()
        C.sum_duplicates()
        G[C.row, C.col] += (C.data / n).astype(np.float32)
        h += A.T @ (np.sqrt(w[lo:hi]) * z[lo:hi])
        del A, C
    return G, h / n, float(np.sum(w * z * z) / (2 * n))


class Quad:
    """f(delta, b0) = 0.5 X^T G X - h^T X + c with X = [P delta; b0]."""

    def __init__(self, nt: NodeTree, G, h, c) -> None:
        self.nt, self.G, self.h, self.c = nt, G, h, c  # G is float32 (memory-bound matvec)

    def X(self, d, b):
        return np.r_[self.nt.P @ d, b]

    def f_grad(self, d, b):
        X = self.X(d, b)
        GX = (self.G @ X.astype(np.float32)).astype(np.float64)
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
            X = self.X(d, b); r = (self.G @ X.astype(np.float32)).astype(np.float64)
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


def refit_kept(q: Quad, kept: npt.NDArray[np.bool_], prior_x: npt.NDArray[np.float64],
               prior_b: float = 0.0, ridge: float = 1e-7) -> tuple[npt.NDArray[np.float64], float, dict]:
    """Exact weighted LS on the leaves of the pruned trees given by `kept` (split mask).

    Dense Cholesky on M^T G M (M: original leaf -> pruned leaf); a tiny ridge pulls
    rarely visited pruned leaves toward `prior_x` (unvisited ones get exactly prior_x).
    Returns per-original-leaf values, intercept, and per-pruned-leaf info for Ren pruning.

    The intercept is not a free variable here: each tree's leaf indicators sum to one,
    so it is exactly collinear with any tree's leaves, and with a float32 Gram that
    collinearity can make the system numerically indefinite. It is folded into tree 0's
    prior instead and the returned intercept is 0.
    """
    nt = q.nt
    prior_x = prior_x.copy()
    prior_x[nt.leaf_tree == 0] += prior_b
    rep_ = nt.leaf_to_pruned(kept)
    uniq, m_of_leaf = np.unique(rep_, return_inverse=True)
    m = len(uniq)
    prior = np.bincount(m_of_leaf, weights=prior_x, minlength=m) / np.bincount(m_of_leaf, minlength=m)
    M = sp.csr_matrix((np.ones(nt.n_leaf + 1, np.float32), (np.r_[np.arange(nt.n_leaf), nt.n_leaf],
                                                            np.r_[m_of_leaf, m])), shape=(nt.n_leaf + 1, m + 1))
    MT = M.T.tocsr()
    X1 = MT @ q.G                      # (m+1, D) float32
    Gm32 = np.asarray(X1 @ M)          # M^T G M
    del X1
    Gm = Gm32.astype(np.float64); del Gm32
    hm = MT @ q.h
    diag = Gm.diagonal()[:m].copy()
    Gm = Gm[:m, :m]; hm = hm[:m]
    for rr in (ridge, 10 * ridge, 100 * ridge):
        A = Gm.copy()
        A[np.arange(m), np.arange(m)] += rr
        try:
            sol = sla.solve(A, hm + rr * prior, assume_a='pos', overwrite_a=True, check_finite=False)
            break
        except np.linalg.LinAlgError:
            print(f'    refit: Cholesky failed with ridge {rr:.0e}, retrying')
    del Gm, A
    return sol[m_of_leaf], 0.0, dict(uniq=uniq, theta=sol, diag=diag)


def relaxed_refit(q: Quad, d: npt.NDArray[np.float64], b: float) -> tuple[npt.NDArray[np.float64], float, int]:
    kept = q.nt.kept_splits(d)
    x, b2, _ = refit_kept(q, kept, q.nt.P @ d, b)
    return x, b2, int(kept[q.nt.int_ids].sum())


def ren_prune_path(q: Quad, x0: npt.NDArray[np.float64], targets: list[int], frac: float = 0.1):
    """Ren et al. (CVPR 2015) global refinement + pruning, on the same quadratic.

    Loop: exact global LS refit of all current leaves -> merge the `frac` least
    significant sibling-leaf pairs (parent becomes a leaf, one split disappears) -> repeat.
    Significance of merging sibling leaves a, b with the rest fixed is the exact loss
    increase 0.5 * g_a g_b / (g_a + g_b) * (theta_a - theta_b)^2 (g: diagonal of the
    Gram; sibling leaves never share a row, so the 2x2 block is diagonal).
    Yields (n_splits, x, b) whenever the split count first drops to/below a target.
    """
    nt = q.nt
    kept = np.zeros(nt.n, bool); kept[nt.int_ids] = True
    x = x0.copy()
    b = 0.0
    targets = sorted(targets, reverse=True)
    rnd = 0
    while targets:
        x, b, info = refit_kept(q, kept, x, b)
        n_split = int(kept.sum())
        while targets and n_split <= targets[0]:
            yield n_split, x, b, rnd
            targets.pop(0)
        if not targets:
            return
        pos = {u: i for i, u in enumerate(info['uniq'])}  # pruned-leaf unified id -> index
        # candidate splits: kept, both children are current (pruned) leaves
        cand = np.flatnonzero(kept)
        l, r = nt.left[cand], nt.right[cand]
        is_pl = lambda u: nt.is_leaf[u] | ~kept[u]  # noqa: E731
        ok = is_pl(l) & is_pl(r)
        cand, l, r = cand[ok], l[ok], r[ok]
        il = np.array([pos[u] for u in l]); ir = np.array([pos[u] for u in r])
        ga, gb = info['diag'][il], info['diag'][ir]
        dt = info['theta'][il] - info['theta'][ir]
        cost = 0.5 * ga * gb / np.maximum(ga + gb, 1e-300) * dt ** 2
        n_merge = max(1, int(round(frac * n_split)))
        n_merge = min(n_merge, len(cand), n_split - targets[0])
        sel = cand[np.argsort(cost)[:n_merge]]
        kept[sel] = False
        rnd += 1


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

    def __init__(self, t, lin_vals: npt.NDArray[np.float64], b0: float,
                 res_trees: list[fc.LgbTree], res_const: float, res_leaves: dict) -> None:
        self.t = t
        self.trees = list(t.trees) + res_trees
        self.vals = np.concatenate([lin_vals] + [tr.leaf_value for tr in res_trees])
        self.intercept = b0 + res_const
        nl = [len(tr.leaf_value) for tr in res_trees]
        self.n_leaves = np.r_[t.n_leaves, nl].astype(np.int64)
        self.offset = np.concatenate([[0], np.cumsum(self.n_leaves)[:-1]])
        res_off = self.offset[t.n_trees:]
        assert len(self.vals) < 32767
        self.idx = {}
        for name in ('fit', 'eval', 'tour'):
            L = [t.sets[name]['leaves']]
            if res_trees:
                L.append((res_leaves[name][:, :len(res_trees)] + res_off[None, :]).astype(np.int16))
            self.idx[name] = L

    def traffic(self) -> npt.NDArray[np.float64]:
        z = self.t.sets['fit']['z']; p = H.sigmoid(z)
        return traffic_weight(self.idx['fit'], p * (1 - p), len(self.vals))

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
        return gather_sum(stored, self.idx[name]) + intercept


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
    """Weighted LS for the K code values + intercept against the teacher logits (fit set)."""
    s = st.t.sets['fit']
    p = H.sigmoid(s['z']); w = p * (1 - p)
    G = np.zeros((K + 1, K + 1)); rhs = np.zeros(K + 1)
    for lo in range(0, len(w), 50_000):
        hit = np.concatenate([codes[L[lo:lo + 50_000]] for L in st.idx['fit']], 1)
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

def residual_grid(t, x_r, b_r, tag: str, step: str, params: dict, args, forced, results) -> None:
    """Residual GBDT on top of the *quantized* linear part.

    The linear leaves get K - Kr codes (k-means + LS refit), the GBDT is boosted from
    those logits (init_score), its leaves get Kr = K/4 codes of their own, and then all
    K code values (+ intercept) are refit jointly by weighted LS.
    """
    rcodebooks = [int(k) for k in args.resid_codebooks.split(',') if k]
    rtrees = [int(k) for k in args.resid_trees.split(',') if k]
    rleaves = [int(k) for k in args.resid_leaves.split(',') if k]
    if not rtrees:
        return
    fitX = t.sets['fit']['X']
    label_p = H.sigmoid(t.sets['fit']['z'])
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
            bst = train_residual(fitX, label_p, init, nl, max(rtrees), args.resid_lr, args.seed, forced)
            rl = {}
            for name in ('fit', 'eval', 'tour'):
                X = t.sets[name]['X']
                rl[name] = np.concatenate([bst.predict(X[lo:lo + 100_000], pred_leaf=True, num_threads=2)
                                           .astype(np.int16) for lo in range(0, len(X), 100_000)])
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
                codes_r, cb_r = kmeans_codes(st2.vals[n_lin:], w2[n_lin:], Kr, args.seed)
                codes = np.r_[codes_l, codes_r + len(cb_l)]
                cb, icpt = refit_codebook(st2, codes, len(cb_l) + len(cb_r))
                f, stored = st2.build(fc.LEAF_CODE, codes=codes, codebook=cb.astype(np.float32),
                                      intercept=icpt)
                p2 = dict(params, resid_trees=k, resid_leaves=nl, K=K, K_resid=Kr)
                results.append(evaluate(st2, f, stored, f'{tag} +res{k}x{nl} K={K}', step, p2))
                del st2
            del bst, rl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--method', choices=['lasso', 'ren'], default='lasso')
    ap.add_argument('--cache', default=DEFAULT_CACHE)
    ap.add_argument('--out', default=None)
    ap.add_argument('--lams', default='1e-5,3e-5,6e-5,1e-4,2e-4,3e-4,6e-4,1e-3,3e-3')
    ap.add_argument('--resid-lams', default='3e-5,1e-4,3e-4,1e-3')
    ap.add_argument('--ren-targets', default='8000,6000,4500,3200,2400,1750,1200,800,500,300,175')
    ap.add_argument('--ren-resid-targets', default='4500,3200,1750,500')
    ap.add_argument('--ren-frac', type=float, default=0.1)
    ap.add_argument('--codebooks', default='16,32,64,256')
    ap.add_argument('--resid-codebooks', default='16,32,64')  # total K; K//4 codes go to the residual
    ap.add_argument('--resid-trees', default='5,10,20,40')
    ap.add_argument('--resid-leaves', default='7,15,31')
    ap.add_argument('--resid-lr', type=float, default=0.2)
    ap.add_argument('--no-forced-bins', action='store_true')
    ap.add_argument('--max-iter', type=int, default=3000)
    ap.add_argument('--tol', type=float, default=1e-9)
    ap.add_argument('--resume', action='store_true',
                    help='keep results already in --out; re-run the path but skip their evaluation')
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    suffix = '' if args.method == 'lasso' else '_ren'
    out = args.out or os.path.join(HERE, f'results_nodes{suffix}_seed{args.seed}.json')
    T0 = time.time()

    data = H.prepare_data(args.cache, args.seed, 6000, 1_000_000)
    data = {k: v for k, v in data.items() if not k.endswith('_g')}
    t = LeanTeacher(data)
    del data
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
    print(f'teacher loss on quadratic = {quad_loss(q, t.leaf_values, 0.0):.3e}')

    forced = None
    if not args.no_forced_bins:
        forced = os.path.join(tempfile.gettempdir(), f'kq_forced_bins_{os.getpid()}.json')
        write_forced_bins(t.trees, t.sets['fit']['X'].shape[1], forced)

    results: list[dict] = []
    convergence: list[dict] = []
    if args.resume and os.path.exists(out):
        prev = json.load(open(out))
        results, convergence = prev['results'], prev['convergence']
    done_lams = {c['lam'] for c in convergence if 'lam' in c}
    done_ren = {c['n_splits'] for c in convergence if 'n_splits' in c}
    codebooks = [int(k) for k in args.codebooks.split(',') if k]

    def dump():
        with open(out, 'w') as fh:
            json.dump(dict(args=vars(args), teacher=teacher_ref, results=results,
                           convergence=convergence), fh, indent=1)

    if args.method == 'lasso':
        lams = sorted(float(x) for x in args.lams.split(','))
        resid_lams = {float(x) for x in args.resid_lams.split(',') if x}
        L = q.lipschitz()
        p_fit = H.sigmoid(t.sets['fit']['z'])
        w_leaf = traffic_weight([t.sets['fit']['leaves']], p_fit * (1 - p_fit), nt.n_leaf)
        d, b = teacher_deltas(nt, t.leaf_values, w_leaf)
        # per leaf: P d = leaf - (its tree's root mean); summed over trees the roots give b
        zq = (nt.P @ d)[t.sets['tour']['leaves'][:5000]].sum(1) + b
        assert np.allclose(zq, t.sets['tour']['z'][:5000], atol=1e-8)
        print(f'L = {L:.4g}')
        for lam in lams:  # small -> large: warm start along the path
            t1 = time.time()
            d, b, hist = fista(q, lam, d, b, L, args.max_iter, args.tol)
            last = hist[-1]
            n_kept = int(nt.kept_splits(d)[nt.int_ids].sum())
            print(f'lam={lam:.0e}: {last["it"]} its, {time.time() - t1:.0f}s, loss={last["loss"]:.3e}, '
                  f'obj={last["obj"]:.5e}, grad_map={last["grad_map"]:.2e}, kept splits {n_kept:,}')
            if lam in done_lams:
                print('  (already evaluated; resumed)')
                continue
            x_l = nt.P @ d
            x_r, b_r, n_kept = relaxed_refit(q, d, b)
            rl_loss = quad_loss(q, x_r, b_r)
            print(f'  relaxed: quad loss {rl_loss:.3e} (lasso {quad_loss(q, x_l, b):.3e})')
            convergence.append(dict(lam=lam, L=L, history=hist, n_kept_splits=n_kept,
                                    relaxed_quad_loss=rl_loss))
            params = dict(lam=lam, n_kept_splits=n_kept, resid_trees=0, resid_leaves=0)
            st = Student(t, x_l, b, [], 0.0, {})  # shrunk lasso solution, for reference
            f, stored = st.build(fc.LEAF_F32)
            results.append(evaluate(st, f, stored, f'5b lasso lam={lam:.0e} f32', '5b-lasso',
                                    dict(params, K=0)))
            st = Student(t, x_r, b_r, [], 0.0, {})
            run_variants(st, '5b-nodes', f'5b nodes lam={lam:.0e}', params, codebooks, args.seed, results)
            if any(abs(lam - r) < 1e-12 for r in resid_lams):
                residual_grid(t, x_r, b_r, f'5b nodes lam={lam:.0e}', '5b-nodes+resid', params,
                              args, forced, results)
            dump()
    else:
        targets = [int(x) for x in args.ren_targets.split(',')]
        rtargets = {int(x) for x in args.ren_resid_targets.split(',') if x}
        t1 = time.time()
        for n_split, x_r, b_r, rnd in ren_prune_path(q, t.leaf_values.copy(), targets, args.ren_frac):
            if n_split in done_ren:
                print(f'ren: {n_split:,} splits (already evaluated; resumed)')
                continue
            rl_loss = quad_loss(q, x_r, b_r)
            print(f'ren: {n_split:,} splits after {rnd} rounds ({time.time() - t1:.0f}s), quad loss {rl_loss:.3e}')
            convergence.append(dict(n_splits=n_split, rounds=rnd, quad_loss=rl_loss))
            params = dict(ren_target=n_split, n_kept_splits=n_split, resid_trees=0, resid_leaves=0)
            st = Student(t, x_r, b_r, [], 0.0, {})
            run_variants(st, '5b-ren', f'5b ren s={n_split}', params, codebooks, args.seed, results)
            if n_split in rtargets:
                residual_grid(t, x_r, b_r, f'5b ren s={n_split}', '5b-ren+resid', params,
                              args, forced, results)
            dump()
    if forced:
        os.unlink(forced)
    dump()
    print(f'Wrote {out} ({time.time() - T0:.0f}s total)')


# ---------------------------------------------------------------- report

def _load_runs(pattern: str) -> list[list[dict]]:
    import glob
    return [json.load(open(p))['results'] for p in sorted(glob.glob(os.path.join(HERE, pattern)))]


def _by_label(runs, filt) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for res in runs:
        for r in res:
            if filt(r):
                out.setdefault(r['label'], []).append(r)
    return out


def _front(by_label, key='eval_kl_mean', size='lzma_bytes'):
    rows = []
    for lab, rs in by_label.items():
        rows.append(dict(label=lab, n=len(rs), size=np.mean([r[size] for r in rs]),
                         ac=np.mean([r['ac_est_bytes'] for r in rs]),
                         kl=np.mean([r[key] for r in rs]), kl_sd=np.std([r[key] for r in rs]),
                         tkl=np.mean([r['tour_kl_mean'] for r in rs]),
                         dp=np.mean([r['eval_dp_p99'] for r in rs]),
                         dz=np.mean([r['eval_dlogit_max'] for r in rs]),
                         ll=np.mean([r['tour_logloss'] for r in rs]),
                         ll_sd=np.std([r['tour_logloss'] for r in rs]),
                         splits=np.mean([r['n_splits_emitted'] for r in rs])))
    rows.sort(key=lambda r: r['size'])
    out, best = [], np.inf
    for r in rows:
        if r['kl'] < best:
            out.append(r); best = r['kl']
    return out


def report(teacher_ll: float = 0.5670545536099275) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    old = _load_runs('results_seed*.json')
    nodes = _load_runs('results_nodes_seed*.json')
    ren = _load_runs('results_nodes_ren_seed*.json')
    series = [
        ('Step 2: codebook + LS refit', old, lambda r: r['step'] == '2' and r['refit'], '#f47230', '--'),
        ('Step 3: relaxed L1 + codebook', old, lambda r: r['step'] == '3r+2', '#00b894', '--'),
        ('5b: subtree group lasso + codebook', nodes, lambda r: r['step'] == '5b-nodes+2', '#257de0', '-'),
        ('5b: group lasso + codebook + residual GBDT', nodes, lambda r: r['step'] == '5b-nodes+resid',
         '#8e44ad', '-'),
        ('5b-ren: Ren pruning + codebook', ren, lambda r: r['step'] == '5b-ren+2', '#c0392b', '-'),
        ('5b-ren: Ren + codebook + residual GBDT', ren, lambda r: r['step'] == '5b-ren+resid',
         '#7f8c8d', '-'),
    ]
    fronts = {}
    for metric, fname in (('eval_kl_mean', 'nodes_size_vs_kl_eval.png'), ('tour_kl_mean', 'nodes_size_vs_kl_tour.png')):
        fig, ax = plt.subplots(figsize=(9, 5.4), dpi=150)
        for name, runs, filt, color, ls in series:
            if not runs:
                continue
            fr = _front(_by_label(runs, filt), key=metric)
            if not fr:
                continue
            if metric == 'eval_kl_mean':
                fronts[name] = fr
            xs = np.array([r['size'] for r in fr]) / 1000
            m = np.array([r['kl'] for r in fr]); sd = np.array([r['kl_sd'] for r in fr])
            ax.plot(xs, m, ls, marker='o', ms=3.5, color=color, label=f'{name} (n={max(r["n"] for r in fr)} seeds)')
            ax.fill_between(xs, np.maximum(m - sd, m * 0.05), m + sd, color=color, alpha=0.18, lw=0)
        ax.set_yscale('log'); ax.set_xlabel('LZMA bytes (KB, real encoded file)')
        ax.set_ylabel(f'mean KL(teacher || student), {metric.split("_")[0]} set')
        ax.set_xlim(0, 27); ax.grid(alpha=0.3, which='both'); ax.legend(fontsize=8)
        ax.set_title('Pareto fronts: size vs KL (mean over seeds, band = ±1 std)')
        fig.tight_layout(); fig.savefig(os.path.join(HERE, fname)); plt.close(fig)
    # solver convergence (seed 0): objective gap to its final value and gradient-mapping norm
    cpath = os.path.join(HERE, 'results_nodes_seed0.json')
    if os.path.exists(cpath):
        conv = json.load(open(cpath))['convergence']
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
        cmap = plt.get_cmap('viridis')
        for i, c in enumerate(conv):
            hst = c['history']
            it = np.array([e['it'] for e in hst]); obj = np.array([e['obj'] for e in hst])
            gm = np.array([e['grad_map'] for e in hst])
            col = cmap(i / max(1, len(conv) - 1))
            axs[0].plot(it, (obj - obj.min()) / obj.min() + 1e-9, color=col, label=f"λ={c['lam']:.0e}")
            axs[1].plot(it, gm / c['lam'], color=col)
        axs[0].set_yscale('log'); axs[1].set_yscale('log')
        axs[0].set_xlabel('FISTA iteration'); axs[1].set_xlabel('FISTA iteration')
        axs[0].set_ylabel('(F(x_k) - min_k F) / min_k F'); axs[1].set_ylabel('gradient-mapping norm / λ')
        axs[0].legend(fontsize=7); axs[0].grid(alpha=0.3); axs[1].grid(alpha=0.3)
        fig.suptitle('Seed 0: FISTA convergence per λ (warm-started along the path)')
        fig.tight_layout(); fig.savefig(os.path.join(HERE, 'nodes_convergence.png')); plt.close(fig)
        print('\n| λ | iterations | final rel. obj change over last 50 its | grad-map / λ | kept splits | relaxed quad loss |')
        print('|---|---|---|---|---|---|')
        for c in conv:
            hst = c['history']
            o = [e['obj'] for e in hst]
            rel = abs(o[-6] - o[-1]) / o[-1] if len(o) > 6 else float('nan')
            print(f"| {c['lam']:.0e} | {hst[-1]['it']} | {rel:.1e} | {hst[-1]['grad_map'] / c['lam']:.2f} | "
                  f"{c['n_kept_splits']:,} | {c.get('relaxed_quad_loss', float('nan')):.2e} |")
    for name, fr in fronts.items():
        print(f'\n### {name}\n')
        print('| variant | seeds | LZMA bytes | AC est. | splits | eval KL (± sd) | tour KL | p99 abs Δp | max abs Δlogit | tour log-loss Δ (± sd) |')
        print('|---|---|---|---|---|---|---|---|---|---|')
        for r in fr:
            print(f"| {r['label']} | {r['n']} | {r['size']:,.0f} | {r['ac']:,.0f} | {r['splits']:,.0f} | "
                  f"{r['kl']:.2e} ± {r['kl_sd']:.1e} | {r['tkl']:.2e} | {100 * r['dp']:.2f} pp | {r['dz']:.2f} | "
                  f"{r['ll'] - teacher_ll:+.5f} ± {r['ll_sd']:.5f} |")


if __name__ == '__main__' and '--report' in sys.argv:
    report()
    sys.exit(0)
if __name__ == '__main__':
    main()

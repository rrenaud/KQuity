#!/usr/bin/env python3
"""Step 5a: "rule list of best paths" + small residual GBDT (see RULES_RESIDUAL.md).

Every root-to-leaf path of the teacher is a rule; its indicator is "this state
lands in that leaf". We

  1. rank the 10,000 rules (traffic, traffic x value^2, or greedy OMP on the
     p(1-p)-weighted least-squares objective) and keep the top N,
  2. fit intercept + kept-rule weights by weighted LS on the teacher logit
     (weights p(1-p), the 2nd-order KL approximation): the "linear comb",
  3. boost a small residual GBDT (cross-entropy objective, label = teacher
     probability, init_score = linear comb logit), i.e. minimise KL directly,
  4. also run the same GBDT grid without rules (plain distillation baseline).

The whole student is encoded as ONE forest_codec forest (rule trees = teacher
structures with kept-leaf weights and 0 elsewhere, plus the residual trees,
sharing one split table), optionally with a k-means + LS-refit leaf codebook
over the combined leaves. Bytes are decoded and checked against the scored
logits on 20k eval and tour rows (harness.evaluate does the check).

The fit set (1M states, 6,000 games) is split by game into fit-train (90%) and
fit-val (10%). Everything is fit on fit-train; fit-val only chooses the
learning rate of each residual GBDT budget. The eval set is never used to fit
or select anything.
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import lightgbm as lgb  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from model_compression import forest_codec as fc  # noqa: E402
from model_compression import harness as H  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CACHE = '/tmp/claude-0/s/487055421255/scratchpad/cache'


# ---------------------------------------------------------------- data views

class Sets:
    """Teacher logits, labels, features and teacher leaf ids (int16) per set."""

    def __init__(self, data: dict, seed: int, val_frac: float = 0.1) -> None:
        t = H.Teacher(data)
        self.trees = t.trees
        self.n_leaves = t.n_leaves
        self.offset = t.offset
        self.leaf_values = t.leaf_values
        self.sets: dict[str, dict] = {}
        g = data['fit_g']
        games = np.unique(g)
        rng = np.random.default_rng(1000 + seed)
        val_games = rng.choice(games, size=int(round(val_frac * len(games))), replace=False)
        is_val = np.isin(g, val_games)
        for name in ('fit', 'eval', 'tour'):
            s = t.sets.pop(name)
            s['leaves'] = s['leaves'].astype(np.int16)
            if name == 'fit':
                for sub, m in (('train', ~is_val), ('val', is_val)):
                    self.sets[sub] = {k: v[m] for k, v in s.items()}
            else:
                self.sets[name] = s
        for s in self.sets.values():
            s['p'] = H.sigmoid(s['z'])
            s['w'] = s['p'] * (1 - s['p'])
        del t

    def rule_logit(self, name: str, beta: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Sum over teacher trees of beta[leaf hit] (no intercept)."""
        lv = self.sets[name]['leaves']
        out = np.zeros(len(lv))
        for lo in range(0, len(lv), 200_000):
            out[lo:lo + 200_000] = beta[lv[lo:lo + 200_000]].sum(1)
        return out


class View:
    """Duck-typed stand-in for harness.Teacher so harness.evaluate can score
    arbitrary students: `lv` is a callable name -> sum of stored leaf values."""

    def __init__(self, S: Sets) -> None:
        self.sets = {'eval': S.sets['eval'], 'tour': S.sets['tour'], 'fit': S.sets['train']}

    def student_logits(self, name, lv, intercept):
        return lv('train' if name == 'fit' else name) + intercept


# ---------------------------------------------------------------- rule ranking

def leaf_gram(S: Sets) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], float, float]:
    """G[j,k] = sum_i w_i [i in leaf j][i in leaf k] over fit-train; b_j = sum w z."""
    s = S.sets['train']
    w, z = s['w'], s['z']
    loc = (s['leaves'].astype(np.int32) - S.offset[None, :].astype(np.int32))
    nl = S.n_leaves
    L = int(nl.sum())
    G = np.zeros((L, L))
    T = len(nl)
    for t1 in range(T):
        o1, n1 = S.offset[t1], nl[t1]
        a = loc[:, t1]
        G[o1:o1 + n1, o1:o1 + n1] = np.diag(np.bincount(a, weights=w, minlength=n1))
        base = a * 128
        for t2 in range(t1 + 1, T):
            o2, n2 = S.offset[t2], nl[t2]
            blk = np.bincount(base + loc[:, t2], weights=w, minlength=n1 * 128).reshape(n1, 128)[:, :n2]
            G[o1:o1 + n1, o2:o2 + n2] = blk
            G[o2:o2 + n2, o1:o1 + n1] = blk.T
    b = np.bincount(s['leaves'].ravel().astype(np.int64), weights=np.repeat(w * z, T), minlength=L)
    return G, b, float(w.sum()), float((w * z).sum())


def ls_fit(G, b, sw, swz, sel: npt.NDArray[np.int64]) -> tuple[float, npt.NDArray[np.float64]]:
    """Weighted LS of z on [1, indicators(sel)] via the Gram matrix."""
    g = np.diag(G)
    k = len(sel)
    M = np.empty((k + 1, k + 1))
    M[0, 0] = sw
    M[0, 1:] = M[1:, 0] = g[sel]
    M[1:, 1:] = G[np.ix_(sel, sel)]
    r = np.concatenate([[swz], b[sel]])
    ridge = 1e-9 * np.trace(M) / (k + 1)
    M[np.diag_indices(k + 1)] += ridge  # rank deficiency (all leaves of a tree kept)
    sol = sla.solve(M, r, assume_a='pos')
    return float(sol[0]), sol[1:]


def omp_order(G, b, sw, swz, n_max: int, checkpoints: list[int]) -> npt.NDArray[np.int64]:
    """Batch orthogonal matching pursuit on the weighted LS objective.

    Score of a candidate rule j = c_j^2 / G_jj, where c is the weighted
    correlation of the current LS residual with indicator j (the loss drop from
    adding j alone with the others held fixed). After each batch the full LS
    over the selected set is re-solved.
    """
    g = np.diag(G).copy()
    sel: list[int] = []
    b0, beta = swz / sw, np.zeros(0)
    cps = sorted(c for c in checkpoints if c <= n_max)
    t0 = time.time()
    while len(sel) < n_max:
        c = b - b0 * g
        if sel:
            c -= G[:, sel] @ beta
        score = np.where(g > 1e-9, c * c / np.maximum(g, 1e-12), -np.inf)
        score[sel] = -np.inf
        nxt = min([cp for cp in cps if cp > len(sel)] + [n_max])
        k = min(max(1, len(sel) // 10), nxt - len(sel))
        add = np.argpartition(-score, k - 1)[:k]
        add = add[np.argsort(-score[add])]
        sel.extend(int(a) for a in add)
        b0, beta = ls_fit(G, b, sw, swz, np.array(sel))
    print(f'  OMP to {n_max} rules: {time.time() - t0:.0f}s')
    return np.array(sel)


# ---------------------------------------------------------------- residual GBDT

def gbdt_params(L: int, lr: float, seed: int) -> dict:
    return dict(objective='cross_entropy', num_leaves=L, learning_rate=lr,
                min_data_in_leaf=400, min_sum_hessian_in_leaf=1.0, lambda_l2=1.0,
                num_threads=2, use_missing=False, zero_as_missing=False,
                boost_from_average=False, verbose=-1, seed=seed, deterministic=True,
                force_row_wise=True)


def dataset(S: Sets) -> lgb.Dataset:
    """fit-train Dataset whose bin boundaries include every teacher threshold.

    Forcing the teacher's thresholds as bin upper bounds lets residual splits
    reuse entries of the shared split table, and keeps every feature within
    forest_codec's 256-thresholds-per-feature limit (feature 49 alone has 253
    distinct teacher thresholds).
    """
    s = S.sets['train']
    thr: dict[int, set] = {}
    for t in S.trees:
        for f, th in zip(t.split_feature, t.threshold):
            thr.setdefault(int(f), set()).add(float(th))
    forced = [dict(feature=f, bin_upper_bound=sorted(v)) for f, v in sorted(thr.items())]
    fd, path = tempfile.mkstemp(suffix='.json')
    with os.fdopen(fd, 'w') as fh:
        json.dump(forced, fh)
    ds = lgb.Dataset(s['X'], label=s['p'], free_raw_data=False,
                     params=dict(max_bin=255, use_missing=False, zero_as_missing=False, verbose=-1,
                                 forcedbins_filename=path))
    ds.construct()
    os.unlink(path)
    return ds


def train_residual(S: Sets, ds: lgb.Dataset, init_train: npt.NDArray[np.float64],
                   init_val: npt.NDArray[np.float64], L: int, lrs: list[float], tgrid: list[int],
                   seed: int) -> dict[int, tuple[lgb.Booster, float, float]]:
    """For each tree budget T, the booster (trained to max T) whose lr gives the
    lowest fit-val KL at T. Returns T -> (booster, lr, val_kl)."""
    v = S.sets['val']
    best: dict[int, tuple] = {}
    for lr in lrs:
        ds.set_init_score(init_train)
        bst = lgb.train(gbdt_params(L, lr, seed), ds, num_boost_round=max(tgrid))
        for T in tgrid:
            zv = init_val + bst.predict(v['X'], raw_score=True, num_iteration=T)
            kl = float(H.bernoulli_kl(v['p'], H.sigmoid(zv)).mean())
            if T not in best or kl < best[T][2]:
                best[T] = (bst, lr, kl)
    return best


def booster_trees(bst: lgb.Booster, T: int) -> list[fc.LgbTree]:
    with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as fh:
        path = fh.name
    try:
        bst.save_model(path, num_iteration=T)
        # cross_entropy's raw score is a logit, p = sigmoid(raw) exactly as in
        # binary sigmoid:1, which is the only objective parse_lgb_model accepts.
        with open(path) as fh:
            txt = fh.read()
        assert '\nobjective=cross_entropy\n' in txt
        with open(path, 'w') as fh:
            fh.write(txt.replace('\nobjective=cross_entropy\n', '\nobjective=binary sigmoid:1\n', 1))
        trees = fc.parse_lgb_model(path)  # asserts numerical splits, missing_type None
    finally:
        os.unlink(path)
    assert len(trees) == T, (len(trees), T)
    return trees


# ---------------------------------------------------------------- combined student

class Student:
    """Rule trees (teacher structure, kept-leaf weights) + residual trees."""

    def __init__(self, S: Sets, beta: npt.NDArray[np.float64], intercept: float,
                 res_trees: list[fc.LgbTree], res_leaves: dict[str, npt.NDArray[np.int16]]) -> None:
        self.S = S
        self.beta = beta  # (10000,) zeros for dropped rules
        self.intercept = intercept
        self.rule_trees = [t for t in range(len(S.trees))
                           if np.any(beta[S.offset[t]:S.offset[t] + S.n_leaves[t]] != 0)]
        self.res_trees = res_trees
        self.res_nl = np.array([len(t.leaf_value) for t in res_trees], dtype=np.int64)
        self.res_off = np.concatenate([[0], np.cumsum(self.res_nl)[:-1]]).astype(np.int64)
        self.res_vals = (np.concatenate([t.leaf_value for t in res_trees])
                         if res_trees else np.zeros(0))
        self.res_leaves = res_leaves  # name -> (n, T) local leaf ids

    def sums(self, name: str, rule_vals, res_vals) -> npt.NDArray[np.float64]:
        out = self.S.rule_logit(name, rule_vals)
        if self.res_trees:
            rl = self.res_leaves[name]
            for lo in range(0, len(rl), 200_000):
                gl = rl[lo:lo + 200_000].astype(np.int64) + self.res_off[None, :]
                out[lo:lo + 200_000] += res_vals[gl].sum(1)
        return out

    def forest(self, rule_keys, res_keys, mode, codebook, intercept) -> fc.Forest:
        S = self.S
        trees = [S.trees[t] for t in self.rule_trees] + self.res_trees
        keys = [list(rule_keys[S.offset[t]:S.offset[t] + S.n_leaves[t]]) for t in self.rule_trees]
        keys += [list(res_keys[o:o + n]) for o, n in zip(self.res_off, self.res_nl)]
        return fc.build_forest(trees, keys, mode, codebook, float(np.float32(intercept)),
                               drop_constant_trees=False)

    def f32(self):
        rv = self.beta.astype(np.float32).astype(np.float64)
        sv = self.res_vals.astype(np.float32).astype(np.float64)
        f = self.forest(list(rv), list(sv), fc.LEAF_F32, None, self.intercept)
        return f, (lambda name: self.sums(name, rv, sv))

    def codebook(self, K: int, seed: int):
        S = self.S
        vals = np.concatenate([self.beta, self.res_vals])
        wts = np.concatenate([self.rule_traffic(), self.res_traffic()])
        fixed_zero = bool(np.any(self.beta == 0))
        codes, cb = H.kmeans_codebook(vals, wts, K, seed, fixed_zero)
        cb, b = self.refit(codes, cb, fixed_zero)
        cb32 = cb.astype(np.float32)
        nr = len(self.beta)
        rv = cb32[codes[:nr]].astype(np.float64)
        sv = cb32[codes[nr:]].astype(np.float64)
        f = self.forest([int(c) for c in codes[:nr]], [int(c) for c in codes[nr:]],
                        fc.LEAF_CODE, cb32, b)
        return f, (lambda name: self.sums(name, rv, sv)), len(cb)

    def rule_traffic(self) -> npt.NDArray[np.float64]:
        s = self.S.sets['train']
        T = s['leaves'].shape[1]
        return np.bincount(s['leaves'].ravel().astype(np.int64), weights=np.repeat(s['w'], T),
                           minlength=len(self.beta))

    def res_traffic(self) -> npt.NDArray[np.float64]:
        if not self.res_trees:
            return np.zeros(0)
        s = self.S.sets['train']
        rl = self.res_leaves['train'].astype(np.int64) + self.res_off[None, :]
        return np.bincount(rl.ravel(), weights=np.repeat(s['w'], rl.shape[1]),
                           minlength=len(self.res_vals))

    def refit(self, codes, codebook, fixed_zero) -> tuple[npt.NDArray[np.float64], float]:
        """harness.refit_codebook over the combined (rule + residual) leaves."""
        S = self.S
        s = S.sets['train']
        K = len(codebook)
        nr = len(self.beta)
        rc, sc = codes[:nr], codes[nr:]
        w = s['w']
        G = np.zeros((K + 1, K + 1)); rhs = np.zeros(K + 1)
        cols = self.rule_trees
        for lo in range(0, len(w), 100_000):
            hit = rc[s['leaves'][lo:lo + 100_000][:, cols].astype(np.int64)]
            if self.res_trees:
                rl = self.res_leaves['train'][lo:lo + 100_000].astype(np.int64) + self.res_off[None, :]
                hit = np.concatenate([hit, sc[rl]], axis=1)
            n = len(hit)
            A = np.zeros((n, K + 1))
            rows = np.arange(n)
            for j in range(hit.shape[1]):
                A[rows, hit[:, j]] += 1.0
            A[:, K] = 1.0
            Aw = A * w[lo:lo + n, None]
            G += Aw.T @ A
            rhs += Aw.T @ s['z'][lo:lo + n]
        if fixed_zero:
            G = G[1:, 1:]; rhs = rhs[1:]
        sol, *_ = np.linalg.lstsq(G, rhs, rcond=None)
        cb = np.concatenate([[0.0], sol[:-1]]) if fixed_zero else sol[:-1]
        return cb, float(sol[-1])


# ---------------------------------------------------------------- report

def _load_runs(pattern: str) -> list[dict]:
    import glob
    return [json.load(open(p)) for p in sorted(glob.glob(os.path.join(HERE, pattern)))]


def _aggregate(runs: list[dict], filt) -> list[dict]:
    """Mean/std over seeds per label (labels present in every seed only)."""
    by: dict[str, list[dict]] = {}
    for r in runs:
        for x in r['results']:
            if filt(x):
                by.setdefault(x['label'], []).append(x)
    tll = np.mean([r['teacher']['tour_logloss'] for r in runs])
    out = []
    for lab, xs in by.items():
        if len(xs) != len(runs):
            continue
        g = lambda k: np.array([x[k] for x in xs], dtype=float)  # noqa: E731
        out.append(dict(label=lab, x=xs[0], n=len(xs), bytes=g('lzma_bytes').mean(),
                        bytes_sd=g('lzma_bytes').std(), ac=g('ac_est_bytes').mean(),
                        kl=g('eval_kl_mean').mean(), kl_sd=g('eval_kl_mean').std(),
                        tkl=g('tour_kl_mean').mean(), dp=g('eval_dp_p99').mean(),
                        dz=g('eval_dlogit_max').mean(),
                        dll=(g('tour_logloss') - tll).mean(), dll_sd=(g('tour_logloss') - tll).std()))
    return out


def _pareto(rows: list[dict]) -> list[dict]:
    out, best = [], np.inf
    for r in sorted(rows, key=lambda r: (r['bytes'], r['kl'])):
        if r['kl'] < best:
            out.append(r); best = r['kl']
    return out


def _size_at(front: list[dict], kl: float) -> float:
    """Smallest front size reaching mean KL <= kl (log-log interpolation)."""
    pts = sorted(front, key=lambda r: r['bytes'])
    for a, b in zip(pts, pts[1:]):
        if a['kl'] > kl >= b['kl']:
            f = (np.log(a['kl']) - np.log(kl)) / (np.log(a['kl']) - np.log(b['kl']))
            return float(np.exp(np.log(a['bytes']) + f * (np.log(b['bytes']) - np.log(a['bytes']))))
    if pts and pts[0]['kl'] <= kl:
        return float(pts[0]['bytes'])
    return float('nan')


def report() -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    mine = _load_runs('results_rules_seed*.json')
    base = _load_runs('results_seed[0-9].json')
    print(f'{len(mine)} seeds of 5a, {len(base)} seeds of steps 1-3')
    series = [
        ('Steps 2+3: existing front (codebook, relaxed L1)', base,
         lambda r: (r['step'] == '2' and r.get('refit')) or r['step'] == '3r+2', '#888888', '--'),
        ('5a rules, traffic ranking', mine,
         lambda r: r['step'] == '5a-rules' and r['ranking'] == 'traffic', '#b8a0d8', ':'),
        ('5a rules, traffic x value^2 ranking', mine,
         lambda r: r['step'] == '5a-rules' and r['ranking'] == 'traffic_v2', '#8a63c4', ':'),
        ('5a rules (OMP ranking), linear comb only', mine,
         lambda r: r['step'] == '5a-rules' and r['ranking'] == 'omp', '#257de0', '-'),
        ('5a OMP rules + residual GBDT', mine, lambda r: r['step'] == '5a-rules+resid', '#f47230', '-'),
        ('5a plain distillation GBDT (no rules)', mine, lambda r: r['step'] == '5a-distill', '#00b894', '-'),
    ]
    fig, ax = plt.subplots(figsize=(9, 5.6), dpi=150)
    fronts = {}
    for name, runs, filt, color, ls in series:
        rows = _aggregate(runs, filt)
        if not rows:
            continue
        front = _pareto(rows)
        fronts[name] = (front, rows)
        s = np.array([r['bytes'] for r in front]) / 1000
        k = np.array([r['kl'] for r in front]); sd = np.array([r['kl_sd'] for r in front])
        ax.plot(s, k, ls, marker='o', color=color, lw=2, ms=4, label=name)
        ax.fill_between(s, np.maximum(k - sd, k * 0.05), k + sd, color=color, alpha=0.18, lw=0)
    ax.set_xscale('log'); ax.set_yscale('log')
    ticks = [0.3, 0.5, 1, 2, 3, 5, 10, 15, 20, 30]
    ax.set_xticks(ticks); ax.set_xticklabels([str(t) for t in ticks]); ax.minorticks_off()
    ax.set_yticks([10.0 ** p for p in range(-7, 0)])
    ax.set_xlabel('Encoded model size (KB, LZMA, decoded and checked)')
    ax.set_ylabel('Mean KL(teacher || student), held-out QF states')
    ax.set_title(f'Pareto fronts, {len(mine)} seeds, mean +/- std band', fontsize=10, loc='left')
    ax.grid(True, which='major', color='#e6e6e6', lw=0.8); ax.set_axisbelow(True)
    for sp_ in ('top', 'right'):
        ax.spines[sp_].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc='lower left')
    fig.tight_layout()
    png = os.path.join(HERE, 'rules_residual_size_vs_kl.png')
    fig.savefig(png)
    print(png)
    print('\n### Pareto points (mean over seeds)\n')
    print('| method | variant | LZMA bytes | AC est. | eval KL (± std) | tour KL | p99 abs Δp | max abs Δlogit | tour log-loss Δ |')
    print('|---|---|---|---|---|---|---|---|---|')
    for name, (front, _) in fronts.items():
        for r in front:
            print(f"| {name} | {r['label']} | {r['bytes']:,.0f} | {r['ac']:,.0f} | {r['kl']:.2e} ± {r['kl_sd']:.1e} | "
                  f"{r['tkl']:.2e} | {100 * r['dp']:.2f} pp | {r['dz']:.2f} | {r['dll']:+.5f} ± {r['dll_sd']:.5f} |")
    print('\n### Size needed to reach a given mean eval KL (bytes, log-log interpolated on each front)\n')
    targets = [1e-2, 3e-3, 1e-3, 6e-4, 3e-4, 1.5e-4, 1e-4, 5e-5]
    print('| method | ' + ' | '.join(f'KL {t:.0e}' for t in targets) + ' |')
    print('|---|' + '---|' * len(targets))
    for name, (front, _) in fronts.items():
        print(f'| {name} | ' + ' | '.join(
            '—' if np.isnan(v := _size_at(front, t)) else f'{v:,.0f}' for t in targets) + ' |')


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-games', type=int, default=6000)
    ap.add_argument('--n-states', type=int, default=1_000_000)
    ap.add_argument('--cache', default=os.environ.get('KQ_COMPRESSION_CACHE', DEFAULT_CACHE))
    ap.add_argument('--out', default=None)
    ap.add_argument('--ns', default='50,100,200,500,1000,2000,3000')
    ap.add_argument('--resid-ns', default='50,100,200,500,1000,2000')
    ap.add_argument('--trees', default='5,10,20,40,80')
    ap.add_argument('--leaves', default='7,15,31')
    ap.add_argument('--distill-leaves', default='7,15,31,63')
    ap.add_argument('--distill-trees', default='5,10,20,40,80,160')
    ap.add_argument('--lrs', default='0.1,0.3')
    ap.add_argument('--codebooks', default='16,32,64,256')
    ap.add_argument('--resid-rankings', default='omp')
    ap.add_argument('--rankings', default='traffic,traffic_v2,omp')
    ap.add_argument('--no-distill', action='store_true')
    ap.add_argument('--append', action='store_true', help='add to the results already in --out')
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    out = args.out or os.path.join(HERE, f'results_rules_seed{args.seed}.json')
    ns = [int(x) for x in args.ns.split(',')]
    resid_ns = [int(x) for x in args.resid_ns.split(',') if x]
    tgrid = [int(x) for x in args.trees.split(',')]
    lgrid = [int(x) for x in args.leaves.split(',')]
    lrs = [float(x) for x in args.lrs.split(',')]
    Ks = [int(x) for x in args.codebooks.split(',')]
    T0 = time.time()

    print('Loading data + teacher...')
    data = H.prepare_data(args.cache, args.seed, args.n_games, args.n_states)
    S = Sets(data, args.seed)
    del data
    view = View(S)
    tour = S.sets['tour']
    q = tour['p']; y = tour['y'].astype(np.float64)
    teacher_ref = dict(
        tour_logloss=float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))),
        tour_brier=float(np.mean((q - y) ** 2)), tour_auc=float(roc_auc_score(y, q)),
        n_train=int(len(S.sets['train']['z'])), n_val=int(len(S.sets['val']['z'])),
        n_eval=int(len(S.sets['eval']['z'])), n_tour=int(len(tour['z'])))
    print(f'Teacher: {teacher_ref}  ({time.time() - T0:.0f}s)')
    results: list[dict] = []
    if args.append and os.path.exists(out):
        with open(out) as fh:
            prev = json.load(fh)
        results = prev['results']
        meta_args = prev['args']
        meta_args.setdefault('extra_runs', []).append(vars(args))
    else:
        meta_args = vars(args)

    def score(student: Student, label: str, step: str, **params) -> None:
        f, lv = student.f32()
        r = H.evaluate(view, f, f'{label} f32', step, dict(params, leaves_mode='f32', _leaf_vals=lv))
        results.append(r)
        for K in Ks:
            f, lv, k = student.codebook(K, args.seed)
            r = H.evaluate(view, f, f'{label} K={K}', step, dict(params, leaves_mode='code', K=K, _leaf_vals=lv))
            results.append(r)
        with open(out, 'w') as fh:
            json.dump(dict(args=meta_args, teacher=teacher_ref, results=results), fh, indent=1)

    # ---- rule ranking
    t0 = time.time()
    G, b, sw, swz = leaf_gram(S)
    print(f'Leaf Gram matrix: {time.time() - t0:.0f}s')
    traffic = np.diag(G).copy()
    rankings = {
        'traffic': np.argsort(-traffic, kind='stable'),
        'traffic_v2': np.argsort(-traffic * S.leaf_values ** 2, kind='stable'),
        'omp': omp_order(G, b, sw, swz, max(ns), ns),
    }
    zw = S.sets['train']['w'] @ S.sets['train']['z'] ** 2

    def fit_rules(rk: str, N: int):
        sel = np.sort(rankings[rk][:N])
        b0, beta_s = ls_fit(G, b, sw, swz, sel)
        beta = np.zeros(len(S.leaf_values)); beta[sel] = beta_s
        # weighted SSE on fit-train from the Gram matrix (sanity / reporting)
        sse = zw - 2 * (b0 * swz + beta_s @ b[sel]) + (b0 * b0 * sw + 2 * b0 * (np.diag(G)[sel] @ beta_s)
                                                       + beta_s @ G[np.ix_(sel, sel)] @ beta_s)
        return b0, beta, float(sse)

    rule_fits: dict[tuple[str, int], tuple] = {}
    print('Rules only (linear comb):')
    for rk in args.rankings.split(','):
        for N in ns:
            b0, beta, sse = fit_rules(rk, N)
            rule_fits[(rk, N)] = (b0, beta)
            print(f'  {rk} N={N}: weighted SSE/2 (2nd-order KL, train) = {sse / 2 / len(S.sets["train"]["z"]):.3e}')
            st = Student(S, beta, b0, [], {})
            score(st, f'5a rules {rk} N={N}', '5a-rules', ranking=rk, n_rules=N,
                  n_rule_trees=len(st.rule_trees))
    del G
    print(f'  rules done ({time.time() - T0:.0f}s)')

    # ---- residual GBDT on top of the rules, and plain distillation
    ds = dataset(S)
    inits = ([] if args.no_distill else [('distill', 0, None)]) + [(rk, N, rule_fits[(rk, N)])
                                      for rk in args.resid_rankings.split(',') for N in resid_ns]
    for rk, N, fit in inits:
        if fit is None:  # distillation: constant init = weighted-LS intercept
            b0, beta = swz / sw, np.zeros(len(S.leaf_values))
            Ls, Ts = [int(x) for x in args.distill_leaves.split(',')], [int(x) for x in args.distill_trees.split(',')]
        else:
            b0, beta = fit
            Ls, Ts = lgrid, tgrid
        b0_32 = float(np.float32(b0))
        rv = beta.astype(np.float32).astype(np.float64)
        init = {name: b0_32 + S.rule_logit(name, rv) for name in ('train', 'val', 'eval', 'tour')}
        for L in Ls:
            t0 = time.time()
            best = train_residual(S, ds, init['train'], init['val'], L, lrs, Ts, args.seed)
            print(f'  [{rk} N={N}] L={L}: trained {len(lrs)} boosters ({time.time() - t0:.0f}s); '
                  + ', '.join(f'T={T}: lr={best[T][1]} valKL={best[T][2]:.2e}' for T in Ts))
            leaf_cache: dict[int, dict] = {}
            for T in Ts:
                bst, lr, vkl = best[T]
                if id(bst) not in leaf_cache:
                    leaf_cache[id(bst)] = {name: bst.predict(S.sets[name]['X'], pred_leaf=True).astype(np.int16)
                                           for name in ('train', 'eval', 'tour')}
                lc = leaf_cache[id(bst)]
                trees = booster_trees(bst, T)
                st = Student(S, beta, b0_32, trees, {k: v[:, :T] for k, v in lc.items()})
                if fit is None:
                    score(st, f'5a distill L={L} T={T}', '5a-distill', ranking='none', n_rules=0,
                          res_leaves=L, res_trees=T, lr=lr, val_kl=vkl, n_rule_trees=0)
                else:
                    score(st, f'5a rules {rk} N={N} +resid L={L} T={T}', '5a-rules+resid', ranking=rk,
                          n_rules=N, res_leaves=L, res_trees=T, lr=lr, val_kl=vkl,
                          n_rule_trees=len(st.rule_trees))
            del leaf_cache
        print(f'  done {rk} N={N} ({time.time() - T0:.0f}s)')
    print(f'Wrote {out} ({time.time() - T0:.0f}s total)')


if __name__ == '__main__':
    if '--report' in sys.argv:
        report()
    else:
        main()

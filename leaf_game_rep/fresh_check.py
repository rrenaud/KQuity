#!/usr/bin/env python3
"""Confirm the leaf-feature gains on data none of the arm selection touched.

Same classifier training data as combos.py (minus any 2026 holdout games). Thresholds are set on the
2026 late-tournament holdout (1,239 games, wide set); pass rates are measured on fresh 2026 unfiltered
games (shards 10x2/10x3, 11x2/11x3) and on the original X02/X03 eval shards.

Two views:
  per-seed : 10 seeds, paired delta vs Q, mean +- SE (training noise only)
  ensemble : average the 10 seeds' predictions per arm, then a paired bootstrap over tournament AND
             unfiltered eval games (2,000 resamples) for the delta's 95% interval (eval-sample noise)

usage: python leaf_game_rep/fresh_check.py [leaf_cache_dir] [tag]
  leaf_cache_dir defaults to cache_early (preferred win-prob model); pass another extract_early.py
  output (e.g. cache_leak) to rebuild S*/T from a different win-prob model.
"""
import glob
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import scipy.sparse as sp
import sklearn.metrics
import sklearn.model_selection
from sklearn.decomposition import TruncatedSVD

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment import PARAMS, N, HERE  # noqa: E402

LEAF_DIR = os.path.join(HERE, sys.argv[1] if len(sys.argv) > 1 else 'cache_early')
TAG = sys.argv[2] if len(sys.argv) > 2 else 'preferred'
K = 32
W = ['Lt', 'exp30', 'exp60', 'lin']
SETS = ['unf_train', 'logged_in', 'unf_eval', 'unf_fresh', 'tournament', 'tourn2026']
ARMS = os.environ['ARMS'].split(',') if os.environ.get('ARMS') else \
    ['Q', 'Q+T', 'Q+SLt', 'Q+Sexp60', 'Q+T+Sexp60', 'Q+T+Slin', 'Q+T+SLt+Sexp30']
# Internal-node shares: N<w> = share of the game's weighted time whose states pass through each internal
# node (= sum of the leaf shares beneath it). NODE_W lists the weightings to build them for; NODE_MODEL is
# the win-prob model whose tree structure maps leaves to nodes.
NODE_W = [w for w in os.environ.get('NODE_W', '').split(',') if w]
# Square-root (Hellinger) variants: H<w> = sqrt(leaf shares), HN<w> = sqrt(node shares), taken before the SVD.
SQRT_W = [w for w in os.environ.get('SQRT_W', '').split(',') if w]
NODE_MODEL = os.environ.get('NODE_MODEL', os.path.join(os.path.dirname(HERE), 'current_preferred_model.mdl'))


def leaf_to_node_matrix(model_path):
    """Sparse (total leaves x total internal nodes) 0/1 matrix: leaf is under node."""
    import lightgbm as lgb
    rows, cols = [], []
    leaf_off = node_off = 0
    for t in lgb.Booster(model_file=model_path).dump_model()['tree_info']:
        def walk(n, anc):
            if 'leaf_index' in n:
                for a in anc:
                    rows.append(leaf_off + n['leaf_index']); cols.append(node_off + a)
                return
            anc = anc + [n['split_index']]
            walk(n['left_child'], anc); walk(n['right_child'], anc)
        walk(t['tree_structure'], [])
        leaf_off += t['num_leaves']; node_off += t['num_leaves'] - 1
    return sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(leaf_off, node_off))
SEEDS = 10


def load(name):
    parts = []
    for f in sorted(glob.glob(os.path.join(LEAF_DIR, name, '*.npz'))):
        z = np.load(f); shp = tuple(z['shape'])
        m = np.load(os.path.join(HERE, 'cache', name, os.path.basename(f)))
        assert (m['game_ids'] == z['game_ids']).all()
        d = {'gid': z['game_ids'], 'Q': m['Q'], 'T': z['traj'] if 'traj' in z else m['traj']}
        for w in W:  # older cache_early files lack Lt: take it from the main cache
            src = z if f'{w}_data' in z else m
            d[w] = sp.csr_matrix((src[f'{w}_data'], src[f'{w}_indices'], src[f'{w}_indptr']), shape=shp)
        parts.append(d)
    return {k: (sp.vstack([p[k] for p in parts]).tocsr() if k in W
                else np.concatenate([p[k] for p in parts])) for k in parts[0]}


def main():
    D = {n: load(n) for n in SETS}
    hold = np.r_[D['tournament']['gid'], D['tourn2026']['gid']]
    for n in ['unf_train', 'logged_in']:
        keep = np.flatnonzero(~np.isin(D[n]['gid'], hold))[:N]
        D[n] = {k: v[keep] for k, v in D[n].items()}
    print({n: len(d['gid']) for n, d in D.items()}, flush=True)
    if NODE_W:
        M = leaf_to_node_matrix(NODE_MODEL)
        print('leaf->node matrix', M.shape, 'nnz', M.nnz, flush=True)
        for d in D.values():
            for w in NODE_W:
                d['N' + w] = (d[w] @ M).tocsr()
    for d in D.values():
        for w in SQRT_W:
            d['H' + w] = d[w].sqrt()
            if w in NODE_W:
                d['HN' + w] = d['N' + w].sqrt()
    extra = ['N' + w for w in NODE_W] + ['H' + w for w in SQRT_W] + \
        ['HN' + w for w in SQRT_W if w in NODE_W]
    for w in W + extra:
        svd = TruncatedSVD(K, random_state=0).fit(sp.vstack([D['unf_train'][w], D['logged_in'][w]]))
        for d in D.values():
            if w in W:  # raw leaf shares -> S<w>; extra matrices keep their own name
                d['S' + w] = svd.transform(d[w]).astype(np.float32)
                del d[w]
            else:
                d[w] = svd.transform(d[w]).astype(np.float32)

    def X(d, arm):
        return np.hstack([d[b] for b in arm.split('+')])

    y = np.r_[np.zeros(N), np.ones(N)]
    evals = ['tourn2026', 'unf_fresh', 'unf_eval', 'tournament']
    pred = {a: {e: [] for e in evals} for a in ARMS}
    auc = {a: [] for a in ARMS}
    for seed in range(SEEDS):
        tr, va = sklearn.model_selection.train_test_split(np.arange(2 * N), test_size=0.2,
                                                          random_state=seed, stratify=y)
        for arm in ARMS:
            Xa = np.vstack([X(D['unf_train'], arm), X(D['logged_in'], arm)])
            dtr = lgb.Dataset(Xa[tr], y[tr])
            m = lgb.train(dict(PARAMS, seed=seed), dtr, 500,
                          valid_sets=[lgb.Dataset(Xa[va], y[va], reference=dtr)],
                          callbacks=[lgb.early_stopping(20, verbose=False)])
            auc[arm].append(sklearn.metrics.roc_auc_score(y[va], m.predict(Xa[va])))
            for e in evals:
                pred[arm][e].append(m.predict(X(D[e], arm)))
        print('seed', seed, flush=True)

    def unf_pass(st, su, rec):
        return float((su >= np.percentile(st, 100 * (1 - rec))).mean())

    out = {'tag': TAG, 'per_seed': {}, 'ensemble': {}}
    rng = np.random.default_rng(0)
    nt, nf, ne = (len(D[e]['gid']) for e in ['tourn2026', 'unf_fresh', 'unf_eval'])
    boots = [(rng.integers(0, nt, nt), rng.integers(0, nf, nf), rng.integers(0, ne, ne)) for _ in range(2000)]
    print(f'\n[{TAG}] anchor = 2026 tournament ({nt}); unf_fresh = {nf} 2026 games; unf_eval = {ne}')
    print('per-seed (10 seeds): mean, and paired delta vs Q in pp +- SE')
    hdr = f"{'arm':<16} {'valAUC':>7}" + ''.join(f' {c:>19}' for c in
                                                 ['fresh@99', 'fresh@95', 'old-eval@99', 'old-eval@95'])
    print(hdr)
    for arm in ARMS:
        row, rec = f'{arm:<16} {np.mean(auc[arm]):>7.4f}', {}
        for ue, r in [('unf_fresh', .99), ('unf_fresh', .95), ('unf_eval', .99), ('unf_eval', .95)]:
            v = np.array([unf_pass(st, su, r) for st, su in zip(pred[arm]['tourn2026'], pred[arm][ue])])
            b = np.array([unf_pass(st, su, r) for st, su in zip(pred['Q']['tourn2026'], pred['Q'][ue])])
            dd = (v - b) * 100
            rec[f'{ue}@{int(r*100)}'] = [v.mean(), dd.mean(), dd.std(ddof=1) / np.sqrt(SEEDS)]
            row += f' {v.mean()*100:6.2f}% {dd.mean():+5.2f}±{rec[f"{ue}@{int(r*100)}"][2]:.2f}'
        out['per_seed'][arm] = rec
        print(row)
    print('\nensemble of 10 seeds: pass rate, delta vs Q in pp [95% paired bootstrap over eval games]')
    print(f"{'arm':<16} {'tAUC26':>7}" + ''.join(f' {c:>26}' for c in ['fresh@99', 'fresh@95', 'old-eval@95']))
    E = {a: {e: np.mean(pred[a][e], axis=0) for e in evals} for a in ARMS}
    for arm in ARMS:
        st, sf = E[arm]['tourn2026'], E[arm]['unf_fresh']
        tauc = sklearn.metrics.roc_auc_score(np.r_[np.zeros(len(sf)), np.ones(len(st))], np.r_[sf, st])
        row, rec = f'{arm:<16} {tauc:>7.4f}', {'tauc_fresh': tauc}
        for ue, ui, r in [('unf_fresh', 1, .99), ('unf_fresh', 1, .95), ('unf_eval', 2, .95)]:
            v = unf_pass(st, E[arm][ue], r) - unf_pass(E['Q']['tourn2026'], E['Q'][ue], r)
            bs = [unf_pass(st[bt], E[arm][ue][bf if ui == 1 else be], r)
                  - unf_pass(E['Q']['tourn2026'][bt], E['Q'][ue][bf if ui == 1 else be], r)
                  for bt, bf, be in boots]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            rec[f'{ue}@{int(r*100)}'] = [unf_pass(st, E[arm][ue], r), v, lo, hi]
            row += f' {unf_pass(st, E[arm][ue], r)*100:6.2f}% {v*100:+5.2f} [{lo*100:+5.2f},{hi*100:+5.2f}]'
        out['ensemble'][arm] = rec
        print(row)
    json.dump(out, open(os.path.join(HERE, f'results_fresh_{TAG}.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()

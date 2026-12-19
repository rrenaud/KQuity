#!/usr/bin/env python3
"""The LightGBM teacher (current_preferred_model.mdl) and its per-state targets.

teacher_arrays(booster, X) gives, per state:
  teacher_logit  raw score (predict(raw_score=True))
  leaves         leaf index in each of the 100 trees (predict(pred_leaf=True)), uint8
  contrib        each tree's leaf value, float16; contrib.sum(1) == teacher_logit (LightGBM folds the
                 initial score into tree 0, so there is no separate init term; INIT_SCORE = 0)

build_oof: the cross-fitted teacher. 5 game-level folds of the train split; each fold model is the
preferred recipe (90% state drop, symmetry augmentation, 100 leaves / 100 trees) trained on the other 4
folds and applied to its own fold (and the fold's swapped states). Eval splits and val get the mean of
the 5 fold models. Stored as teacher_logit_oof / contrib_oof (and *_oof_swap on train).

usage: python state_seq/teacher.py check   # sum identity on 10K random train states
       python state_seq/teacher.py oof     # build the cross-fitted teacher on an existing cache
"""
import os
import sys

import lightgbm as lgb
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO); sys.path.insert(0, HERE)

# Pinned to the model state_seq's caches (teacher logits, leaves, SVD/embeddings) were built from.
# current_preferred_model.mdl was retrained on 2026-12-18 (berries_avail fixes); using it here would
# silently mix teachers with the cached data.  Rebuild the caches before switching this.
TEACHER = os.path.join(REPO, 'model_experiments/combined_li_qf/qf_200k_symaug_100l_100t.mdl')
N_TREES = 100
N_LEAVES = 100
INIT_SCORE = 0.0
OOF_FOLDS = 5
PREFERRED_PARAMS = {'num_leaves': 100, 'objective': 'binary', 'metric': 'binary_logloss', 'boosting': 'gbdt',
                    'verbose': -1}


def default_threads():
    return min(os.cpu_count() or 1, 16)  # LightGBM deadlocks with default threads on the 256-CPU box


def load_teacher(path=TEACHER, n_trees=N_TREES):
    """n_trees=None skips the tree-count check (size-matched teachers from scaling.py are smaller)."""
    b = lgb.Booster(model_file=path)
    assert b.num_feature() == 52, b.num_feature()
    assert n_trees is None or b.num_trees() == n_trees, b.num_trees()
    return b


def leaf_value_table(b):
    """(n_trees, max_leaves) float64 leaf values; table[t, leaf_index]."""
    d = b.dump_model()
    nl = [t['num_leaves'] for t in d['tree_info']]
    assert max(nl) <= 256, 'leaf indices must fit uint8'
    tab = np.zeros((len(nl), max(nl)))
    for t, n in enumerate(nl):
        for leaf in range(n):
            tab[t, leaf] = b.get_leaf_output(t, leaf)
    return tab


def split_thresholds(b, n_features=52):
    """Sorted unique split thresholds per feature, from the teacher's trees (for PLE bins)."""
    out = [set() for _ in range(n_features)]

    def walk(node):
        if 'split_feature' in node:
            out[node['split_feature']].add(float(node['threshold']))
            walk(node['left_child']); walk(node['right_child'])
    for t in b.dump_model()['tree_info']:
        walk(t['tree_structure'])
    return [np.array(sorted(s)) for s in out]


def contrib_from_leaves(leaves, table):
    return table[np.arange(table.shape[0])[None, :], leaves.astype(np.int64)]


def teacher_arrays(b, X, threads=None, block=1_000_000, table=None):
    threads = threads or default_threads()
    table = leaf_value_table(b) if table is None else table
    n = len(X)
    logit = np.empty(n, np.float32); leaves = np.empty((n, b.num_trees()), np.uint8)
    contrib = np.empty((n, b.num_trees()), np.float16)
    for s in range(0, n, block):
        Xb = X[s:s + block]
        logit[s:s + block] = b.predict(Xb, raw_score=True, num_threads=threads)
        lf = b.predict(Xb, pred_leaf=True, num_threads=threads)
        leaves[s:s + block] = lf
        contrib[s:s + block] = contrib_from_leaves(lf, table)
    return {'teacher_logit': logit, 'leaves': leaves, 'contrib': contrib}


def check_sum_identity(b, X, n=10_000, seed=0, tol=1e-3):
    """Max |sum of per-tree leaf values + INIT_SCORE - raw score| on n random states (exact float64 lookup)."""
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(X), size=min(n, len(X)), replace=False))
    Xs = np.asarray(X[idx])
    raw = b.predict(Xs, raw_score=True, num_threads=default_threads())
    lf = b.predict(Xs, pred_leaf=True, num_threads=default_threads())
    err = np.abs(contrib_from_leaves(lf, leaf_value_table(b)).sum(1) + INIT_SCORE - raw).max()
    assert err < tol, err
    return float(err)


def _fold_of_games(n_games, seed=0):
    return np.random.default_rng(seed).permutation(n_games) % OOF_FOLDS


def build_oof(cache, threads=None, seed=0, num_leaves=N_LEAVES, num_trees=N_TREES):
    """Cross-fitted teacher: out-of-fold targets on train, fold-mean on every other split."""
    from build_data import SPLITS, load_split
    from symmetry import swap_teams
    threads = threads or default_threads()
    tr = load_split('train', ['game_offsets', 'features', 'labels'], out=cache)
    off = np.asarray(tr['game_offsets']); X = np.asarray(tr['features']); y = np.asarray(tr['labels'])
    fold_g = _fold_of_games(len(off) - 1, seed)
    fold = np.repeat(fold_g, np.diff(off))
    keep = np.random.default_rng(seed + 1).random(len(y)) >= 0.9  # 90% state drop
    n = len(y)
    oof = {k: (np.empty(n, np.float32), np.empty((n, num_trees), np.float16)) for k in ('', '_swap')}
    others = {}
    for f in range(OOF_FOLDS):
        m = keep & (fold != f)
        Xs, ys = swap_teams(X[m], y[m])
        b = lgb.train(dict(PREFERRED_PARAMS, num_leaves=num_leaves, seed=seed + f, num_threads=threads),
                      lgb.Dataset(np.vstack([X[m], Xs]), np.r_[y[m], ys]), num_boost_round=num_trees)
        tab = leaf_value_table(b)
        held = np.flatnonzero(fold == f)
        for suffix, Xh in (('', X[held]), ('_swap', swap_teams(X[held], y[held])[0])):
            r = teacher_arrays(b, Xh, threads, table=tab)
            oof[suffix][0][held] = r['teacher_logit']; oof[suffix][1][held] = r['contrib']
        for name in SPLITS:
            if name == 'train':
                continue
            Xo = np.asarray(load_split(name, ['features'], out=cache)['features'])
            r = teacher_arrays(b, Xo, threads, table=tab)
            acc = others.setdefault(name, [np.zeros(len(Xo)), np.zeros((len(Xo), num_trees))])
            acc[0] += r['teacher_logit'] / OOF_FOLDS; acc[1] += r['contrib'].astype(np.float64) / OOF_FOLDS
        print(f'oof fold {f}: trained on {m.sum() * 2} states', flush=True)
    d = os.path.join(cache, 'train')
    for suffix, (lg, ct) in oof.items():
        np.save(os.path.join(d, f'teacher_logit_oof{suffix}.npy'), lg)
        np.save(os.path.join(d, f'contrib_oof{suffix}.npy'), ct)
    for name, (lg, ct) in others.items():
        np.save(os.path.join(cache, name, 'teacher_logit_oof.npy'), lg.astype(np.float32))
        np.save(os.path.join(cache, name, 'contrib_oof.npy'), ct.astype(np.float16))


if __name__ == '__main__':
    from build_data import CACHE, load_split
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'check'
    if cmd == 'check':
        b = load_teacher()
        tr = load_split('train', ['features', 'teacher_logit', 'contrib'])
        print('exact lookup max error:', check_sum_identity(b, tr['features']))
        idx = np.random.default_rng(0).choice(len(tr['teacher_logit']), 10_000, replace=False)
        idx.sort()
        err16 = np.abs(np.asarray(tr['contrib'][idx], np.float64).sum(1) + INIT_SCORE - tr['teacher_logit'][idx])
        print(f'stored float16 contrib: max error {err16.max():.2e}, mean {err16.mean():.2e}')
    elif cmd == 'oof':
        build_oof(CACHE)

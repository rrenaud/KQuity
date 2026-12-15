#!/usr/bin/env python3
"""Does growing a big forest and pruning it beat training a small one directly, at equal bytes?

"Pruned": the Ren sibling-merge students of current_preferred_model.mdl (model_compression/
ren_models/, 52 features), already scored on the time-split test set by scaling_timesplit/run.py.

"Direct": small models trained straight on game outcomes (52 features, no teacher), on the same
full time-split train pool (scaling_timesplit, seed 0: games before 2026-05-01, 90% of states
dropped, symmetry augmented), with early stopping on the May-June validation set:
  * LightGBM, num_leaves in LEAVES, lr 0.1;
  * CatBoost (oblivious trees), depth in DEPTHS, lr 0.1.
Each run is truncated at several tree counts and encoded to real bytes with the same codecs as
the compression study: forest_codec for LightGBM, catboost_distill.encode for CatBoost, with
float32 leaves or a K-value codebook (traffic-weighted k-means, then a least-squares refit of the
K values to the model's own logits, weight p(1-p)). Every blob is decoded and checked against
the scored predictions.

Scored on the time-split test set (games from 2026-07-01), all states, symmetry augmented,
minus the games in the Ren seed-0 fit set, as log-loss minus current_preferred_model's, with a
game-level paired bootstrap.

    python model_compression/direct_small.py train      # trains, encodes, scores
    python model_compression/direct_small.py analyze    # bootstrap + table + plot
"""

import argparse
import gc
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scaling_timesplit'))

import run as ST  # noqa: E402  (scaling_timesplit/run.py)
from model_compression import forest_codec as fc  # noqa: E402
from model_compression import catboost_distill as CBD  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ST.SCRATCH, 'direct_small')
LEAVES = [4, 8, 16, 31, 63]
DEPTHS = [4, 6]
CHECKS = [10, 20, 40, 80, 160, 320, 640, 1280]
KS = [32, 64]
MAX_TREES = {'lgb': 2000, 'cb': 1500}
NF = 52


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def ls_refit(hit: np.ndarray, K: int, z: np.ndarray) -> tuple[np.ndarray, float]:
    """Weighted LS for K codebook values + bias: z ~ sum_t cb[hit[:, t]] + b, weight p(1-p)."""
    n, T = hit.shape
    w = sigmoid(z) * (1 - sigmoid(z))
    G = np.zeros((K + 1, K + 1)); r = np.zeros(K + 1)
    for lo in range(0, n, 20_000):
        h = hit[lo:lo + 20_000]; m = len(h)
        A = np.bincount((np.arange(m)[:, None] * (K + 1) + h).ravel(), minlength=m * (K + 1)
                        ).reshape(m, K + 1).astype(np.float64)
        A[:, K] = 1.0
        Aw = A * w[lo:lo + m, None]
        G += Aw.T @ A; r += Aw.T @ z[lo:lo + m]
    sol, *_ = np.linalg.lstsq(G, r, rcond=None)
    return sol[:K], float(sol[K])


def kmeans(vals: np.ndarray, weight: np.ndarray, K: int) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.cluster import KMeans
    uniq = np.unique(vals)
    if len(uniq) <= K:
        return np.searchsorted(uniq, vals), uniq
    km = KMeans(n_clusters=K, n_init=4, random_state=0).fit(vals.reshape(-1, 1), sample_weight=weight + 1e-9)
    order = np.argsort(km.cluster_centers_.ravel())
    rank = np.empty(K, np.int64); rank[order] = np.arange(K)
    return rank[km.labels_], km.cluster_centers_.ravel()[order]


# ---------------------------------------------------------------- LightGBM

def lgb_variants(path: str, best: int, Xcal: np.ndarray, Xte: np.ndarray, tag: str) -> list[dict]:
    """Truncate at each checkpoint <= best (plus best), encode f32 / codebook, score test."""
    import lightgbm as lgb
    bst = lgb.Booster(model_file=path)
    trees = fc.parse_lgb_model(path)
    Ts = sorted({t for t in CHECKS if t < best} | {best})
    Tmax = Ts[-1]
    trees = trees[:Tmax]
    nl = np.array([len(t.leaf_value) for t in trees])
    off = np.concatenate([[0], np.cumsum(nl)[:-1]])
    vals = np.concatenate([np.asarray(t.leaf_value, np.float64) for t in trees])
    cal_leaf = bst.predict(Xcal, pred_leaf=True, num_iteration=Tmax).astype(np.int32) + off.astype(np.int32)
    out = []
    for T in Ts:
        nleaf = int(nl[:T].sum())
        sub = trees[:T]
        per_tree = lambda keys: [list(keys[off[t]:off[t] + nl[t]]) for t in range(T)]  # noqa: E731
        variants = []
        # float32 leaves
        v32 = vals[:nleaf].astype(np.float32).astype(np.float64)
        f = fc.build_forest(sub, per_tree(v32), fc.LEAF_F32, None, 0.0, drop_constant_trees=False)
        variants.append(('f32', f, v32, 0.0))
        # codebooks, refit against the truncated model's own logits on the calibration rows
        hit_all = cal_leaf[:, :T]
        zc = v32[hit_all].sum(1)
        traffic = np.bincount(hit_all.ravel(), minlength=nleaf).astype(np.float64)
        for K in KS:
            codes, cb0 = kmeans(vals[:nleaf], traffic, K)
            Kc = len(cb0)
            cb, b = ls_refit(codes[hit_all], Kc, zc)
            cb32 = cb.astype(np.float32)
            f = fc.build_forest(sub, per_tree([int(c) for c in codes]), fc.LEAF_CODE, cb32,
                                float(np.float32(b)), drop_constant_trees=False)
            variants.append((f'K={K}', f, cb32[codes].astype(np.float64), float(np.float32(b))))
        Z = [np.empty(len(Xte), np.float32) for _ in variants]
        CH = max(20_000, min(400_000, 40_000_000 // T))
        for lo in range(0, len(Xte), CH):
            lid = bst.predict(Xte[lo:lo + CH], pred_leaf=True, num_iteration=T).astype(np.int32) + off[:T].astype(np.int32)
            for j, (_, _, leafvals, b) in enumerate(variants):
                Z[j][lo:lo + CH] = leafvals[lid].sum(1) + b
            del lid
        for (vname, f, leafvals, b), z in zip(variants, Z):
            blob, st = fc.encode(f)
            dec = fc.decode(blob)
            name = f'{tag}_T{T}_{vname}'
            idx = np.arange(0, len(Xte), 379)
            err = float(np.abs(dec.predict_raw(Xte[idx]) - z[idx]).max())
            assert err < 1e-4, (name, err)
            np.save(os.path.join(OUT, name + '.npy'), z)
            out.append(dict(name=name, family='lgb', leaves=int(tag.split('L')[1]), T=T, leaf=vname,
                            bytes=len(blob), n_leaves=nleaf, verify_err=err))
            print(f'  {name}: {len(blob):,} B (check {err:.1e})', flush=True)
    return out


def train_lgb(L: int, X, y, Xv, yv) -> tuple[str, int]:
    import lightgbm as lgb
    path = os.path.join(OUT, f'lgbL{L}.mdl')
    meta = path + '.json'
    if os.path.exists(meta):
        return path, json.load(open(meta))['best']
    params = dict(objective='binary', learning_rate=0.1, num_leaves=L, min_data_in_leaf=100,
                  feature_fraction=1.0, bagging_fraction=1.0, verbose=-1, num_threads=4, seed=0)
    dtr = lgb.Dataset(X, y.astype(np.float32), free_raw_data=False)
    dv = lgb.Dataset(Xv, yv.astype(np.float32), reference=dtr)
    t0 = time.time()
    bst = lgb.train(params, dtr, MAX_TREES['lgb'], valid_sets=[dv],
                    callbacks=[lgb.early_stopping(100, verbose=False)])
    best = int(bst.best_iteration or MAX_TREES['lgb'])
    bst.save_model(path, num_iteration=best)
    json.dump(dict(best=best, val=bst.best_score['valid_0']['binary_logloss'], train_s=time.time() - t0),
              open(meta, 'w'))
    print(f'lgb L={L}: best {best} trees, val {bst.best_score["valid_0"]["binary_logloss"]:.5f} '
          f'({time.time() - t0:.0f}s)', flush=True)
    return path, best


# ---------------------------------------------------------------- CatBoost

def train_cb(d: int, X, y, Xv, yv) -> tuple[str, int]:
    from catboost import CatBoostClassifier
    path = os.path.join(OUT, f'cbD{d}.cbm')
    meta = path + '.json'
    if os.path.exists(meta):
        return path, json.load(open(meta))['best']
    t0 = time.time()
    clf = CatBoostClassifier(loss_function='Logloss', depth=d, learning_rate=0.1, iterations=MAX_TREES['cb'],
                             od_type='Iter', od_wait=100, use_best_model=True, thread_count=4, random_seed=0,
                             verbose=False, allow_writing_files=False)
    clf.fit(X, y, eval_set=(Xv, yv))
    clf.save_model(path)
    best = int(clf.tree_count_)
    json.dump(dict(best=best, val=float(clf.get_best_score()['validation']['Logloss']), train_s=time.time() - t0),
              open(meta, 'w'))
    print(f'cb d={d}: {best} trees, val {clf.get_best_score()["validation"]["Logloss"]:.5f} '
          f'({time.time() - t0:.0f}s)', flush=True)
    return path, best


def cb_variants(path: str, best: int, Xcal: np.ndarray, Xte: np.ndarray, tag: str) -> list[dict]:
    from catboost import CatBoostClassifier
    clf = CatBoostClassifier(); clf.load_model(path)
    full = CBD.Oblivious(*CBD.load_catboost(clf))
    # sanity: extraction matches CatBoost
    idx = np.arange(0, len(Xte), 997)
    ref = clf.predict(Xte[idx], prediction_type='RawFormulaVal')
    assert np.abs(full.predict_raw(Xte[idx]) - ref).max() < 1e-4
    Ts = sorted({t for t in CHECKS if t < best} | {best})
    Tmax = Ts[-1]
    out, plans = [], []
    for T in Ts:
        m = full.head(T)
        zc = m.predict_raw(Xcal)
        variants = [('f32', 'f32', None, None, m.with_values(m.values.astype(np.float32).astype(np.float64), m.bias))]
        for K in KS:
            codes, cb, b = CBD.codebook_fit(m, Xcal, zc, K, 0)
            variants.append((f'K={K}', 'code', codes, cb, m.with_values(cb.astype(np.float64)[codes], b)))
        for vname, mode, codes, cb, mq in variants:
            blob, st = CBD.encode(mq, mode, codes, cb)
            plans.append((T, vname, mq, blob))
    Z = [np.empty(len(Xte), np.float32) for _ in plans]
    CH = 100_000
    for lo in range(0, len(Xte), CH):
        A = Xte[lo:lo + CH]
        idx = np.empty((len(A), Tmax), np.int16)
        for t in range(Tmax):
            idx[:, t] = full.leaf_index(A, t)
        for j, (T, vname, mq, blob) in enumerate(plans):
            Z[j][lo:lo + CH] = mq.values[np.arange(T)[None, :], idx[:, :T]].sum(1) + mq.bias
        del idx
    ii = np.arange(0, len(Xte), 379)
    for (T, vname, mq, blob), z in zip(plans, Z):
        dec = CBD.decode(blob)
        err = float(np.abs(dec.predict_raw(Xte[ii]) - z[ii]).max())
        assert err < 1e-4, (tag, T, vname, err)
        name = f'{tag}_T{T}_{vname}'
        np.save(os.path.join(OUT, name + '.npy'), z)
        out.append(dict(name=name, family='cb', depth=int(tag.split('D')[1]), T=T, leaf=vname,
                        bytes=len(blob), verify_err=err))
        print(f'  {name}: {len(blob):,} B (check {err:.1e})', flush=True)
    return out


# ---------------------------------------------------------------- driver

def train() -> None:
    os.makedirs(OUT, exist_ok=True)
    rec_path = os.path.join(OUT, 'variants.json')
    recs = json.load(open(rec_path)) if os.path.exists(rec_path) else []
    done_tags = {r['name'].split('_T')[0] for r in recs}
    games = ST.subset_games(0, ST.FULL)
    X, y, _ = ST.load_set('train_s0', games=games, sym=True, nfeat=NF)
    Xv, yv, _ = ST.load_set('val', sym=True, nfeat=NF)
    print(f'train {len(y):,} states, val {len(yv):,}', flush=True)
    jobs = [('lgb', L) for L in LEAVES] + [('cb', d) for d in DEPTHS]
    models = {}
    for fam, h in jobs:
        models[(fam, h)] = (train_lgb if fam == 'lgb' else train_cb)(h, X, y, Xv, yv)
        gc.collect()
    del X, y
    gc.collect()
    rng = np.random.default_rng(0)
    Xcal = np.ascontiguousarray(Xv[np.sort(rng.choice(len(Xv), 100_000, replace=False))])
    del Xv, yv
    gc.collect()
    Xte, yte, gte = ST.load_set('test', sym=True, nfeat=NF)
    y_ref = np.load(os.path.join(ST.PREDS, 'y.npy')); g_ref = np.load(os.path.join(ST.PREDS, 'g.npy'))
    assert np.array_equal(yte, y_ref) and np.array_equal(gte, g_ref), 'test order differs from scaling_timesplit preds'
    for (fam, h), (path, best) in models.items():
        tag = f'lgbL{h}' if fam == 'lgb' else f'cbD{h}'
        if tag in done_tags:
            continue
        t0 = time.time()
        recs += (lgb_variants if fam == 'lgb' else cb_variants)(path, best, Xcal, Xte, tag)
        json.dump(recs, open(rec_path, 'w'), indent=1)
        print(f'{tag}: variants done ({time.time() - t0:.0f}s)', flush=True)


def analyze(n_boot: int) -> None:
    recs = json.load(open(os.path.join(OUT, 'variants.json')))
    ren_bytes = json.load(open(os.path.join(ST.PREDS, 'ren_bytes.json')))
    y_all = np.load(os.path.join(ST.PREDS, 'y.npy')).astype(np.float64)
    g_all = np.load(os.path.join(ST.PREDS, 'g.npy'))
    ren_fit = np.unique(np.load(ST.REN_FIT)['fit_g'])
    test_ids = ST.load_ids('test')
    tour = ST.load_ids('test_tournament')
    subsets = {'all': test_ids[~np.isin(test_ids, ren_fit)], 'tournament': tour[~np.isin(tour, ren_fit)]}
    entries = [dict(name=nm, family='ren', bytes=b, path=os.path.join(ST.PREDS, nm + '.npy'))
               for nm, b in ren_bytes.items()]
    entries += [dict(r, path=os.path.join(OUT, r['name'] + '.npy')) for r in recs]
    entries.append(dict(name='lgb52_full_s0 (100x100, direct)', family='ref', bytes=None,
                        path=os.path.join(ST.PREDS, 'lgb52_full_s0.npy')))
    res = dict(n_boot=n_boot, subsets={})
    for sname, sids in subsets.items():
        sel = np.isin(g_all, sids)
        y, g = y_all[sel], g_all[sel]
        ug, gi = np.unique(g, return_inverse=True)
        G = len(ug); n_g = np.bincount(gi, minlength=G).astype(np.float64)
        rng = np.random.default_rng(0)
        C = np.stack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(n_boot)]).astype(np.float64)
        den = C @ n_g

        def per_game(z):
            q = np.clip(sigmoid(z), 1e-12, 1 - 1e-12)
            return np.bincount(gi, weights=-(y * np.log(q) + (1 - y) * np.log(1 - q)), minlength=G)
        zp = np.load(os.path.join(ST.PREDS, 'preferred.npy'), mmap_mode='r')[sel].astype(np.float64)
        tp = per_game(zp)
        rows = []
        for e in entries:
            z = np.load(e['path'], mmap_mode='r')[sel].astype(np.float64)
            d = per_game(z) - tp
            bs = (C @ d) / den
            lo, hi = np.quantile(bs, [0.025, 0.975])
            rows.append(dict({k: v for k, v in e.items() if k != 'path'}, dll=float(d.sum() / n_g.sum()),
                             ci=[float(lo), float(hi)]))
        res['subsets'][sname] = dict(n_games=int(G), n_states=int(len(y)),
                                     preferred_logloss=float(tp.sum() / n_g.sum()), rows=rows)
        print(f'{sname}: {G} games; preferred log-loss {tp.sum() / n_g.sum():.5f}')
    json.dump(res, open(os.path.join(HERE, 'results_direct_small.json'), 'w'), indent=1)
    report(res)


def front(rows):
    out, best = [], np.inf
    for r in sorted(rows, key=lambda r: (r['bytes'], r['dll'])):
        if r['dll'] < best:
            out.append(r); best = r['dll']
    return out


def report(res) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fams = [('ren', 'Ren-pruned teacher (100x100 → fewer leaves)', '#ec4647', '-'),
            ('lgb', 'LightGBM trained small, directly on outcomes', '#257de0', '--'),
            ('cb', 'CatBoost trained small, directly on outcomes', '#008a17', '--')]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)
    md = ['# Prune a big forest, or train a small one?', '',
          'Generated by `direct_small.py`. Log-loss minus `current_preferred_model.mdl` on the time-split '
          'test set (games from 2026-07-01, minus Ren fit games), with 95% game-level paired bootstrap CIs. '
          'Each row is the best variant of that family at or below the size budget.', '']
    budgets = [2000, 3000, 4500, 5500, 7500, 10000, 14500, 19000, 25000]
    for ax, (sname, s) in zip(axes, res['subsets'].items()):
        rows = [r for r in s['rows'] if r['bytes']]
        ref = next(r for r in s['rows'] if r['family'] == 'ref')
        md += [f'## {sname} ({s["n_games"]:,} games; preferred log-loss {s["preferred_logloss"]:.5f})', '',
               f'Unpruned 100x100 LightGBM retrained directly on this split: {ref["dll"]:+.5f} '
               f'[{ref["ci"][0]:+.5f}, {ref["ci"][1]:+.5f}]', '',
               '| budget | ' + ' | '.join(f[1] for f in fams) + ' |', '|---|' + '---|' * len(fams)]
        for b in budgets:
            cells = []
            for fam, *_ in fams:
                ok = [r for r in rows if r['family'] == fam and r['bytes'] <= b]
                if not ok:
                    cells.append('—'); continue
                r = min(ok, key=lambda r: r['dll'])
                cells.append(f'{r["dll"]:+.5f} [{r["ci"][0]:+.5f}, {r["ci"][1]:+.5f}] '
                             f'<br>{r["name"]}, {r["bytes"] / 1000:.1f} KB')
            md.append(f'| ≤{b / 1000:g} KB | ' + ' | '.join(cells) + ' |')
        md.append('')
        for fam, lab, col, ls in fams:
            fr = front([r for r in rows if r['family'] == fam])
            if not fr:
                continue
            x = np.array([r['bytes'] for r in fr]) / 1000
            yv = np.array([r['dll'] for r in fr])
            lo = np.array([r['ci'][0] for r in fr]); hi = np.array([r['ci'][1] for r in fr])
            ax.fill_between(x, lo, hi, color=col, alpha=0.15, lw=0, step='post')
            ax.step(x, yv, where='post', color=col, ls=ls, lw=2, label=lab)
            ax.plot(x, yv, 'o', color=col, ms=3.5)
        ax.axhline(0, color='#666666', lw=1)
        ax.axhline(ref['dll'], color='#888888', lw=1, ls=':')
        ax.set_xscale('log'); ax.set_xlim(1.5, 60)
        ax.set_ylim(-0.003, 0.01)
        ax.set_xticks([2, 3, 5, 10, 20, 50]); ax.set_xticklabels(['2', '3', '5', '10', '20', '50']); ax.minorticks_off()
        ax.set_xlabel('Encoded model size (KB)')
        ax.set_ylabel('Log-loss minus preferred model (lower is better)')
        ax.set_title(f'{sname}: {s["n_games"]:,} games from 2026-07-01', fontsize=10, loc='left')
        ax.grid(True, color='#e6e6e6', lw=0.8); ax.set_axisbelow(True)
        for sp_ in ('top', 'right'):
            ax.spines[sp_].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8, loc='upper right')
    fig.tight_layout(); fig.savefig(os.path.join(HERE, 'direct_small.png')); plt.close(fig)
    open(os.path.join(HERE, 'direct_small.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['train', 'analyze'])
    ap.add_argument('--n-boot', type=int, default=1000)
    a = ap.parse_args()
    train() if a.cmd == 'train' else analyze(a.n_boot)


if __name__ == '__main__':
    main()

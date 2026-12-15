#!/usr/bin/env python3
"""Distill the teacher into CatBoost oblivious trees; size vs KL.

CatBoost trees are oblivious: depth d means d (feature, border) splits shared
by the whole level and 2^d leaves, so a tree costs d split ids plus 2^d leaf
values, with no topology to store. The student is trained on the teacher's
soft labels with CrossEntropy, which is exactly KL(teacher || student) up to a
constant. One long model per (depth, learning rate) is trained and truncated
to its first T trees for each size point.

Encoding (raw LZMA, same filters as forest_codec): magic, header (n trees,
depth, K, leaf mode, bias), per-feature sorted float32 border tables (only
borders used), codebook, then streams: split features (u8), border ranks (u8),
leaf payload (u8 code or f32). Borders are rounded down to float32, which is
exact for float32 inputs (x > b64 <=> x > b32_down). Each encoding is decoded
and its predictions checked against the scored logits on 20k eval and tour
rows (max abs diff < 1e-6) before it is reported.
"""

from __future__ import annotations

import argparse
import json
import lzma
import os
import struct
import sys
import tempfile
import time

import numpy as np
import numpy.typing as npt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import catboost as cb  # noqa: E402
import lightgbm as lgb  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from model_compression.forest_codec import f32_round_down, _LZMA_FILTERS  # noqa: E402
from model_compression.harness import MODEL, sigmoid, bernoulli_kl  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MAGIC = b'KQO1'


class Oblivious:
    """A truncated CatBoost model as arrays: feats/thr (T, d), values (T, 2^d)."""

    def __init__(self, feats: npt.NDArray, thr: npt.NDArray, values: npt.NDArray, bias: float,
                 dep: npt.NDArray):
        # Trees shallower than the max depth are padded with never-true splits
        # (threshold +inf) and their leaf values tiled, so indexing stays uniform.
        self.feats, self.thr, self.values, self.bias, self.dep = feats, thr, values, bias, dep

    def head(self, T: int) -> 'Oblivious':
        return Oblivious(self.feats[:T], self.thr[:T], self.values[:T], self.bias, self.dep[:T])

    def with_values(self, values: npt.NDArray, bias: float) -> 'Oblivious':
        return Oblivious(self.feats, self.thr, values, bias, self.dep)

    @property
    def depth(self) -> int:
        return self.feats.shape[1]

    def leaf_index(self, X: npt.NDArray[np.float32], t: int) -> npt.NDArray[np.int64]:
        idx = np.zeros(len(X), np.int64)
        for i in range(self.depth):
            idx |= (X[:, self.feats[t, i]] > self.thr[t, i]).astype(np.int64) << i
        return idx

    def predict_raw(self, X: npt.NDArray[np.float32], values: npt.NDArray | None = None) -> npt.NDArray[np.float64]:
        v = self.values if values is None else values
        out = np.full(len(X), self.bias, np.float64)
        for t in range(len(self.feats)):
            out += v[t][self.leaf_index(X, t)]
        return out


def load_catboost(model: cb.CatBoostClassifier) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, float]:
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, 'm.json')
        model.save_model(p, format='json')
        j = json.load(open(p))
    scale, bias = j['scale_and_bias'][0], j['scale_and_bias'][1][0]
    assert scale == 1, scale
    trees = j['oblivious_trees']
    dep = np.array([len(t['splits']) for t in trees], np.int64)
    d = int(dep.max())
    T = len(trees)
    feats = np.zeros((T, d), np.int64)
    thr = np.full((T, d), np.inf, np.float32)
    values = np.zeros((T, 1 << d), np.float64)
    for i, t in enumerate(trees):
        k = dep[i]
        feats[i, :k] = [s['float_feature_index'] for s in t['splits']]
        thr[i, :k] = [f32_round_down(s['border']) for s in t['splits']]
        lv = np.array(t['leaf_values'], np.float64)
        assert len(lv) == 1 << k
        values[i] = np.tile(lv, 1 << (d - k))
    return feats, thr, values, float(bias), dep


# ---------------------------------------------------------------- codec

def encode(m: Oblivious, leaf_mode: str, codes: npt.NDArray | None = None,
           codebook: npt.NDArray | None = None) -> tuple[bytes, dict]:
    T, d = m.feats.shape
    real = np.arange(d)[None, :] < m.dep[:, None]  # (T, d) mask of real splits
    rf, rb = m.feats[real], m.thr[real]
    by_feat: dict[int, list[np.float32]] = {}
    for f, b in zip(rf, rb):
        by_feat.setdefault(int(f), [])
        if b not in by_feat[int(f)]:
            by_feat[int(f)].append(b)
    for v in by_feat.values():
        v.sort()
    assert all(len(v) <= 256 for v in by_feat.values())
    K = 0 if codebook is None else len(codebook)
    head = bytearray(MAGIC)
    head += struct.pack('<HBHBf', T, d, K, 1 if leaf_mode == 'code' else 0, np.float32(m.bias))
    head.append(len(by_feat))
    for f in sorted(by_feat):
        head += bytes([f, len(by_feat[f]) - 1]) + np.array(by_feat[f], np.float32).tobytes()
    if K:
        head += np.asarray(codebook, np.float32).tobytes()
    sd = bytes(m.dep.astype(np.uint8))
    sf = bytes(rf.astype(np.uint8))
    sr = bytes(by_feat[int(f)].index(b) for f, b in zip(rf, rb))
    if leaf_mode == 'code':
        assert codes is not None and K <= 256
        lv = b''.join(codes[t, :1 << m.dep[t]].astype(np.uint8).tobytes() for t in range(T))
    else:
        lv = b''.join(m.values[t, :1 << m.dep[t]].astype(np.float32).tobytes() for t in range(T))
    raw = bytes(head) + sd + sf + sr + lv
    comp = lzma.compress(raw, format=lzma.FORMAT_RAW, filters=_LZMA_FILTERS)
    return comp, dict(raw_bytes=len(raw), lzma_bytes=len(comp), n_trees=T, depth=d, codebook=K,
                      stream_bytes=dict(header=len(head), depths=len(sd), feats=len(sf), ranks=len(sr), leaves=len(lv)))


def decode(comp: bytes) -> Oblivious:
    raw = lzma.decompress(comp, format=lzma.FORMAT_RAW, filters=_LZMA_FILTERS)
    assert raw[:4] == MAGIC
    pos = 4
    T, d, K, is_code, bias = struct.unpack_from('<HBHBf', raw, pos)
    pos += struct.calcsize('<HBHBf')
    n = raw[pos]; pos += 1
    by_feat = {}
    for _ in range(n):
        f, c = raw[pos], raw[pos + 1] + 1; pos += 2
        by_feat[f] = np.frombuffer(raw, np.float32, c, pos); pos += 4 * c
    codebook = np.frombuffer(raw, np.float32, K, pos); pos += 4 * K
    dep = np.frombuffer(raw, np.uint8, T, pos).astype(np.int64); pos += T
    nr = int(dep.sum())
    rf = np.frombuffer(raw, np.uint8, nr, pos).astype(np.int64); pos += nr
    rr = np.frombuffer(raw, np.uint8, nr, pos); pos += nr
    feats = np.zeros((T, d), np.int64); thr = np.full((T, d), np.inf, np.float32)
    values = np.zeros((T, 1 << d), np.float64)
    k = 0
    for t in range(T):
        for i in range(dep[t]):
            feats[t, i] = rf[k]; thr[t, i] = by_feat[rf[k]][rr[k]]; k += 1
        n = 1 << dep[t]
        if is_code:
            v = codebook[np.frombuffer(raw, np.uint8, n, pos)].astype(np.float64); pos += n
        else:
            v = np.frombuffer(raw, np.float32, n, pos).astype(np.float64); pos += 4 * n
        values[t] = np.tile(v, 1 << (d - dep[t]))
    return Oblivious(feats, thr, values, float(np.float32(bias)), dep)


# ---------------------------------------------------------------- codebook

def codebook_fit(m: Oblivious, Xf: npt.NDArray, zf: npt.NDArray, K: int, seed: int
                 ) -> tuple[npt.NDArray, npt.NDArray, float]:
    """Weighted k-means over all leaves (weight = sum p(1-p) of fit rows), then
    LS refit of the K values + bias against the teacher logits, weight p(1-p)."""
    T, L = m.values.shape
    p = sigmoid(zf); w = p * (1 - p)
    flat = np.empty((len(Xf), T), np.int32)  # (n, T) global leaf ids, int32 to bound memory
    for t in range(T):
        flat[:, t] = m.leaf_index(Xf, t) + t * L
    lw = np.bincount(flat.ravel(), weights=np.repeat(w, T), minlength=T * L)
    vals = m.values.ravel()
    uniq = np.unique(vals)
    if len(uniq) <= K:
        codes = np.searchsorted(uniq, vals); cb_ = uniq
    else:
        km = KMeans(n_clusters=K, n_init=4, random_state=seed)
        km.fit(vals.reshape(-1, 1), sample_weight=lw + 1e-9)
        order = np.argsort(km.cluster_centers_.ravel())
        rank = np.empty(K, np.int64); rank[order] = np.arange(K)
        codes = rank[km.labels_]; cb_ = km.cluster_centers_.ravel()[order]
    Kc = len(cb_)
    hit = codes[flat].astype(np.int32)  # (n, T)
    del flat
    G = np.zeros((Kc + 1, Kc + 1)); rhs = np.zeros(Kc + 1)
    for lo in range(0, len(w), 10_000):
        h = hit[lo:lo + 10_000]; n = len(h)
        A = np.zeros((n, Kc + 1)); rows = np.arange(n)
        for j in range(T):
            A[rows, h[:, j]] += 1.0
        A[:, Kc] = 1.0
        Aw = A * w[lo:lo + n, None]
        G += Aw.T @ A; rhs += Aw.T @ zf[lo:lo + n]
    sol, *_ = np.linalg.lstsq(G, rhs, rcond=None)
    return codes.reshape(T, L), sol[:-1].astype(np.float32), float(np.float32(sol[-1]))


# ---------------------------------------------------------------- metrics

def metrics(name_sets: dict, model: Oblivious) -> dict:
    res = {}
    for name, (X, z, y) in name_sets.items():
        zs = model.predict_raw(X)
        p, q = sigmoid(z), sigmoid(zs)
        kl = bernoulli_kl(p, q)
        res[f'{name}_kl_mean'] = float(kl.mean())
        res[f'{name}_kl_p99'] = float(np.quantile(kl, 0.99))
        res[f'{name}_dlogit_max'] = float(np.abs(zs - z).max())
        res[f'{name}_dp_p99'] = float(np.quantile(np.abs(p - q), 0.99))
        if name == 'tour':
            yy = y.astype(np.float64); qq = np.clip(q, 1e-12, 1 - 1e-12)
            res['tour_logloss'] = float(-np.mean(yy * np.log(qq) + (1 - yy) * np.log(1 - qq)))
            res['tour_brier'] = float(np.mean((q - yy) ** 2))
            res['tour_auc'] = float(roc_auc_score(yy, q))
        res[f'_zs_{name}'] = zs
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--cache', default='/tmp/claude-0/s/487055421255/scratchpad/cache')
    ap.add_argument('--depths', default='4,6,8')
    ap.add_argument('--lrs', default='0.1,0.3')
    ap.add_argument('--eval-rows', type=int, default=200_000)
    ap.add_argument('--fit-rows', type=int, default=1_000_000)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    out = args.out or os.path.join(HERE, f'results_catboost_seed{args.seed}.json')
    d = np.load(os.path.join(args.cache, f'data_seed{args.seed}_g6000_s1000000.npz'))
    bst = lgb.Booster(model_file=MODEL)
    rng = np.random.default_rng(args.seed)
    fit_X = d['fit_X'][:args.fit_rows]
    fit_z = bst.predict(fit_X, raw_score=True)
    ev = np.sort(rng.choice(len(d['eval_y']), args.eval_rows, replace=False))
    sets = {'eval': (d['eval_X'][ev], None, d['eval_y'][ev]), 'tour': (d['tour_X'], None, d['tour_y'])}
    sets = {k: (X, bst.predict(X, raw_score=True), y) for k, (X, _, y) in sets.items()}
    cf = rng.choice(len(fit_z), min(50_000, len(fit_z)), replace=False)  # codebook fit subsample
    Xc, zc = fit_X[cf], fit_z[cf]
    tmax = {2: 3000, 3: 2500, 4: 2000, 5: 1200, 6: 800, 7: 500, 8: 300}
    results = []
    for depth in [int(x) for x in args.depths.split(',')]:
        for lr in [float(x) for x in args.lrs.split(',')]:
            t0 = time.time()
            model = cb.CatBoostClassifier(loss_function='CrossEntropy', depth=depth,
                                          iterations=tmax[depth], learning_rate=lr,
                                          random_seed=args.seed, thread_count=args.threads,
                                          verbose=0, allow_writing_files=False)
            model.fit(fit_X, sigmoid(fit_z))
            feats, thr, values, bias, dep = load_catboost(model)
            full = Oblivious(feats, thr, values, bias, dep)
            # exactness of the extracted model against CatBoost itself
            chk = sets['eval'][0][:20000]
            ref = model.predict(chk, prediction_type='RawFormulaVal')
            err = float(np.abs(full.predict_raw(chk) - ref).max())
            assert err < 1e-5, err
            print(f'depth={depth} lr={lr}: trained {tmax[depth]} trees in {time.time() - t0:.0f}s '
                  f'(extract err {err:.1e})')
            T = 10
            while T <= tmax[depth]:
                m = full.head(T)
                for mode, K in [('f32', 0), ('code', 16), ('code', 64), ('code', 256)]:
                    if mode == 'code':
                        codes, cbk, b = codebook_fit(m, Xc, zc, K, args.seed)
                        m2 = m.with_values(cbk[codes].astype(np.float64), b)
                        blob, st = encode(m2, 'code', codes, cbk)
                    else:
                        m2 = m.with_values(m.values.astype(np.float32).astype(np.float64),
                                           float(np.float32(m.bias)))
                        blob, st = encode(m2, 'f32')
                    r = metrics(sets, m2)
                    dec = decode(blob)
                    for name in ('eval', 'tour'):
                        Xs = sets[name][0][:20000]
                        e = float(np.abs(dec.predict_raw(Xs) - r[f'_zs_{name}'][:20000]).max())
                        assert e < 1e-6, (name, e)
                        del r[f'_zs_{name}']
                    label = f'cb d={depth} lr={lr} T={T} ' + ('f32' if mode == 'f32' else f'K={K}')
                    results.append(dict(label=label, step='6-catboost', lr=lr,
                                        K=K, ac_est_bytes=None, **st, **r))
                    print(f'  {label:<32} {st["lzma_bytes"]:>8,} B  KL(eval)={r["eval_kl_mean"]:.2e}'
                          f'  KL(tour)={r["tour_kl_mean"]:.2e}  logloss(tour)={r["tour_logloss"]:.5f}')
                T *= 2
            with open(out, 'w') as fh:
                json.dump(dict(args=vars(args), results=results), fh, indent=1)
    print(f'Wrote {out}')


if __name__ == '__main__':
    main()

"""Compact binary codec for LightGBM binary-objective forests (as a DAG).

The forest is held as a hash-consed node table, so identical subtrees
(within a tree or across trees) are one node. Encoding walks each tree in
preorder and writes four column streams:

    tags    one byte per visited node: 0 leaf, 1 split, 2 back-reference
    feats   split feature
    ranks   threshold rank within that feature's sorted float32 table
    leaves  leaf payload: raw float64, raw float32, or a codebook index
    refs    varint distance back to an already emitted split subtree

then compresses the whole thing with raw LZMA. encode() also reports the
code length an adaptive context-modelling arithmetic coder would reach
(ac_est_bytes); that one is an estimate, the LZMA size is real. Thresholds are stored as the
largest float32 <= the float64 LightGBM threshold, which gives exactly the
same decision for every float32 input (x <= t64  <=>  x <= t32_down).

Only what steps 1-3 of the compression study need is supported: numerical
splits, missing_type None (NaN is treated as 0, as LightGBM does), one tree
per iteration, sigmoid 1.
"""

from __future__ import annotations

import dataclasses
import lzma
import struct

import numpy as np
import numpy.typing as npt

LEAF, SPLIT, REF = 0, 1, 2
LEAF_F64, LEAF_F32, LEAF_CODE = 0, 1, 2
MAGIC = b'KQF1'
_LZMA_FILTERS = [{'id': lzma.FILTER_LZMA2, 'preset': 9 | lzma.PRESET_EXTREME}]


def f32_round_down(t: float) -> np.float32:
    t32 = np.float32(t)
    if float(t32) > t:
        t32 = np.nextafter(t32, np.float32(-np.inf))
    return t32


@dataclasses.dataclass
class LgbTree:
    """One LightGBM tree in its native array layout (child < 0 is ~leaf)."""
    split_feature: npt.NDArray[np.int64]
    threshold: npt.NDArray[np.float64]
    left: npt.NDArray[np.int64]
    right: npt.NDArray[np.int64]
    leaf_value: npt.NDArray[np.float64]


def parse_lgb_model(path: str) -> list[LgbTree]:
    """Read trees from a LightGBM text model, checking the assumptions above."""
    trees: list[LgbTree] = []
    cur: dict[str, str] = {}
    in_trees = False
    with open(path) as f:
        for line in f:
            line = line.rstrip('\n')
            if line.startswith('objective='):
                assert line == 'objective=binary sigmoid:1', line
            if line.startswith('num_tree_per_iteration='):
                assert line.endswith('=1'), line
            if line.startswith('Tree='):
                in_trees = True
                cur = {}
                continue
            if line == 'end of trees':
                break
            if in_trees and '=' in line:
                k, v = line.split('=', 1)
                cur[k] = v
                if k == 'shrinkage':
                    assert cur['num_cat'] == '0'
                    assert cur.get('is_linear', '0') == '0'
                    dt = np.array(cur['decision_type'].split(), dtype=np.int64)
                    assert np.all(dt & 1 == 0), 'categorical split'
                    assert np.all((dt >> 2) & 3 == 0), 'missing_type must be None'
                    trees.append(LgbTree(
                        np.array(cur['split_feature'].split(), dtype=np.int64),
                        np.array(cur['threshold'].split(), dtype=np.float64),
                        np.array(cur['left_child'].split(), dtype=np.int64),
                        np.array(cur['right_child'].split(), dtype=np.int64),
                        np.array(cur['leaf_value'].split(), dtype=np.float64)))
    return trees


@dataclasses.dataclass
class Forest:
    """Hash-consed forest.

    nodes[i] is ('L', leaf_key) or ('S', split_id, left_id, right_id).
    leaf_key is a float (raw leaf value) or an int (codebook index).
    """
    splits: list[tuple[int, np.float32]]
    nodes: list[tuple]
    roots: list[int]
    leaf_mode: int
    codebook: npt.NDArray[np.float32] | None = None
    intercept: float = 0.0

    def leaf_value(self, key: float | int) -> float:
        if self.leaf_mode == LEAF_CODE:
            assert self.codebook is not None
            return float(self.codebook[key])
        return float(key)


class _Builder:
    def __init__(self) -> None:
        self.split_ids: dict[tuple[int, np.float32], int] = {}
        self.splits: list[tuple[int, np.float32]] = []
        self.node_ids: dict[tuple, int] = {}
        self.nodes: list[tuple] = []

    def split(self, feat: int, thr32: np.float32) -> int:
        key = (int(feat), thr32)
        if key not in self.split_ids:
            self.split_ids[key] = len(self.splits)
            self.splits.append(key)
        return self.split_ids[key]

    def node(self, n: tuple) -> int:
        if n[0] == 'S' and n[2] == n[3]:
            return n[2]  # both children identical: the split is a no-op
        if n not in self.node_ids:
            self.node_ids[n] = len(self.nodes)
            self.nodes.append(n)
        return self.node_ids[n]


def build_forest(trees: list[LgbTree], leaf_keys: list[list], leaf_mode: int,
                 codebook: npt.NDArray[np.float32] | None = None,
                 intercept: float = 0.0, drop_constant_trees: bool = True) -> Forest:
    """leaf_keys[t][j] replaces trees[t].leaf_value[j] (float or code)."""
    b = _Builder()
    roots = []
    for t, tr in enumerate(trees):
        keys = leaf_keys[t]

        def rec(c: int) -> int:
            if c < 0:
                return b.node(('L', keys[~c]))
            s = b.split(tr.split_feature[c], f32_round_down(tr.threshold[c]))
            return b.node(('S', s, rec(int(tr.left[c])), rec(int(tr.right[c]))))

        roots.append(rec(0))
    f = Forest(b.splits, b.nodes, roots, leaf_mode, codebook, intercept)
    if drop_constant_trees:
        # A tree that collapsed to one leaf is a constant: fold it into the intercept.
        keep = []
        for r in f.roots:
            n = f.nodes[r]
            if n[0] == 'L':
                f.intercept += f.leaf_value(n[1])
            else:
                keep.append(r)
        f.roots = keep
        # The intercept is stored as float32 in the stream; mirror that here.
        f.intercept = float(np.float32(f.intercept))
    return f


def _varint(n: int, out: bytearray) -> None:
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return


def _read_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    n = shift = 0
    while True:
        b = buf[pos]
        pos += 1
        n |= (b & 0x7F) << shift
        shift += 7
        if not b & 0x80:
            return n, pos


def _subtree_sizes(f: Forest) -> list[int]:
    size = [0] * len(f.nodes)
    for i, n in enumerate(f.nodes):  # children always precede parents
        size[i] = 1 if n[0] == 'L' else 1 + size[n[2]] + size[n[3]]
    return size


class _Adaptive:
    """Code length of an adaptive (KT-estimator) arithmetic coder, in bits.

    An arithmetic coder driven by these same counts achieves this length to
    within a couple of bytes, so it is an honest estimate of what a small
    context-modelling entropy coder would produce (no tables to transmit).
    """

    def __init__(self) -> None:
        self.counts: dict = {}
        self.bits = 0.0

    def code(self, ctx, sym: int, alphabet: int) -> None:
        c = self.counts.setdefault(ctx, {})
        tot = sum(c.values())
        self.bits -= np.log2((c.get(sym, 0) + 0.5) / (tot + 0.5 * alphabet))
        c[sym] = c.get(sym, 0) + 1


def encode(f: Forest, use_refs: bool = True, min_ref_size: int = 5) -> tuple[bytes, dict]:
    """Serialize; returns (compressed bytes, stats)."""
    size = _subtree_sizes(f)
    tags, feats, ranks, leaves, refs = (bytearray() for _ in range(5))
    emitted: dict[int, int] = {}
    S = len(f.splits)
    by_feat: dict[int, list[np.float32]] = {}
    for feat, thr in f.splits:
        by_feat.setdefault(feat, []).append(thr)
    for v in by_feat.values():
        v.sort()
    assert all(len(v) <= 256 for v in by_feat.values())
    rank = [by_feat[feat].index(thr) for feat, thr in f.splits]
    K = len(f.codebook) if f.codebook is not None else 0
    code_fmt = '<B' if K <= 256 else '<H'
    leaf_fmt = {LEAF_F64: '<d', LEAF_F32: '<f', LEAF_CODE: code_fmt}[f.leaf_mode]
    ac = {k: _Adaptive() for k in ('tags', 'feats', 'ranks', 'leaves', 'refs')}
    n_feat = 256
    tree_ix = [0]

    def emit(i: int, depth: int, parent_feat: int) -> None:
        n = f.nodes[i]
        tctx = (min(depth, 20), parent_feat)
        if n[0] == 'L':
            tags.append(LEAF); ac['tags'].code(tctx, LEAF, 3)
            leaves.extend(struct.pack(leaf_fmt, n[1]))
            if f.leaf_mode == LEAF_CODE:
                ac['leaves'].code(min(tree_ix[0] // 10, 9), n[1], K)
            else:
                ac['leaves'].bits += 8 * struct.calcsize(leaf_fmt)
            return
        if use_refs and i in emitted:
            tags.append(REF); ac['tags'].code(tctx, REF, 3)
            start = len(refs)
            _varint(len(emitted) - 1 - emitted[i], refs)
            for b in refs[start:]:
                ac['refs'].code(0, b, 256)
            return
        tags.append(SPLIT); ac['tags'].code(tctx, SPLIT, 3)
        feat = f.splits[n[1]][0]
        feats.append(feat); ac['feats'].code(parent_feat, feat, n_feat)
        ranks.append(rank[n[1]]); ac['ranks'].code(feat, rank[n[1]], len(by_feat[feat]))
        emit(n[2], depth + 1, feat)
        emit(n[3], depth + 1, feat)
        if use_refs and size[i] >= min_ref_size:
            emitted[i] = len(emitted)

    for t, r in enumerate(f.roots):
        tree_ix[0] = t
        emit(r, 0, 255)

    head = bytearray(MAGIC)
    head += struct.pack('<HHHBBf', len(f.roots), S, K, f.leaf_mode,
                        min_ref_size if use_refs else 0, f.intercept)
    head.append(len(by_feat))
    for feat in sorted(by_feat):
        head.append(feat)
        head.append(len(by_feat[feat]) - 1)
        head += np.array(by_feat[feat], dtype=np.float32).tobytes()
    if K:
        head += np.asarray(f.codebook, dtype=np.float32).tobytes()
    body = bytearray()
    for stream in (tags, feats, ranks, leaves, refs):
        _varint(len(stream), body)
        body += stream
    raw = bytes(head + body)
    comp = lzma.compress(raw, format=lzma.FORMAT_RAW, filters=_LZMA_FILTERS)
    ac_bytes = {k: v.bits / 8 for k, v in ac.items()}
    stats = dict(raw_bytes=len(raw), lzma_bytes=len(comp),
                 ac_est_bytes=int(np.ceil(len(head) + sum(ac_bytes.values()))),
                 n_trees=len(f.roots), n_splits_table=S, codebook=K,
                 n_unique_nodes=len(f.nodes), emitted_nodes=len(tags), n_refs=tags.count(REF),
                 n_leaves_emitted=tags.count(LEAF), n_splits_emitted=tags.count(SPLIT),
                 stream_bytes=dict(header=len(head), tags=len(tags), feats=len(feats),
                                   ranks=len(ranks), leaves=len(leaves), refs=len(refs)),
                 ac_stream_bytes={k: round(v, 1) for k, v in ac_bytes.items()})
    return comp, stats


@dataclasses.dataclass
class FlatForest:
    """Decoded forest as flat arrays for vectorized prediction."""
    feat: npt.NDArray[np.int64]
    thr: npt.NDArray[np.float32]
    left: npt.NDArray[np.int64]
    right: npt.NDArray[np.int64]
    is_leaf: npt.NDArray[np.bool_]
    value: npt.NDArray[np.float64]
    roots: npt.NDArray[np.int64]
    intercept: float

    def predict_raw(self, X: npt.NDArray[np.float32]) -> npt.NDArray[np.float64]:
        X = np.nan_to_num(X.astype(np.float32), nan=0.0)
        rows = np.arange(len(X))
        out = np.full(len(X), self.intercept, dtype=np.float64)
        for r in self.roots:
            idx = np.full(len(X), r, dtype=np.int64)
            active = ~self.is_leaf[idx]
            while active.any():
                a = idx[active]
                go_left = X[rows[active], self.feat[a]] <= self.thr[a]
                idx[active] = np.where(go_left, self.left[a], self.right[a])
                active = ~self.is_leaf[idx]
            out += self.value[idx]
        return out


def decode(comp: bytes) -> FlatForest:
    raw = memoryview(lzma.decompress(comp, format=lzma.FORMAT_RAW, filters=_LZMA_FILTERS))
    assert bytes(raw[:4]) == MAGIC
    pos = 4
    n_trees, S, K, leaf_mode, min_ref_size, intercept = struct.unpack_from('<HHHBBf', raw, pos)
    pos += struct.calcsize('<HHHBBf')
    by_feat: dict[int, npt.NDArray[np.float32]] = {}
    n_used = raw[pos]; pos += 1
    for _ in range(n_used):
        feat_, cnt = raw[pos], raw[pos + 1] + 1; pos += 2
        by_feat[feat_] = np.frombuffer(raw, np.float32, cnt, pos); pos += 4 * cnt
    codebook = np.frombuffer(raw, np.float32, K, pos); pos += 4 * K
    streams = []
    for _ in range(5):
        n, pos = _read_varint(raw, pos)
        streams.append(raw[pos:pos + n]); pos += n
    tags, feats, ranks, leaves, refs = streams
    code_fmt = '<B' if K <= 256 else '<H'
    leaf_fmt = {LEAF_F64: '<d', LEAF_F32: '<f', LEAF_CODE: code_fmt}[leaf_mode]
    ls = struct.calcsize(leaf_fmt)
    feat, thr, left, right, is_leaf, value = [], [], [], [], [], []
    cur = dict(t=0, s=0, l=0, r=0)
    emitted: list[int] = []

    def new_node(f_, t_, l_, r_, leaf, v) -> int:
        feat.append(f_); thr.append(t_); left.append(l_); right.append(r_)
        is_leaf.append(leaf); value.append(v)
        return len(feat) - 1

    def parse() -> tuple[int, int]:  # (node id, subtree size)
        tag = tags[cur['t']]; cur['t'] += 1
        if tag == LEAF:
            (key,) = struct.unpack_from(leaf_fmt, leaves, cur['l']); cur['l'] += ls
            v = float(codebook[key]) if leaf_mode == LEAF_CODE else float(key)
            return new_node(0, 0.0, -1, -1, True, v), 1
        if tag == REF:
            d, cur['r'] = _read_varint(refs, cur['r'])
            node, sz = emitted[len(emitted) - 1 - d]
            return node, sz
        feat_ = feats[cur['s']]; thr_ = by_feat[feat_][ranks[cur['s']]]; cur['s'] += 1
        i = new_node(int(feat_), float(thr_), -1, -1, False, 0.0)
        li, lsz = parse()
        ri, rsz = parse()
        left[i], right[i] = li, ri
        sz = 1 + lsz + rsz
        if min_ref_size and sz >= min_ref_size:
            emitted.append((i, sz))
        return i, sz

    roots = [parse()[0] for _ in range(n_trees)]
    assert cur['t'] == len(tags)
    return FlatForest(np.array(feat, np.int64), np.array(thr, np.float32),
                      np.array(left, np.int64), np.array(right, np.int64),
                      np.array(is_leaf, bool), np.array(value, np.float64),
                      np.array(roots, np.int64), float(np.float32(intercept)))

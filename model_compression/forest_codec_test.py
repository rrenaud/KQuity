"""Round-trip tests for forest_codec against LightGBM on the preferred model."""

import os

import lightgbm as lgb
import numpy as np
import pytest

from model_compression import forest_codec as fc

MODEL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     'current_preferred_model.mdl')
pytestmark = pytest.mark.skipif(not os.path.exists(MODEL), reason='model file not present')


def _inputs(n: int = 5000) -> np.ndarray:
    # Mix of on-grid values (where thresholds bite) and continuous noise.
    rng = np.random.default_rng(0)
    X = rng.integers(-1, 13, size=(n, 52)).astype(np.float32)
    X[: n // 2] += rng.random((n // 2, 52)).astype(np.float32)
    return X


@pytest.mark.parametrize('use_refs', [False, True])
def test_exact_roundtrip_matches_lightgbm(use_refs: bool) -> None:
    trees = fc.parse_lgb_model(MODEL)
    f = fc.build_forest(trees, [list(t.leaf_value) for t in trees], fc.LEAF_F64)
    blob, stats = fc.encode(f, use_refs=use_refs)
    X = _inputs()
    want = lgb.Booster(model_file=MODEL).predict(X, raw_score=True)
    got = fc.decode(blob).predict_raw(X)
    assert np.abs(got - want).max() < 1e-12
    assert stats['n_splits_emitted'] == 9900


def test_codebook_roundtrip_is_self_consistent() -> None:
    trees = fc.parse_lgb_model(MODEL)
    vals = np.concatenate([t.leaf_value for t in trees])
    cb = np.quantile(vals, np.linspace(0, 1, 16)).astype(np.float32)
    codes = np.abs(vals[:, None] - cb[None, :]).argmin(1)
    keys, o = [], 0
    for t in trees:
        keys.append([int(c) for c in codes[o:o + len(t.leaf_value)]]); o += len(t.leaf_value)
    f = fc.build_forest(trees, keys, fc.LEAF_CODE, cb)
    blob, _ = fc.encode(f)
    X = _inputs()
    # Reference: original structure with quantized leaf values, through LightGBM's leaf ids.
    leaves = lgb.Booster(model_file=MODEL).predict(X, pred_leaf=True).astype(np.int64)
    offs = np.concatenate([[0], np.cumsum([len(t.leaf_value) for t in trees])[:-1]])
    want = cb[codes][leaves + offs].astype(np.float64).sum(1)
    got = fc.decode(blob).predict_raw(X)
    assert np.abs(got - want).max() < 1e-9

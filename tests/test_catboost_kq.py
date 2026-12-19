"""The CatBoost model exported for the Rust `kq` binary (model.kq.json) must match CatBoost."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from catboost_to_kq import evaluate_kq_json

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'models/catboost_berryfix/model.cbm'
KQ_JSON = MODEL.with_suffix('.kq.json')


def test_kq_json_is_current():
    """Re-run `python catboost_to_kq.py models/catboost_berryfix/model.cbm` after changing the model."""
    meta = json.loads(KQ_JSON.read_text())
    assert meta['source_sha256'] == hashlib.sha256(MODEL.read_bytes()).hexdigest()
    assert meta['berry_weights'] == json.loads((MODEL.parent / 'berry_weights.json').read_text())


def test_kq_json_matches_catboost():
    cb = pytest.importorskip('catboost')
    model = cb.CatBoostClassifier().load_model(str(MODEL))
    rng = np.random.default_rng(0)
    X = rng.integers(0, 3, size=(2000, 54)).astype(np.float32)
    X[:, 45:49] = np.eye(4, dtype=np.float32)[rng.integers(0, 4, 2000)]
    X[:, 49:52] = rng.random((2000, 3)).astype(np.float32)
    X[:, 52:] = rng.random((2000, 2)).astype(np.float32) * 12
    np.testing.assert_allclose(evaluate_kq_json(KQ_JSON, X), model.predict_proba(X)[:, 1], rtol=0, atol=1e-12)

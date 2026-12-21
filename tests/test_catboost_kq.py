"""The CatBoost model exported for the Rust `kq` binary (model.kq.json) must match CatBoost."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from catboost_to_kq import evaluate_kq_json

ROOT = Path(__file__).resolve().parents[1]
MODELS = sorted(str(p.relative_to(ROOT)) for p in [ROOT / 'models/catboost_berryfix/model.cbm',
                                                   ROOT / 'models/catboost_nl90/model.cbm',
                                                   *ROOT.glob('models/catboost_nl90_cv/fold*/model.cbm'),
                                                   *ROOT.glob('models/catboost_berryfix_cv/fold*/model.cbm')]
                if p.exists())


@pytest.mark.parametrize('model', MODELS)
def test_kq_json_is_current(model):
    """Re-run `python catboost_to_kq.py <model.cbm>` after changing the model."""
    MODEL = ROOT / model
    KQ_JSON = MODEL.with_suffix('.kq.json')
    meta = json.loads(KQ_JSON.read_text())
    assert meta['source_sha256'] == hashlib.sha256(MODEL.read_bytes()).hexdigest()
    assert meta['berry_weights'] == json.loads((MODEL.parent / 'berry_weights.json').read_text())


@pytest.mark.parametrize('model', MODELS)
def test_kq_json_matches_catboost(model):
    cb = pytest.importorskip('catboost')
    MODEL = ROOT / model
    KQ_JSON = MODEL.with_suffix('.kq.json')
    model = cb.CatBoostClassifier().load_model(str(MODEL))
    nf = len(model.feature_names_)
    rng = np.random.default_rng(0)
    X = rng.integers(0, 3, size=(2000, nf)).astype(np.float32)
    X[:, 45:49] = np.eye(4, dtype=np.float32)[rng.integers(0, 4, 2000)]
    X[:, 49:52] = rng.random((2000, 3)).astype(np.float32)
    X[:, 52:54] = rng.random((2000, 2)).astype(np.float32) * 12
    if nf == 60:
        X[:, 54:56] = rng.random((2000, 2)).astype(np.float32) * 6
        X[:, 56:] = rng.random((2000, 4)).astype(np.float32) * 400
    np.testing.assert_allclose(evaluate_kq_json(KQ_JSON, X), model.predict_proba(X)[:, 1], rtol=0, atol=1e-12)

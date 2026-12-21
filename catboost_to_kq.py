#!/usr/bin/env python3
"""Convert a CatBoost .cbm win model into the compact JSON the Rust `kq` binary evaluates.

Usage: python catboost_to_kq.py models/catboost_berryfix/model.cbm   (writes model.kq.json next to it)

Only oblivious-tree, float-feature, binary Logloss models are supported (what the preferred model is).
The JSON carries the trees (per tree: split feature/border per level, 2^depth leaf values), the
scale/bias, the feature count, the SHA-256 of the source .cbm, and the berry-difficulty weights that
the model's 54 (or 60, with game history) features need (from berry_weights.json next to the .cbm), so model and weights travel
together.  `evaluate_kq_json` is the Python reference of what Rust does; tests/test_catboost_kq.py
checks it against CatBoost.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def convert(cbm: Path) -> Path:
    from catboost import CatBoostClassifier
    model = CatBoostClassifier().load_model(str(cbm))
    tmp = cbm.with_suffix('.tmp.json')
    model.save_model(str(tmp), format='json')
    raw = json.loads(tmp.read_text())
    tmp.unlink()
    scale, bias = raw['scale_and_bias'][0], raw['scale_and_bias'][1]
    assert len(bias) == 1, 'multi-dimensional models are not supported'
    nf = len(raw['features_info']['float_features'])
    assert not raw['features_info'].keys() - {'float_features'}, 'only float features are supported'
    trees = []
    for t in raw['oblivious_trees']:
        splits = t['splits']
        assert all(s['split_type'] == 'FloatFeature' for s in splits)
        trees.append({'f': [s['float_feature_index'] for s in splits],
                      'b': [s['border'] for s in splits],
                      'v': t['leaf_values']})
    out = {'format': 'kq-catboost-1', 'source_sha256': hashlib.sha256(cbm.read_bytes()).hexdigest(),
           'num_features': nf, 'scale': scale, 'bias': bias[0], 'trees': trees}
    w = cbm.parent / 'berry_weights.json'
    if nf in (54, 60):
        out['berry_weights'] = json.loads(w.read_text())
    path = cbm.with_suffix('.kq.json')
    path.write_text(json.dumps(out, separators=(',', ':')) + '\n')
    return path


def evaluate_kq_json(path: Path, X: np.ndarray, level_order: str = 'as_listed') -> np.ndarray:
    """P(class 1) for each row of X, the way the Rust evaluator computes it."""
    m = json.loads(Path(path).read_text())
    X = np.asarray(X, dtype=np.float32)
    total = np.zeros(len(X), dtype=np.float64)
    for t in m['trees']:
        idx = np.zeros(len(X), dtype=np.int64)
        for d, (f, b) in enumerate(zip(t['f'], t['b'])):
            idx |= (X[:, f] > np.float32(b)).astype(np.int64) << d
        total += np.asarray(t['v'], dtype=np.float64)[idx]
    raw = m['scale'] * total + m['bias']
    return 1.0 / (1.0 + np.exp(-raw))


if __name__ == '__main__':
    print(convert(Path(sys.argv[1])))

#!/usr/bin/env python3
"""Paired per-game log-loss deltas on the tournament holdouts: catboost_nl90 (60 features, <=4000 its)
vs the 54-feature control with the same cap (cb54_4k) and vs the released catboost_berryfix (<=600 its).
Separates the history features' effect from the iteration cap's.  Usage (repo root):
python model_experiments/history_nl90/compare_control.py  -> model_experiments/history_nl90/compare_control.json"""
import json
import os
import sys

sys.path.insert(0, os.getcwd())
import numpy as np

from event_codec import fast_materialize_from_codec
from win_model import load_win_model

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_nl90 import HOLDOUTS, BW, game_loss  # noqa: E402

MODELS = {'nl90': 'models/catboost_nl90/model.cbm', 'cb54_4k': 'model_experiments/history_nl90/cb54_4k/model.cbm',
          'berryfix': 'models/catboost_berryfix/model.cbm'}
PAIRS = [('nl90', 'cb54_4k'), ('nl90', 'berryfix'), ('cb54_4k', 'berryfix')]

m = {k: load_win_model(v) for k, v in MODELS.items()}
out = {}
for name, path in HOLDOUTS.items():
    X, y, g, _ = fast_materialize_from_codec(path, berry_difficulty=True, berry_weights=BW, history=True)
    y = y.astype(np.float64)
    gl = {k: game_loss(mm.predict(X[:, :mm.n_features]), y, g) for k, mm in m.items()}
    out[name] = {'games': int(len(gl['nl90'])), 'loss': {k: float(v.mean()) for k, v in gl.items()}}
    for a, b in PAIRS:
        d = gl[a] - gl[b]
        out[name][f'{a}-{b}'] = [float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))]
    print(name, json.dumps(out[name]), flush=True)
json.dump(out, open('model_experiments/history_nl90/compare_control.json', 'w'), indent=1)

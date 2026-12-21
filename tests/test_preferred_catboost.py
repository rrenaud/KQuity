"""The preferred model consumes the exact berry features used in training."""
import datetime
from pathlib import Path
import numpy as np
import pytest

from event_codec import encode_game, materialize_entries
from fast_materialize import berry_difficulty_counts
from symmetry import swap_teams
from win_model import load_win_model

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'models/catboost_berryfix/model.cbm'


def events():
    t = datetime.datetime(2026, 1, 1, 12)
    return [(t, 'gamestart', '{}'),
            (t + datetime.timedelta(seconds=.1), 'mapstart', '{map_day,True,0,False,17.26}'),
            (t + datetime.timedelta(seconds=6), 'carryFood', '{7}'),
            (t + datetime.timedelta(seconds=10), 'berryDeposit', '{772,923,7}'),
            (t + datetime.timedelta(seconds=15), 'carryFood', '{7}'),
            (t + datetime.timedelta(seconds=20), 'victory', '{Blue,military}')]


def test_model_matches_catboost_probability_and_requires_54():
    cb = pytest.importorskip('catboost')
    model = load_win_model(MODEL)
    x = np.zeros((2, 54), dtype=np.float32)
    direct = cb.CatBoostClassifier().load_model(str(MODEL)).predict_proba(x)[:, 1]
    np.testing.assert_allclose(model.predict(x), direct, rtol=0, atol=0)
    with pytest.raises(ValueError, match='54 features'):
        model.predict(x[:, :52])


def test_export_and_codec_berry_features_agree_and_are_pre_event():
    from export_predictions import _vectorize_game, _predict_and_assemble
    ev = events()
    packed = encode_game(ev.copy())
    assert packed is not None
    X, y, _, ts = materialize_entries([(42, packed)])
    # In this checkout the generic codec's optional weights were rebuilt on a
    # newer corpus; the selected CatBoost model needs its own frozen weights.
    vectorized = _vectorize_game(ev.copy(), berry_difficulty=True)
    assert vectorized is not None
    X54 = np.asarray(vectorized['states'], np.float32)
    np.testing.assert_array_equal(X54[:, :52], X)
    np.testing.assert_allclose(vectorized['timestamps'], ts)
    assert X54.shape[1] == 54 and X54[1, 21] == 0 and X54[2, 21] == 1
    assert X54[2, 53] > X54[1, 53]
    model = load_win_model(MODEL)
    preds, _ = _predict_and_assemble(vectorized, model)
    np.testing.assert_allclose([p['p'] for p in preds], model.predict(X54), atol=0.000051)


def test_counterfactual_ranges_preserve_actual_berry_state():
    from export_predictions import _vectorize_game, _predict_and_assemble
    x = np.arange(54, dtype=np.float32).reshape(1, -1)
    swapped, _ = swap_teams(x, np.array([1], dtype=np.int8))
    assert swapped[0, 52] == x[0, 53] and swapped[0, 53] == x[0, 52]
    np.testing.assert_array_equal(swap_teams(swapped, np.array([0], dtype=np.int8))[0], x)
    model = load_win_model(MODEL)
    v = _vectorize_game(events(), counterfactuals=True, berry_difficulty=True)
    assert v is not None
    preds, _ = _predict_and_assemble(v, model)
    for event_idx, name, rows, terminal in v['br_entries']:
        if terminal is not None:
            continue
        baseline = model.predict(np.array([v['states'][event_idx]], dtype=np.float32))[0]
        ps = model.predict(np.array(rows, dtype=np.float32))
        expected = [round(float(np.min(ps) - baseline), 4), round(float(np.max(ps) - baseline), 4)]
        np.testing.assert_allclose(preds[event_idx]['cr'][name], expected, atol=.0001)
        assert all(len(row) == 54 for row in rows)
    assert all('bg' not in p and 'bb' not in p.get('c', {}) and 'gb' not in p.get('c', {}) for p in preds)


def test_last_berry_uses_terminal_outcome():
    from export_predictions import _predict_and_assemble
    class ConstantModel:
        def predict(self, x): return np.full(len(x), .4)
    states = [[0.0] * 52]
    vec = {'states': states, 'timestamps': [6.0], 'gold_on_left': True,
           'counterfactuals': True, 'cf_entries': [(0, 'sb', states[0])],
           'eg_entries': [], 'br_entries': [(0, 'bb', [], 1.0), (0, 'gb', [], 0.0)],
           'sg_entries': [], 'fg_entries': [], 'pg_entries': []}
    points, _ = _predict_and_assemble(vec, ConstantModel())
    assert points[0]['cr'] == {'bb': [.6, .6], 'gb': [-.4, -.4]}


def test_preferred_model_is_the_60_feature_history_model():
    pytest.importorskip('catboost')
    from win_model import load_cv_win_models
    model = load_win_model(ROOT / 'current_preferred_model.mdl')
    assert model.history and model.berry_difficulty and model.n_features == 60
    packed = encode_game(events())
    X, *_ = materialize_entries([(42, packed)], berry_difficulty=True, berry_weights=model.berry_weights,
                                history=model.history)
    p = model.predict(X)
    assert p.shape == (len(X),) and np.all((p > 0) & (p < 1))
    with pytest.raises(ValueError, match='60 features'):
        model.predict(X[:, :54])
    assert all(m.n_features == 60 for m in load_cv_win_models())

"""Invariants of ebm_model.EBMPredictor (symmetry, additivity, attribution)."""

import numpy as np
import pytest

pytest.importorskip('interpret')

from interpret.glassbox import ExplainableBoostingClassifier  # noqa: E402

from ebm_model import FEATURE_NAMES, GROUP_NAMES, EBMPredictor, _swap  # noqa: E402


@pytest.fixture(scope='module')
def model() -> EBMPredictor:
    rng = np.random.default_rng(0)
    X = rng.integers(0, 3, size=(3000, 52)).astype(np.float32)
    X[:, 49:51] = rng.normal(size=(3000, 2))
    logit = X[:, 0] - X[:, 20] + 0.5 * X[:, 49] + 0.3 * X[:, 1] * X[:, 2]
    y = (rng.random(3000) < 1 / (1 + np.exp(-logit))).astype(int)
    ebm = ExplainableBoostingClassifier(feature_names=FEATURE_NAMES,
                                        interactions=5, outer_bags=2,
                                        max_rounds=200, random_state=0)
    ebm.fit(X, y)
    return EBMPredictor(ebm)


@pytest.fixture(scope='module')
def X() -> np.ndarray:
    rng = np.random.default_rng(1)
    X = rng.integers(0, 3, size=(200, 52)).astype(np.float32)
    X[:, 49:51] = rng.normal(size=(200, 2))
    return X


def test_exactly_symmetric(model: EBMPredictor, X: np.ndarray) -> None:
    np.testing.assert_allclose(model.predict(X) + model.predict(_swap(X)), 1.0,
                               atol=1e-12)


def test_contributions_sum_to_logit(model: EBMPredictor, X: np.ndarray) -> None:
    c, b = model.contributions(X)
    p = model.predict(X)
    np.testing.assert_allclose(b + c.sum(axis=1), np.log(p / (1 - p)), atol=1e-9)
    g = model.group_contributions(X)
    np.testing.assert_allclose(g.sum(axis=1), c.sum(axis=1), atol=1e-9)


def test_mirrored_attribution(model: EBMPredictor, X: np.ndarray) -> None:
    g = model.group_contributions(X)
    gs = model.group_contributions(_swap(X))
    for team_group in ('eggs', 'berries', 'warriors', 'workers'):
        b = GROUP_NAMES.index(f'blue_{team_group}')
        o = GROUP_NAMES.index(f'gold_{team_group}')
        np.testing.assert_allclose(g[:, b], -gs[:, o], atol=1e-9)

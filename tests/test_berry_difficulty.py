"""Opt-in difficulty-adjusted berry count features (columns 52, 53)."""
import glob

import numpy as np
import pytest

from fast_materialize import (BERRY_DIFFICULTY_WEIGHTS, MAP_NAMES, NUM_FEATURES,
                              berry_difficulty_counts, fast_materialize)
from symmetry import swap_teams

BENCH = 'tests/benchmark_events_*.csv.gz'


def test_weights_mean_one() -> None:
    assert len(BERRY_DIFFICULTY_WEIGHTS) == len(MAP_NAMES)
    for w in BERRY_DIFFICULTY_WEIGHTS:
        assert len(w) == 12 and abs(sum(w) - 12.0) < 1e-4 and min(w) > 0


def test_counts_endpoints() -> None:
    full, empty = [True] * 12, [False] * 12
    for m in range(4):
        assert berry_difficulty_counts([full, empty], m)[0] == 12.0
        assert abs(berry_difficulty_counts([full, empty], m)[1]) < 1e-4
        one_left = [True] * 11 + [False]
        assert berry_difficulty_counts([one_left, full], m)[0] == 12.0 - BERRY_DIFFICULTY_WEIGHTS[m][11]


@pytest.mark.skipif(not glob.glob(BENCH), reason='benchmark data missing')
def test_materialize_appends_two_columns() -> None:
    X0, y0, g0, t0 = fast_materialize(BENCH, max_games=50)
    X, y, g, t = fast_materialize(BENCH, max_games=50, berry_difficulty=True)
    assert X.shape == (X0.shape[0], NUM_FEATURES + 2)
    assert np.array_equal(X[:, :NUM_FEATURES], X0) and np.array_equal(y, y0)
    # within 2 berries of the raw count, and exact when the team is full
    assert np.abs(X[:, 52] - X[:, 1]).max() < 2 and np.abs(X[:, 53] - X[:, 21]).max() < 2
    assert np.all(X[X[:, 1] == 12, 52] == 12.0)
    sx, _ = swap_teams(X, y)
    assert np.array_equal(sx[:, 52], X[:, 53]) and np.array_equal(sx[:, 53], X[:, 52])

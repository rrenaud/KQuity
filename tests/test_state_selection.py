"""Tests for state_selection.py (selectors and trial-tree distance tables)."""

import numpy as np
import pytest

import state_selection as ss

lgb = pytest.importorskip('lightgbm')


def _games(lengths: list[int]) -> np.ndarray:
    return np.repeat(np.arange(len(lengths)), lengths).astype(np.int64)


def test_game_starts_and_per_game_weights() -> None:
    g = _games([3, 1, 4])
    starts = ss.game_starts(g)
    assert starts.tolist() == [0, 3, 4, 8]
    w = ss.per_game_weights(g)
    assert w.mean() == pytest.approx(1.0)
    totals = np.bincount(g, weights=w)
    assert np.allclose(totals, totals[0])


def test_time_gap_weights_stop_at_game_end() -> None:
    g = _games([3, 2])
    ts = np.array([6.0, 7.0, 30.0, 6.0, 8.0])
    w = ss.time_gap_weights(g, ts, cap=10.0)
    assert w.tolist() == [1.0, 10.0, 0.0, 2.0, 0.0]


def test_per_game_selection_ignores_game_length() -> None:
    g = _games([10, 1000])
    idx, _ = ss.select_per_game(ss.game_starts(g), 5.0, np.random.default_rng(0))
    assert np.bincount(g[idx]).tolist() == [5, 5]


def test_time_grid_weights_cover_the_grid() -> None:
    g = _games([3])
    ts = np.array([5.0, 5.5, 20.0])
    idx, w = ss.select_time_grid(ss.game_starts(g), ts, 1.0, np.random.default_rng(0))
    # The burst at 5.0-5.5 gets at most one grid point; the state at 5.5 is
    # in force until 20.0 and covers the rest of the grid.
    assert 1 in idx.tolist()
    assert w[idx.tolist().index(1)] >= 14
    assert w.sum() == 15


@pytest.fixture(scope='module')
def trial_model():  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4000, 3)).astype(np.float32)
    y = (X[:, 0] + 0.3 * X[:, 1] + rng.normal(scale=0.5, size=4000) > 0).astype(int)
    return lgb.train({'objective': 'binary', 'num_leaves': 8, 'verbose': -1},
                     lgb.Dataset(X, y), num_boost_round=10)


@pytest.mark.parametrize('kind', ss.DISTANCE_KINDS)
def test_distance_tables_are_symmetric_with_zero_diagonal(trial_model, kind: str) -> None:  # type: ignore[no-untyped-def]
    table = ss.build_distance_tables(trial_model.dump_model(), kind)
    assert table.shape[0] == 10
    assert np.allclose(table, table.transpose(0, 2, 1))
    assert np.allclose(np.diagonal(table, axis1=1, axis2=2), 0.0)
    assert (table >= 0).all()


def test_frac_counts_disagreeing_trees(trial_model) -> None:  # type: ignore[no-untyped-def]
    table = ss.build_distance_tables(trial_model.dump_model(), 'frac')
    X = np.array([[-2.0, 0, 0], [2.0, 0, 0]], dtype=np.float32)
    leaves = trial_model.predict(X, pred_leaf=True)
    d = sum(table[t, leaves[0, t], leaves[1, t]] for t in range(10))
    assert d == (leaves[0] != leaves[1]).sum()


def test_gain_is_larger_when_paths_part_near_the_root(trial_model) -> None:  # type: ignore[no-untyped-def]
    dump = trial_model.dump_model()
    edges = ss.build_distance_tables(dump, 'edges')[0]
    gain = ss.build_distance_tables(dump, 'gain')[0]
    root_gain = dump['tree_info'][0]['tree_structure']['split_gain']
    assert gain.max() == pytest.approx(root_gain, rel=1e-5)
    # Sibling leaves are 2 edges apart and part at their parent.
    assert edges[edges > 0].min() == 2


def test_novelty_window_suppresses_oscillation(trial_model) -> None:  # type: ignore[no-untyped-def]
    a = [-2.0, 0.0, 0.0]
    b = [2.0, 0.0, 0.0]
    X = np.array([a, b, a, b, a, b], dtype=np.float32)
    leaves = trial_model.predict(X, pred_leaf=True).astype(np.uint8)
    table = ss.build_distance_tables(trial_model.dump_model(), 'leaf')
    starts = ss.game_starts(np.zeros(6, dtype=np.int64))
    rng = np.random.default_rng(0)
    idx1, _ = ss.select_novelty(leaves, starts, table, 1e-6, 1, rng)
    idx2, _ = ss.select_novelty(leaves, starts, table, 1e-6, 2, rng)
    assert idx1.tolist() == [0, 1, 2, 3, 4, 5]  # last-kept only: every flip kept
    assert idx2.tolist() == [0, 1]              # window of 2: A and B once each

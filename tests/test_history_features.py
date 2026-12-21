"""Game-history columns of the 60-feature model (history_features.py): definitions, materializer and
export agreement, team swap."""
import datetime
import glob
from pathlib import Path

import numpy as np
import pytest

from event_codec import encode_game, materialize_entries
from history_features import HistoryTracker, game_history, HISTORY_NAMES
from symmetry import swap_teams

ROOT = Path(__file__).resolve().parents[1]


def test_tracker_definitions():
    tr = HistoryTracker()
    assert tr.row() == [0.0, 0.0, 35.0, 35.0, 35.0, 35.0]  # nothing yet: clock (5) + 30
    tr.kill(10.0, 0, False, True, True)   # blue kills a gold speed warrior: 2 upgrades, a soldier kill
    tr.advance(10.0)
    assert tr.row() == [2.0, 0.0, 0.0, 40.0, 40.0, 40.0]
    tr.kill(100.0, 0, False, False, True)  # blue kills a speed drone: 1 upgrade, not a soldier
    tr.advance(100.0)
    r = tr.row()
    assert r[0] == pytest.approx(2.0 * 0.5 + 1.0)  # 90 s half-life
    assert r[2] == 90.0
    tr.kill(130.0, 1, True, False, False)  # gold kills the blue queen
    tr.advance(190.0)
    r = tr.row()
    assert r[0] == pytest.approx(2.0 * 2 ** (-180 / 90) + 2 ** (-90 / 90))
    assert r[4:] == [220.0, 60.0]  # blue never killed a queen: clock + 30
    tr.advance(700.0)
    assert tr.row()[2:] == [400.0, 400.0, 400.0, 400.0]  # capped


def _events():
    t = datetime.datetime(2026, 1, 1, 12)
    s = lambda x: t + datetime.timedelta(seconds=x)
    return [(t, 'gamestart', '{}'),
            (s(.1), 'mapstart', '{map_day,True,0,False,17.26}'),
            (s(6), 'carryFood', '{3}'),
            (s(8), 'useMaiden', '{560,260,maiden_wings,3}'),       # gold 3 becomes a warrior
            (s(12), 'playerKill', '{100,100,4,3,Soldier}'),        # blue 4 kills it
            (s(20), 'playerKill', '{100,100,3,2,Queen}'),          # gold kills the blue queen
            (s(30), 'carryFood', '{7}'),
            (s(40), 'victory', '{Blue,military}')]


def test_materializer_rows_are_pre_event_and_do_not_change_the_54():
    ev = _events()
    packed = encode_game(ev.copy())
    X54, y, g, ts = materialize_entries([(1, packed)], berry_difficulty=True)
    X, y2, g2, ts2 = materialize_entries([(1, packed)], berry_difficulty=True, history=True)
    assert X.shape[1] == 60
    np.testing.assert_array_equal(X[:, :54], X54)
    np.testing.assert_array_equal(ts, ts2)
    H = dict(zip(HISTORY_NAMES, X[:, 54:].T))
    # rows: before 6 (carry), 8 (gate), 12 (kill), 20 (queen kill), 30 (carry), 40 (victory)
    np.testing.assert_allclose(H['uplost_ema90_b'], [0, 0, 0, 1, 2 ** (-8 / 90), 2 ** (-18 / 90)], rtol=1e-6)
    np.testing.assert_allclose(H['since_kill_soldier_b'], [35, 36, 38, 0, 8, 18])
    np.testing.assert_allclose(H['since_kill_queen_g'], [35, 36, 38, 42, 0, 10])
    np.testing.assert_allclose(H['uplost_ema90_g'], 0)
    ts_h, Hg = game_history(packed)
    np.testing.assert_allclose(ts_h, ts)
    np.testing.assert_array_equal(Hg, X[:, 54:])


def test_dropped_states_keep_full_history():
    from packed_games import read_packed_games
    import event_codec
    games = sorted(glob.glob(str(ROOT / 'tests/benchmark_events_00[01].csv.gz')))
    if not games:
        pytest.skip('no benchmark games')
    gd, order = event_codec._read_csv_games(str(ROOT / 'tests/benchmark_events_000.csv.gz'))
    entries = [(g, e) for g in order[:60] if (e := encode_game(list(gd[g]))) is not None]
    Xa, _, ga, ta = materialize_entries(entries, berry_difficulty=True, history=True)
    Xd, _, gd_, td = materialize_entries(entries, drop_state_probability=0.7, seed=3,
                                         berry_difficulty=True, history=True)
    assert 0 < len(Xd) < len(Xa)
    # every kept row equals a full-materialization row of the same game and time (several events can
    # share a timestamp, with different history: compare against all of them)
    rows = {}
    for i, (g, t) in enumerate(zip(ga, ta)):
        rows.setdefault((int(g), float(t)), []).append(Xa[i])
    for x, g, t in zip(Xd, gd_, td):
        assert any(np.array_equal(x, r) for r in rows[(int(g), float(t))])


def test_export_matches_codec():
    import event_codec
    from export_predictions import _vectorize_game
    gd, order = event_codec._read_csv_games(str(ROOT / 'tests/benchmark_events_000.csv.gz'))
    n = 0
    for g in order[:40]:
        packed = encode_game(list(gd[g]))
        v = _vectorize_game(list(gd[g]), False, True, True)
        if packed is None or v is None:
            continue
        X, *_ = materialize_entries([(g, packed)], berry_difficulty=True, history=True)
        Xe = np.asarray(v['states'], np.float32)
        if len(X) != len(Xe):
            continue
        assert Xe.shape[1] == 60
        # the codec stores centiseconds; the CSV path uses exact times
        np.testing.assert_allclose(Xe[:, 54:], X[:, 54:], atol=0.011)
        n += 1
    assert n > 20


def test_counterfactual_rows_carry_the_history():
    from export_predictions import _vectorize_game
    v = _vectorize_game(_events(), counterfactuals=True, berry_difficulty=True, history=True)
    for event_idx, name, vec in v['cf_entries']:
        if vec is not None:
            assert len(vec) == 60 and vec[54:] == v['states'][event_idx][54:]
    for event_idx, name, rows, terminal in v['br_entries']:
        for row in rows:
            assert len(row) == 60 and row[54:] == v['states'][event_idx][54:]


def test_swap_60():
    x = np.arange(60, dtype=np.float32).reshape(1, -1) + 1
    s, _ = swap_teams(x, np.array([1], np.int8))
    for a, b in ((54, 55), (56, 57), (58, 59), (52, 53)):
        assert s[0, a] == x[0, b] and s[0, b] == x[0, a]
    np.testing.assert_array_equal(swap_teams(s, np.array([0], np.int8))[0], x)

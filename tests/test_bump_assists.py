"""Unit tests for the opt-in bump-assist quality features."""
import csv
import gzip
import os
import tempfile

from game_quality_classifier.game_quality_features import (
    BUMP_FEATURE_COLUMNS, FEATURE_COLUMNS, compute_quality_features,
)

HEADER = ['id', 'timestamp', 'event_type', 'values', 'game_id']


def _game(rows: list[tuple[float, str, str]]) -> str:
    """Write one game (seconds offset, event_type, values) to a temp csv.gz."""
    fd, path = tempfile.mkstemp(suffix='.csv.gz')
    os.close(fd)
    rows = [(0.0, 'mapstart', '{map_day,True,0,False,17.26}'),
            (0.0, 'gamestart', '{map_day,True,0,False,17.26}')] + rows
    with gzip.open(path, 'wt', newline='') as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for i, (t, et, v) in enumerate(rows):
            w.writerow([i, f'2026-01-01 00:{int(t) // 60:02d}:{t % 60:06.3f}+00', et, v, 1])
    return path


def _features(rows: list[tuple[float, str, str]]) -> dict:
    path = _game(rows + [(100.0, 'victory', '{Blue,military}')])
    try:
        df = compute_quality_features(path, bump_assists=True)
    finally:
        os.remove(path)
    assert len(df) == 1
    return df.iloc[0].to_dict()


def test_bump_then_teammate_kill_is_assist_by_role():
    f = _features([
        # Blue warrior 4 (wings) bumps gold drone 3; blue queen 2 kills 3.
        (5.0, 'carryFood', '{4}'),
        (6.0, 'useMaiden', '{560,260,maiden_wings,4}'),
        (10.0, 'glance', '{500,500,4,3}'),
        (10.5, 'playerKill', '{500,500,2,3,Worker}'),
        # Drone 6 bumps gold queen 1, killed 3s later: outside the window.
        (20.0, 'glance', '{500,500,6,1}'),
        (23.0, 'playerKill', '{500,500,4,1,Queen}'),
        # Bumper kills the victim itself: not an assist.
        (30.0, 'glance', '{500,500,4,5}'),
        (30.2, 'playerKill', '{500,500,4,5,Worker}'),
    ])
    assert f['total_glances'] == 3
    assert f['bump_assists'] == 1
    assert f['bump_assists_by_warrior'] == 1
    assert f['bump_assists_by_drone'] == 0
    assert f['bump_assists_on_kill'] == 1
    assert f['bump_assist_players'] == 1


def test_snail_eat_assist_and_rider_role():
    f = _features([
        # Blue drone 6 bumps gold drone 3 into the snail ridden by blue 4.
        (5.0, 'getOnSnail', '{900,11,4}'),
        (8.0, 'glance', '{900,20,6,3}'),
        (8.4, 'snailEat', '{900,11,4,3}'),
        (12.0, 'playerKill', '{900,20,4,3,Worker}'),   # eat completes: not a 2nd kill
        # Rider 4 bumps gold drone 5, blue queen 2 kills it.
        (20.0, 'glance', '{900,20,4,5}'),
        (20.3, 'playerKill', '{900,20,2,5,Worker}'),
    ])
    assert f['bump_assists'] == 2
    assert f['bump_assists_on_snail_eat'] == 1
    assert f['bump_assists_by_drone'] == 1
    assert f['bump_assists_by_snail_rider'] == 1
    assert f['bump_assist_kill_frac'] == 1.0


def test_default_features_unchanged_by_bump_flag():
    path = _game([(10.0, 'glance', '{500,500,4,3}'),
                  (10.5, 'playerKill', '{500,500,2,3,Worker}'),
                  (100.0, 'victory', '{Blue,military}')])
    try:
        a = compute_quality_features(path)
        b = compute_quality_features(path, bump_assists=True)
    finally:
        os.remove(path)
    assert list(a.columns) == ['game_id'] + FEATURE_COLUMNS
    assert a[FEATURE_COLUMNS].equals(b[FEATURE_COLUMNS])
    assert set(BUMP_FEATURE_COLUMNS) <= set(b.columns)

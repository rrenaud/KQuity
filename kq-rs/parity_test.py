"""Parity tests: the Rust `kq` binary must reproduce the Python pipeline bit-for-bit.

Run from the repo root (builds the release binary on first use):
    pytest kq-rs/parity_test.py
"""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)  # map_structure.MapStructureInfos opens a relative path

KQ = os.path.join(REPO, 'kq-rs', 'target', 'release', 'kq')
BENCH = 'tests/benchmark_events_*.csv.gz'
LGB_MODEL = 'model_experiments/combined_li_qf/qf_200k_symaug_100l_100t_berryfix.mdl'
CB_MODEL = 'models/catboost_berryfix/model.cbm'  # Rust reads it through model.kq.json (catboost_to_kq.py)
HIST_MODEL = 'models/catboost_nl90/model.cbm'  # 60 features: the 54 + 6 game-history columns
MODELS = [pytest.param(LGB_MODEL, id='lightgbm'), pytest.param(CB_MODEL, id='catboost'),
          pytest.param(HIST_MODEL, id='catboost_history',
                       marks=pytest.mark.skipif(not os.path.exists(HIST_MODEL), reason='no history model'))]


def py_model(path: str):
    from win_model import load_win_model
    return load_win_model(path)


def py_features(model, path: str):
    """Features exactly as the model was trained on (54 columns with its own berry weights for CatBoost,
    60 with the game-history columns)."""
    from event_codec import fast_materialize_from_codec
    if not model.berry_difficulty:
        return fast_materialize_from_codec(path)
    return fast_materialize_from_codec(path, berry_difficulty=True, berry_weights=model.berry_weights,
                                       history=model.history)


@pytest.fixture(scope='session', autouse=True)
def build() -> None:
    subprocess.run(['cargo', 'build', '--release', '--workspace', '--quiet'], cwd=os.path.join(REPO, 'kq-rs'), check=True)


def kq(*args: str) -> None:
    subprocess.run([KQ, *args], check=True, capture_output=True)


def load(prefix: str) -> list[np.ndarray]:
    return [np.load(f'{prefix}_{k}.npy') for k in ('states', 'labels', 'game_ids', 'timestamps')]


def assert_same(py: tuple, rs: list) -> None:
    for a, b in zip(py, rs):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert np.array_equal(a, b)


@pytest.fixture(scope='session')
def bench_bin(tmp_path_factory: pytest.TempPathFactory) -> str:
    from event_codec import encode_csv_to_packed
    import packed_games as pg
    d = tmp_path_factory.mktemp('bin')
    encode_csv_to_packed(BENCH, str(d / 'py.kqg'))
    kq('encode', '--csv', BENCH, '--out', str(d / 'rs.kqg'))
    # zstd frames may differ between libzstd builds, so compare decoded games
    # (both Python decoders on both files), not file bytes.
    ref = pg.load_games(str(d / 'py.kqg'), backend='numpy')
    for f in ('py.kqg', 'rs.kqg'):
        for backend in ('numpy', 'native'):
            t = pg.load_games(str(d / f), backend=backend)
            assert np.array_equal(t.game_ids, ref.game_ids) and np.array_equal(t.offsets, ref.offsets)
            assert np.array_equal(t.buf, ref.buf), f'codec output differs ({f}, {backend})'
    return str(d / 'py.kqg')


def test_reads_legacy_v1(bench_bin: str, tmp_path) -> None:
    import packed_games as pg
    v1 = str(tmp_path / 'legacy.bin')
    pg.write_packed_games_v1(pg.read_packed_games(bench_bin), v1)
    kq('materialize', '--bin', v1, '--out', str(tmp_path / 'v1'))
    kq('materialize', '--bin', bench_bin, '--out', str(tmp_path / 'v2'))
    for a, b in zip(load(str(tmp_path / 'v1')), load(str(tmp_path / 'v2'))):
        assert np.array_equal(a, b)


def test_golden_benchmark(tmp_path) -> None:
    kq('materialize', '--csv', BENCH, '--out', str(tmp_path / 'rs'))
    exp = np.load('tests/benchmark_expected.npz')
    X, y, _, _ = load(str(tmp_path / 'rs'))
    assert np.array_equal(exp['states'].astype(np.float32), X)
    assert np.array_equal(exp['labels'], y)


@pytest.mark.parametrize('drop', [0.0, 0.9])
def test_csv_path(tmp_path, drop: float) -> None:
    from fast_materialize import fast_materialize
    kq('materialize', '--csv', BENCH, '--drop', str(drop), '--out', str(tmp_path / 'rs'))
    assert_same(fast_materialize(BENCH, drop), load(str(tmp_path / 'rs')))


@pytest.mark.parametrize('drop,seed', [(0.0, 42), (0.9, 7)])
def test_codec_path(tmp_path, bench_bin: str, drop: float, seed: int) -> None:
    from event_codec import fast_materialize_from_codec
    kq('materialize', '--bin', bench_bin, '--drop', str(drop), '--seed', str(seed), '--out', str(tmp_path / 'rs'))
    assert_same(fast_materialize_from_codec(bench_bin, drop, seed=seed), load(str(tmp_path / 'rs')))


def test_symmetry_augment(tmp_path, bench_bin: str) -> None:
    from event_codec import fast_materialize_from_codec
    from symmetry import swap_teams
    kq('materialize', '--bin', bench_bin, '--symmetry-augment', '--out', str(tmp_path / 'rs'))
    X, y, _, _ = fast_materialize_from_codec(bench_bin)
    sx, sy = swap_teams(X, y)
    Xr, yr, _, _ = load(str(tmp_path / 'rs'))
    assert np.array_equal(np.concatenate([X, sx]), Xr) and np.array_equal(np.concatenate([y, sy]), yr)


@pytest.mark.parametrize('drop', [0.0, 0.9])
def test_csv_path_berry_difficulty(tmp_path, drop: float) -> None:
    from fast_materialize import fast_materialize
    kq('materialize', '--csv', BENCH, '--drop', str(drop), '--berry-difficulty', '--out', str(tmp_path / 'rs'))
    py = fast_materialize(BENCH, drop, berry_difficulty=True)
    assert py[0].shape[1] == 54
    assert_same(py, load(str(tmp_path / 'rs')))


@pytest.mark.parametrize('drop,seed', [(0.0, 42), (0.9, 7)])
def test_codec_path_berry_difficulty(tmp_path, bench_bin: str, drop: float, seed: int) -> None:
    from event_codec import fast_materialize_from_codec
    kq('materialize', '--bin', bench_bin, '--drop', str(drop), '--seed', str(seed), '--berry-difficulty',
       '--out', str(tmp_path / 'rs'))
    assert_same(fast_materialize_from_codec(bench_bin, drop, seed=seed, berry_difficulty=True),
                load(str(tmp_path / 'rs')))


def test_symmetry_augment_berry_difficulty(tmp_path, bench_bin: str) -> None:
    from event_codec import fast_materialize_from_codec
    from symmetry import swap_teams
    kq('materialize', '--bin', bench_bin, '--symmetry-augment', '--berry-difficulty', '--out', str(tmp_path / 'rs'))
    X, y, _, _ = fast_materialize_from_codec(bench_bin, berry_difficulty=True)
    sx, sy = swap_teams(X, y)
    Xr, yr, _, _ = load(str(tmp_path / 'rs'))
    assert np.array_equal(np.concatenate([X, sx]), Xr) and np.array_equal(np.concatenate([y, sy]), yr)


def test_quality_features(tmp_path) -> None:
    from game_quality_classifier.game_quality_features import compute_quality_features, FEATURE_COLUMNS
    kq('quality-features', '--csv', BENCH, '--out', str(tmp_path / 'rs'))
    df = compute_quality_features(BENCH)
    assert np.array_equal(df['game_id'].values, np.load(tmp_path / 'rs_quality_game_ids.npy'))
    assert np.array_equal(df[FEATURE_COLUMNS].values, np.load(tmp_path / 'rs_quality_features.npy'))


@pytest.mark.parametrize('model_path', MODELS)
def test_predict(tmp_path, bench_bin: str, model_path: str) -> None:
    kq('predict', '--model', model_path, '--bin', bench_bin, '--out', str(tmp_path / 'rs'))
    m = py_model(model_path)
    X, _, _, _ = py_features(m, bench_bin)
    expected, got = m.predict(X), np.load(tmp_path / 'rs_pred.npy')
    if model_path == LGB_MODEL:
        assert np.array_equal(expected, got)
    else:  # CatBoost sums 599 trees in f64 on both sides; only the sigmoid's last bit can differ
        assert np.abs(expected - got).max() < 1e-12


def test_train_identical_model(tmp_path, bench_bin: str) -> None:
    import lightgbm as lgb
    from event_codec import fast_materialize_from_codec
    from symmetry import swap_teams
    kq('train', '--bin', bench_bin, '--symmetry-augment', '--drop', '0.5', '--seed', '3',
       '--leaves', '31', '--trees', '30', '--threads', '2', '--out', str(tmp_path / 'rs.mdl'))
    X, y, _, _ = fast_materialize_from_codec(bench_bin, 0.5, seed=3)
    sx, sy = swap_teams(X, y)
    params = {'num_leaves': 31, 'objective': 'binary', 'metric': 'binary_logloss',
              'boosting': 'gbdt', 'verbose': -1, 'num_threads': 2}
    py = lgb.train(params, lgb.Dataset(np.concatenate([X, sx]), np.concatenate([y, sy])), num_boost_round=30)
    rs = lgb.Booster(model_file=str(tmp_path / 'rs.mdl'))
    trees = lambda s: s[s.index('Tree=0'):s.index('end of trees')]
    assert trees(py.model_to_string()) == trees(rs.model_to_string())


@pytest.mark.parametrize('model_path', MODELS)
def test_eval_metrics(tmp_path, bench_bin: str, model_path: str) -> None:
    from eval_metrics import compute_standard_metrics, compute_calibration_metrics, compute_kq_metrics
    kq('eval', '--model', model_path, '--bin', bench_bin, '--json', str(tmp_path / 'm.json'))
    rs = json.load(open(tmp_path / 'm.json'))
    m = py_model(model_path)
    X, y, _, _ = py_features(m, bench_bin)
    p, yf = m.predict(X), y.astype(np.float64)
    for k, v in compute_standard_metrics(p, yf).items():
        assert rs['standard'][k] == pytest.approx(v, abs=1e-12)
    cal = compute_calibration_metrics(p, yf)
    assert rs['calibration']['bin_counts'] == cal['bin_counts']
    assert rs['calibration']['ece'] == pytest.approx(cal['ece'], abs=1e-12)
    kqm = compute_kq_metrics(m, X, yf)
    assert rs['kq']['egg_inversion_rate'] == kqm['egg_inversion_rate']  # same RandomState(42) sample
    assert rs['kq']['symmetry_deviation'] == pytest.approx(kqm['symmetry_deviation'], abs=1e-12)


@pytest.mark.parametrize('model_path', MODELS)
def test_export_counterfactuals(tmp_path, model_path: str) -> None:
    parts = tmp_path / 'parts'
    parts.mkdir()
    for i in range(16):
        os.symlink(os.path.join(REPO, f'tests/benchmark_events_{i:03d}.csv.gz'), parts / f'gameevents_{i:03d}.csv.gz')
    ids = ['1230684', '1231139', '1232007', '1233251', '1234400']
    subprocess.run([sys.executable, 'export_predictions.py', '--model', model_path, '--data-dir', str(parts),
                    '--counterfactuals', '--game-ids', *ids, '-o', str(tmp_path / 'py.json')],
                   check=True, capture_output=True)
    kq('export', '--model', model_path, '--csv', str(parts / 'gameevents_*.csv.gz'), '--counterfactuals',
       '--game-ids', *ids, '-o', str(tmp_path / 'rs.json'))
    py, rs = json.load(open(tmp_path / 'py.json')), json.load(open(tmp_path / 'rs.json'))
    py.pop('exported_at'), rs.pop('exported_at')
    assert len(py['games']) > 0 and py == rs


VERSION_VARIANTS = ['17.26', '"17.28 (BETA)"', '19.1', '20.11', '21.0.4', '21.0.9', '', 'VERSION UNKNOWN']


@pytest.fixture(scope='module')
def versioned_csv(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Benchmark games re-labelled with every game version (new game ids: id * 10 + variant)."""
    import csv
    import gzip
    import re
    d = tmp_path_factory.mktemp('versioned')
    keep: dict[str, list[list[str]]] = {}
    with gzip.open('tests/benchmark_events_000.csv.gz', 'rt') as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            keep.setdefault(row[4], []).append(row)
    dusk = [g for g, rows in keep.items() if any(r[2] == 'mapstart' and 'map_dusk' in r[3] for r in rows)]
    other = [g for g in keep if g not in dusk]
    with gzip.open(d / 'gameevents_000.csv.gz', 'wt', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        for gid in dusk[:6] + other[:6]:
            for k, v in enumerate(VERSION_VARIANTS):
                for r in keep[gid]:
                    vals = r[3]
                    if r[2] in ('gamestart', 'mapstart'):
                        vals = re.sub(r',[^,]*\}$', ',' + v + '}', vals)
                    w.writerow([r[0], r[1], r[2], vals, int(gid) * 10 + k])
    return str(d / 'gameevents_*.csv.gz')


def test_versioned_encode_matches_python(tmp_path, versioned_csv: str) -> None:
    from event_codec import encode_csv_to_packed
    import packed_games as pg
    import game_version as gv
    encode_csv_to_packed(versioned_csv, str(tmp_path / 'py.kqg'))
    kq('encode', '--csv', versioned_csv, '--out', str(tmp_path / 'rs.kqg'))
    a = pg.load_games(str(tmp_path / 'py.kqg'), backend='numpy')
    b = pg.load_games(str(tmp_path / 'rs.kqg'), backend='numpy')
    assert np.array_equal(a.game_ids, b.game_ids) and np.array_equal(a.offsets, b.offsets)
    assert np.array_equal(a.buf, b.buf)
    # every variant got the version id the table says
    got = {int(g) % 10: gv.unpack_header(int(h))[2] for g, h in zip(a.game_ids, a.headers)}
    assert got == {k: gv.version_id(v) for k, v in enumerate(VERSION_VARIANTS)}


@pytest.mark.parametrize('bd', [False, True])
def test_versioned_csv_and_codec_paths(tmp_path, versioned_csv: str, bd: bool) -> None:
    from event_codec import encode_csv_to_packed, fast_materialize_from_codec
    from fast_materialize import fast_materialize
    flag = ['--berry-difficulty'] if bd else []
    kq('materialize', '--csv', versioned_csv, *flag, '--out', str(tmp_path / 'csv'))
    py = fast_materialize(versioned_csv, 0.0, berry_difficulty=bd)
    assert_same(py, load(str(tmp_path / 'csv')))
    encode_csv_to_packed(versioned_csv, str(tmp_path / 'py.kqg'))
    kq('materialize', '--bin', str(tmp_path / 'py.kqg'), '--seed', '42', *flag, '--out', str(tmp_path / 'bin'))
    assert_same(fast_materialize_from_codec(str(tmp_path / 'py.kqg'), 0.0, seed=42, berry_difficulty=bd),
                load(str(tmp_path / 'bin')))
    # Dusk games on 20.11+ start with 60 berries instead of 66; other maps are unchanged
    X, ids = py[0], py[2]
    k_old, k_new = VERSION_VARIANTS.index('17.26'), VERSION_VARIANTS.index('20.11')
    lower = 0
    for base in set(int(i) // 10 for i in ids):
        a, b = X[ids == base * 10 + k_old][:, 51], X[ids == base * 10 + k_new][:, 51]
        assert (b <= a).all()
        lower += int((b < a).any())
    assert lower >= 1

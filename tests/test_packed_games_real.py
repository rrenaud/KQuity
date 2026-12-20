"""Equivalence of the legacy .bin (v1) and .kqg (v2) dataset files in KQ_hivemind_data.

For every real dataset that has both files, the v1 decode (the original
reader, inlined verbatim below) and the v2 decode must agree game by game:
ids, order and payload bytes, for both v2 decoders (Rust native, numpy) and
for the streaming reader.  Downstream consumers are also run on a sample from
each format and must produce identical outputs.

Data location: $KQ_DATA_DIR, default /home/rrenaud/projects/KQ_hivemind_data.
Skipped when the files are absent.

    pytest -v tests/test_packed_games_real.py
"""

import os
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

import packed_games as pg

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get('KQ_DATA_DIR', '/home/rrenaud/projects/KQ_hivemind_data')
DATASETS = [
    'logged_in_games/encoded/all_games',
    'quality_filtered/encoded/all_games',
    'late_tournament_games/encoded/all_games',
    'late_tournament_games_2026/encoded/all_games',
    'late_tournament_games_2026/encoded/wide_gt7teams_last10',
]
BACKENDS = ['numpy'] + (['native'] if pg.decoder_backend() == 'native' else [])
SAMPLE = 300
KQ = os.path.join(REPO, 'kq-rs', 'target', 'release', 'kq')


def legacy_read_packed_games(path: str):
    """event_codec.read_packed_games as of origin/main 27b53fa (v1 only), verbatim."""
    with open(path, 'rb') as f:
        (num_games,) = struct.unpack('<I', f.read(4))
        for _ in range(num_games):
            game_id, length = struct.unpack('<IH', f.read(6))
            data = f.read(length)
            yield game_id, data


def _pairs() -> list[tuple[str, str, str]]:
    out = []
    for name in DATASETS:
        v1, v2 = os.path.join(DATA, name + '.bin'), os.path.join(DATA, name + '.kqg')
        if os.path.exists(v1) and os.path.exists(v2):
            out.append((name, v1, v2))
    return out


PAIRS = _pairs()


@unittest.skipUnless(PAIRS, f'no .bin/.kqg dataset pairs under {DATA}')
class TestRealFilesEquivalent(unittest.TestCase):

    def test_all_datasets_present(self) -> None:
        self.assertEqual([p[0] for p in PAIRS], DATASETS)

    def test_every_game_identical(self) -> None:
        for name, v1, v2 in PAIRS:
            old = list(legacy_read_packed_games(v1))
            self.assertEqual(os.path.getsize(v1), 4 + sum(6 + len(d) for _, d in old))
            old_ids = np.array([g for g, _ in old], dtype=np.int64)
            for backend in BACKENDS:
                with self.subTest(dataset=name, decoder=backend):
                    t = pg.load_games(v2, backend=backend)
                    np.testing.assert_array_equal(t.game_ids, old_ids)  # ids and order
                    self.assertEqual(list(t), old)                     # payload bytes, game by game
                    streamed = [e for tb in pg.iter_tables(v2, backend=backend) for e in tb]
                    self.assertEqual(streamed, old)
            with self.subTest(dataset=name, reader='read_packed_games'):
                self.assertEqual(list(pg.read_packed_games(v2)), old)
                self.assertEqual(list(pg.read_packed_games(v1)), old)  # new code still reads v1
                np.testing.assert_array_equal(pg.read_game_ids(v2), old_ids)
            print(f'\n  {name}: {len(old):,} games identical '
                  f'({os.path.getsize(v1):,} B -> {os.path.getsize(v2):,} B) [{", ".join(BACKENDS)}]')


@unittest.skipUnless(PAIRS, f'no .bin/.kqg dataset pairs under {DATA}')
class TestDownstreamIdentical(unittest.TestCase):
    """Consumers produce identical outputs from v1 and v2 input (sampled)."""

    def test_materialize_entries(self) -> None:
        from event_codec import materialize_entries, fast_materialize_from_codec
        for name, v1, v2 in PAIRS:
            a = list(legacy_read_packed_games(v1))
            b = pg.load_games(v2).entries()
            rng = np.random.default_rng(0)
            idx = np.sort(rng.choice(len(a), size=min(SAMPLE, len(a)), replace=False))
            for drop, seed in ((0.0, 42), (0.5, 7)):
                with self.subTest(dataset=name, drop=drop):
                    ra = materialize_entries([a[i] for i in idx], drop, seed=seed)
                    rb = materialize_entries([b[i] for i in idx], drop, seed=seed)
                    self.assertGreater(len(ra[0]), 0)
                    for x, y in zip(ra, rb):
                        np.testing.assert_array_equal(x, y)
            with self.subTest(dataset=name, fn='fast_materialize_from_codec'):
                for x, y in zip(fast_materialize_from_codec(v1, max_games=SAMPLE),
                                fast_materialize_from_codec(v2, max_games=SAMPLE)):
                    np.testing.assert_array_equal(x, y)

    def test_combat_value_kills(self) -> None:
        from combat_value.kills import tally_kills
        name, v1, v2 = PAIRS[1] if len(PAIRS) > 1 else PAIRS[0]
        ra = tally_kills(v1, max_games=SAMPLE, progress=False)
        rb = tally_kills(v2, max_games=SAMPLE, progress=False)
        ra['meta'].pop('data'), rb['meta'].pop('data')
        self.assertGreater(ra['meta']['n_kills'], 0)
        self.assertEqual(ra, rb)

    def test_combat_value_kd_by_winprob(self) -> None:
        model_path = os.path.join(REPO, 'current_preferred_model.mdl')
        if not os.path.exists(model_path):
            self.skipTest('no current_preferred_model.mdl')
        from win_model import load_win_model
        from combat_value.kd_by_winprob import compute
        model = load_win_model(model_path)
        name, v1, v2 = PAIRS[1] if len(PAIRS) > 1 else PAIRS[0]
        ra = compute(v1, model, nb=20, max_games=100, progress=False)
        rb = compute(v2, model, nb=20, max_games=100, progress=False)
        ra['meta'].pop('data', None), rb['meta'].pop('data', None)
        self.assertEqual(ra, rb)

    def test_death_heatmap_targets(self) -> None:
        """The loader that replaced extract_kills_*.py's inline v1 parser agrees with it."""
        name, v1, v2 = PAIRS[1] if len(PAIRS) > 1 else PAIRS[0]
        legacy = {}
        with open(v1, 'rb') as f:
            (num_games,) = struct.unpack('<I', f.read(4))
            for rank in range(num_games):
                game_id, length = struct.unpack('<IH', f.read(6))
                header = f.read(1)[0]
                f.seek(length - 1, 1)
                legacy[game_id] = (rank, (header >> 1) & 0x3, bool(header & 1))
        sys.path.insert(0, os.path.join(REPO, 'death_heatmap_analysis'))
        import extract_kills_all_maps as ek
        old_path = ek.BIN_PATH
        try:
            ek.BIN_PATH = v2
            self.assertEqual(ek.load_targets(), legacy)
        finally:
            ek.BIN_PATH = old_path

    @unittest.skipUnless(os.path.exists(KQ), 'kq binary not built')
    def test_rust_kq_materialize(self) -> None:
        for name, v1, v2 in PAIRS:
            with self.subTest(dataset=name), tempfile.TemporaryDirectory() as d:
                for tag, path in (('v1', v1), ('v2', v2)):
                    subprocess.run([KQ, 'materialize', '--bin', path, '--max-games', '500', '--drop', '0.5',
                                    '--seed', '3', '--out', os.path.join(d, tag)], check=True, capture_output=True)
                for part in ('states', 'labels', 'game_ids', 'timestamps'):
                    a = np.load(os.path.join(d, f'v1_{part}.npy'))
                    b = np.load(os.path.join(d, f'v2_{part}.npy'))
                    self.assertGreater(len(a), 0)
                    np.testing.assert_array_equal(a, b)


if __name__ == '__main__':
    unittest.main()

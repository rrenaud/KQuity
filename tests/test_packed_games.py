"""Unit tests for packed_games.py (v2 .kqg format, v1 .bin compatibility)."""

import os
import random
import struct
import tempfile
import unittest

import numpy as np

import packed_games as pg
from event_codec import encode_csv_to_packed, read_packed_games, write_packed_games

BACKENDS = ['numpy'] + (['native'] if pg.decoder_backend() == 'native' else [])
BENCH = os.path.join(os.path.dirname(__file__), 'benchmark_events_*.csv.gz')


def _event(ts: int, op: int, payload: int) -> bytes:
    """One v1-encoded event (canonical timestamp form)."""
    out = bytearray([ts] if ts < 128 else [0x80 | (ts >> 8), ts & 0xFF])
    sz = pg.OPCODE_SIZES[op]
    out.append((op << 4) | ((payload >> (8 * (sz - 1))) & 0xF))
    if sz >= 2:
        out.append((payload >> (8 * (sz - 2))) & 0xFF)
    if sz == 3:
        out.append(payload & 0xFF)
    return bytes(out)


def _random_game(rng: random.Random, n_events: int) -> bytes:
    out = bytearray([rng.randrange(8)])
    for _ in range(n_events):
        op = rng.randrange(14)
        bits = 4 + 8 * (pg.OPCODE_SIZES[op] - 1)
        ts = rng.choice([0, 1, 127, 128, 6000, 32767, rng.randrange(32768)])
        out += _event(ts, op, rng.randrange(1 << bits))
    return bytes(out)


def _random_entries(seed: int, n: int) -> list[tuple[int, bytes]]:
    rng = random.Random(seed)
    games = [(rng.randrange(1 << 32), _random_game(rng, rng.choice([0, 1, 2, 50, 400]))) for _ in range(n)]
    games.append((0, bytes([5])))          # header-only game
    games.append((0xFFFFFFFF, _random_game(rng, 3)))
    return games


class TestRoundTrip(unittest.TestCase):

    def _roundtrip(self, entries: list[tuple[int, bytes]], **kw: int) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'x.kqg')
            pg.write_packed_games(entries, path, **kw)
            self.assertEqual(pg.file_version(path), 2)
            for backend in BACKENDS:
                with self.subTest(backend=backend):
                    t = pg.load_games(path, backend=backend)
                    self.assertEqual(list(t), entries)
                    streamed = [e for tb in pg.iter_tables(path, backend=backend) for e in tb]
                    self.assertEqual(streamed, entries)
            self.assertEqual(list(read_packed_games(path)), entries)
            self.assertEqual(pg.read_game_ids(path).tolist(), [g for g, _ in entries])

    def test_random_all_opcodes_and_extremes(self) -> None:
        # random payloads cover every opcode, full payload ranges (incl. snail x
        # wraparound in the delta coding), and 1/2-byte timestamps up to 32767
        self._roundtrip(_random_entries(0, 300))

    def test_chunk_boundaries(self) -> None:
        entries = _random_entries(1, 50)
        for chunk in (1, 2, 7, 4096):
            with self.subTest(chunk=chunk):
                self._roundtrip(entries, chunk_games=chunk)

    def test_empty_file(self) -> None:
        self._roundtrip([])

    def test_benchmark_games_match_v1(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            v2 = os.path.join(d, 'b.kqg')
            v1 = os.path.join(d, 'b.bin')
            encode_csv_to_packed(BENCH, v2)
            entries = list(read_packed_games(v2))
            self.assertGreater(len(entries), 100)
            pg.write_packed_games_v1(entries, v1)
            self.assertEqual(pg.file_version(v1), 1)
            self.assertEqual(list(read_packed_games(v1)), entries)
            self.assertLess(os.path.getsize(v2), 0.75 * os.path.getsize(v1))

    def test_oversize_games_skipped_like_v1(self) -> None:
        big = bytes([0]) + _event(0, 3, 4) * 40000  # > 65535 bytes
        entries = [(1, bytes([0])), (2, big), (3, bytes([1]))]
        with tempfile.TemporaryDirectory() as d:
            pg.write_packed_games(entries, os.path.join(d, 'a.kqg'))
            pg.write_packed_games_v1(entries, os.path.join(d, 'a.bin'))
            self.assertEqual(list(read_packed_games(os.path.join(d, 'a.kqg'))),
                             list(read_packed_games(os.path.join(d, 'a.bin'))))


class TestValidation(unittest.TestCase):

    def test_rejects_noncanonical_payload(self) -> None:
        # timestamp 5 written in the 2-byte form would not round-trip
        with tempfile.TemporaryDirectory() as d, self.assertRaises(ValueError):
            pg.write_packed_games([(1, bytes([0, 0x80, 0x05, 0x30]))], os.path.join(d, 'x.kqg'))

    def test_rejects_invalid_opcode_and_truncation(self) -> None:
        for bad in (bytes([0, 0, 0xE0]), bytes([0, 0, 0x80]), b''):
            with tempfile.TemporaryDirectory() as d, self.assertRaises(ValueError):
                pg.write_packed_games([(1, bad)], os.path.join(d, 'x.kqg'))

    def test_v1_strict(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'x.bin')
            pg.write_packed_games_v1([(1, bytes([0, 0, 0x30]))], p)
            with open(p, 'ab') as f:
                f.write(b'\0')
            with self.assertRaises(ValueError):
                list(read_packed_games(p))
            with open(p, 'wb') as f:
                f.write(struct.pack('<I', 5) + struct.pack('<IH', 1, 3) + b'\0\0\x30')
            with self.assertRaises(ValueError):
                list(read_packed_games(p))

    def test_unknown_version_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'x.kqg')
            pg.write_packed_games([(1, bytes([0, 0, 0x30]))], p)
            data = bytearray(open(p, 'rb').read())
            data[8] = 3
            open(p, 'wb').write(bytes(data))
            for backend in BACKENDS:
                with self.subTest(backend=backend), self.assertRaises(ValueError):
                    pg.load_games(p, backend=backend)

    def test_truncated_file_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'x.kqg')
            pg.write_packed_games(_random_entries(2, 20), p)
            data = open(p, 'rb').read()
            open(p, 'wb').write(data[:-40])  # truncated last zstd frame
            for backend in BACKENDS:
                with self.subTest(backend=backend), self.assertRaises(Exception):
                    pg.load_games(p, backend=backend)

    def test_legacy_fallback_path(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            v1 = os.path.join(d, 'all_games.bin')
            entries = _random_entries(3, 5)
            pg.write_packed_games_v1(entries, v1)
            self.assertEqual(list(read_packed_games(os.path.join(d, 'all_games.kqg'))), entries)

    def test_numpy_and_native_agree(self) -> None:
        if 'native' not in BACKENDS:
            self.skipTest('native decoder not built')
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'x.kqg')
            pg.write_packed_games(_random_entries(4, 500), p, chunk_games=64)
            a = pg.load_games(p, backend='numpy')
            b = pg.load_games(p, backend='native')
            np.testing.assert_array_equal(a.game_ids, b.game_ids)
            np.testing.assert_array_equal(a.offsets, b.offsets)
            np.testing.assert_array_equal(a.buf, b.buf)


class TestEventCodecReexports(unittest.TestCase):

    def test_event_codec_uses_shared_loader(self) -> None:
        import event_codec
        self.assertIs(event_codec.read_packed_games, pg.read_packed_games)
        self.assertIs(event_codec.write_packed_games, pg.write_packed_games)
        self.assertIs(write_packed_games, pg.write_packed_games)


if __name__ == '__main__':
    unittest.main()

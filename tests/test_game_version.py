"""Game version ids in the per-game header (game_version.py, game_versions.json)."""
import glob
import gzip
import json
import os
import random
import re
import unittest

import numpy as np

import game_version as gv
from event_codec import encode_game, materialize_entries, walk_game_states, _read_csv_games
from fast_materialize import NUM_FEATURES, _process_game
from preprocess import GameState
from map_structure import MapStructureInfos
from constants import Map

BENCH = os.path.join(os.path.dirname(__file__), 'benchmark_events_*.csv.gz')


def with_version(events: list, version: str) -> list:
    """Copy of a game's raw events with the version field of gamestart/mapstart replaced."""
    out = []
    for dt, et, vals in events:
        if et in ('gamestart', 'mapstart'):
            vals = re.sub(r',[^,]*\}$', ',' + version + '}', vals)
        out.append((dt, et, vals))
    return out


class VersionTableTest(unittest.TestCase):
    def test_table_is_valid(self) -> None:
        self.assertLessEqual(len(gv.VERSIONS), gv.MAX_VERSION_ID)
        self.assertEqual(len(set(gv.VERSIONS)), len(gv.VERSIONS))
        for v in gv.VERSIONS:
            self.assertEqual(gv.normalize_version(v), v)
            self.assertIsNotNone(gv._key(v))
            self.assertEqual(gv.version_name(gv.version_id(v)), v)

    def test_ids_are_stable(self) -> None:
        # Ids are baked into encoded datasets: the table is append-only.
        self.assertEqual(gv.version_id('17.26'), 1)
        self.assertEqual(gv.version_id('20.11'), 12)
        self.assertEqual(gv.version_id('21.0.7'), 21)

    def test_version_id_normalizes_and_floors(self) -> None:
        self.assertEqual(gv.version_id('"17.28 (BETA)"'), gv.version_id('17.28'))
        self.assertEqual(gv.version_id('"17.26 (BETA)"'), 1)
        self.assertEqual(gv.version_id('21.0.8'), gv.version_id('21.0.7'))  # unseen -> floor
        self.assertEqual(gv.version_id('20.7'), gv.version_id('20.6'))
        for junk in ('', '""', 'VERSION UNKNOWN', '16.0', 'x.y'):
            self.assertEqual(gv.version_id(junk), 0, junk)

    def test_header_roundtrip(self) -> None:
        for map_idx in range(4):
            for gol in (False, True):
                for vid in range(gv.MAX_VERSION_ID + 1):
                    self.assertEqual(gv.unpack_header(gv.pack_header(map_idx, gol, vid)), (map_idx, gol, vid))
        # Legacy headers (no version bits) decode as unknown.
        self.assertEqual(gv.unpack_header(0b101), (2, True, 0))

    def test_dusk_total_changes_at_20_11(self) -> None:
        dusk = lambda v: gv.total_berries('map_dusk', gv.version_id(v), 66)
        self.assertEqual([dusk(v) for v in ('17.26', '19.1', '20.9', '')], [66, 66, 66, 66])
        self.assertEqual([dusk(v) for v in ('20.11', '20.13', '21.0.4', '21.3')], [60, 60, 60, 60])
        for m in ('map_day', 'map_night', 'map_twilight'):
            self.assertEqual(gv.total_berries(m, gv.version_id('21.0.4'), 66), 66)

    def test_game_state(self) -> None:
        info = MapStructureInfos().get_map_info(Map.map_dusk, True)
        self.assertEqual(GameState(info).berries_available, 66)
        self.assertEqual(GameState(info, gv.version_id('21.0.4')).berries_available, 60)
        self.assertEqual(GameState(info, gv.version_id('21.0.4')).version_id, gv.version_id('21.0.4'))


class FamineRespawnTest(unittest.TestCase):
    def test_game_state_respawn(self) -> None:
        info = MapStructureInfos().get_map_info(Map.map_night, True)
        gs = GameState(info)
        for i in range(54):
            gs.respawn_berries_if_due(10.0 + i)
            gs.consume_berry(10.0 + i)
        self.assertEqual(gs.berries_available, 0)
        gs.respawn_berries_if_due(63.0 + gv.FAMINE_RESPAWN_S - 0.01)
        self.assertEqual(gs.berries_available, 0)
        gs.respawn_berries_if_due(63.0 + gv.FAMINE_RESPAWN_S)
        self.assertEqual(gs.berries_available, 54)
        gs.consume_berry(200.0)
        self.assertEqual(gs.berries_available, 53)

    def test_long_benchmark_game(self) -> None:
        # game 1232878 spends 69 berries (4 deposits, 65 gate uses) on a 66-berry map
        games, _ = _read_csv_games(BENCH)
        ev = games[1232878]
        n = len(ev)
        X = np.empty((n, NUM_FEATURES), np.float32)
        k = _process_game(list(ev), X, np.empty(n, np.int8), np.empty(n, np.float32), 0, 0.0, random.Random(0))
        col = X[:k, 51]
        self.assertGreaterEqual(float(col.min()), 0.0)
        self.assertEqual(float(col.min()), 0.0)  # it did run dry (famine)...
        i = int(np.argmax(col == 0.0))  # ...and the berries came back
        self.assertAlmostEqual(float(col[i:].max()), 66 / 70, places=5)


class VersionedGameTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        games, order = _read_csv_games(BENCH)
        cls.dusk = next(list(games[g]) for g in order
                        if any(et == 'mapstart' and 'map_dusk' in v for _, et, v in games[g]))

    def test_header_and_walk(self) -> None:
        old, new = (encode_game(with_version(self.dusk, v)) for v in ('17.26', '20.11'))
        assert old is not None and new is not None
        self.assertEqual(gv.unpack_header(old[0])[2], gv.version_id('17.26'))
        self.assertEqual(gv.unpack_header(new[0])[2], gv.version_id('20.11'))
        self.assertEqual(old[1:], new[1:])  # only the header differs
        self.assertEqual(old[0] & 7, new[0] & 7)  # map + orientation unchanged
        first = lambda enc: next(walk_game_states(enc))[1]
        self.assertEqual(first(old).berries_available, 66)
        self.assertEqual(first(new).berries_available, 60)
        self.assertEqual(first(new).version_id, gv.version_id('20.11'))

    def test_csv_and_codec_paths_agree(self) -> None:
        for v in ('17.26', '"17.28 (BETA)"', '20.11', '21.0.9', ''):
            ev = with_version(self.dusk, v)
            n = len(ev)
            X = np.empty((n, NUM_FEATURES), np.float32)
            y = np.empty(n, np.int8)
            ts = np.empty(n, np.float32)
            k = _process_game(list(ev), X, y, ts, 0, 0.0, random.Random(0))
            enc = encode_game(list(ev))
            assert enc is not None
            Xc, _, _, _ = materialize_entries([(1, enc)], drop_state_probability=0.0)
            self.assertEqual(Xc.shape[0], k)
            np.testing.assert_array_equal(Xc[:, 51], X[:k, 51], v)
        # the version actually changes the feature
        a = np.empty((len(self.dusk), NUM_FEATURES), np.float32)
        b = a.copy()
        for out, v in ((a, '17.26'), (b, '20.11')):
            _process_game(with_version(self.dusk, v), out, np.empty(len(a), np.int8), np.empty(len(a), np.float32),
                          0, 0.0, random.Random(0))
        self.assertLess(b[0, 51], a[0, 51])


class RetagTest(unittest.TestCase):
    def test_retag_adds_versions_and_is_idempotent(self) -> None:
        import tempfile
        import packed_games as pg
        from event_codec import encode_csv_to_packed
        from retag_game_versions import build_version_index, retag
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'g.kqg')
            encode_csv_to_packed(BENCH, path)
            before = pg.load_games(path)
            # strip the versions, as in a dataset encoded before they existed
            legacy = os.path.join(d, 'legacy.kqg')
            pg.write_packed_games(((int(g), bytes([before.payload(i)[0] & 7]) + before.payload(i)[1:])
                                   for i, g in enumerate(before.game_ids)), legacy)
            index = build_version_index(BENCH, procs=4)
            retag(legacy, index, write=True)
            after = pg.load_games(legacy)
            self.assertTrue(np.array_equal(after.buf, before.buf))  # identical to a fresh encode
            self.assertTrue(np.array_equal(after.game_ids, before.game_ids))
            self.assertGreater(int((after.buf[after.offsets[:-1]] >> 3 > 0).sum()), 0)
            retag(legacy, index, write=True)  # idempotent
            self.assertTrue(np.array_equal(pg.load_games(legacy).buf, before.buf))


if __name__ == '__main__':
    unittest.main()

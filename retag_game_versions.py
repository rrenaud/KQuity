#!/usr/bin/env python3
"""Add game version ids (game_version.py) to the headers of existing packed games files.

Datasets encoded before versions existed carry version id 0.  This rewrites each file with the
same games in the same order, changing only the version bits of every game's header byte; the
version comes from the `mapstart` event of the raw CSV (looked up by game id).  Games missing
from the CSV keep id 0.  Re-running is safe (a game that already has a version is checked, not
changed; a mismatch aborts).

    python retag_game_versions.py --csv-glob 'unfiltered_partitioned/gameevents_*.csv.gz' \\
        ~/KQ_hivemind_data/quality_filtered/encoded/all_games.kqg [...]   # dry run
    ... --write                                                           # rewrite in place
"""
import argparse
import collections
import csv
import glob
import gzip
import multiprocessing as mp
import os
import sys

import numpy as np

import game_version as gv
import packed_games as pg

COL_TYPE, COL_VALUES, COL_GAME_ID = 2, 3, 4


def _scan(path: str) -> dict[int, int]:
    out: dict[int, int] = {}
    with gzip.open(path, 'rt') as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if row[COL_TYPE] == 'mapstart':
                gid = int(row[COL_GAME_ID])
                if gid not in out:
                    vals = row[COL_VALUES][1:-1].split(',')
                    out[gid] = gv.version_id(vals[4]) if len(vals) > 4 else 0
    return out


def build_version_index(csv_glob: str, procs: int = 16) -> dict[int, int]:
    """game_id -> version id for every game with a mapstart in the CSV shards."""
    files = sorted(glob.glob(csv_glob))
    if not files:
        sys.exit(f'no files match {csv_glob}')
    index: dict[int, int] = {}
    with mp.Pool(min(procs, len(files))) as pool:
        for part in pool.imap_unordered(_scan, files):
            index.update(part)
    return index


def retag(path: str, index: dict[int, int], write: bool) -> collections.Counter:
    table = pg.load_games(path)
    ids = table.game_ids
    starts = table.offsets[:-1]
    old = table.buf[starts] >> 3
    new = np.array([index.get(int(g), 0) for g in ids], dtype=np.uint8)
    conflict = (old != 0) & (old != new)
    if conflict.any():
        sys.exit(f'{path}: {int(conflict.sum())} games already carry a different version; aborting')
    counts: collections.Counter = collections.Counter(gv.version_name(int(v)) for v in new)
    if write:
        buf = table.buf.copy()
        buf[starts] = (buf[starts] & 7) | (new << 3)
        tmp = path + '.tmp'
        pg.write_packed_games(((int(g), buf[table.offsets[i]:table.offsets[i + 1]].tobytes())
                               for i, g in enumerate(ids)), tmp)
        chk = pg.load_games(tmp)  # verify before replacing: same games, same order, same bytes but the version bits
        assert np.array_equal(chk.game_ids, ids) and np.array_equal(chk.offsets, table.offsets)
        assert np.array_equal(chk.buf[chk.offsets[:-1]] >> 3, new)
        mask = np.ones(len(chk.buf), bool)
        mask[chk.offsets[:-1]] = False
        assert np.array_equal(chk.buf[mask], table.buf[mask]), 'event bytes changed'
        assert np.array_equal(chk.buf[chk.offsets[:-1]] & 7, table.buf[starts] & 7), 'map/orientation changed'
        os.replace(tmp, path)
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('files', nargs='+')
    ap.add_argument('--csv-glob', required=True, help='raw gameevents CSV shards to read versions from')
    ap.add_argument('--write', action='store_true', help='rewrite the files in place (default: report only)')
    args = ap.parse_args()
    index = build_version_index(args.csv_glob)
    print(f'{len(index)} games with a version in {args.csv_glob}')
    for path in args.files:
        counts = retag(os.path.expanduser(path), index, args.write)
        n = sum(counts.values())
        print(f'{path}: {n} games, {"rewritten" if args.write else "dry run"}; no version: {counts.get(None, 0)}')
        print('   ' + ', '.join(f'{k}: {v}' for k, v in sorted(counts.items(), key=lambda kv: str(kv[0]))))


if __name__ == '__main__':
    main()

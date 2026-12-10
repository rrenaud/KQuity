"""Benchmark: legacy .bin (v1) vs .kqg (v2) packed games files, size and load time.

    python benchmark_packed_games.py [DATA_DIR]      # default /home/rrenaud/projects/KQ_hivemind_data

For every dataset with both files: on-disk size, and best-of-N load time, warm
(page cache) and cold (pages evicted with posix_fadvise DONTNEED) for
  v1 list      list(read_packed_games(.bin)) with the original v1 reader
  v2 list      list(read_packed_games(.kqg))  -> [(game_id, bytes)], what most readers do
  v2 arrays    load_games(.kqg)               -> flat ids/offsets/buffer (native decoder)
  v2 numpy     load_games(.kqg, backend='numpy'), the fallback without libkqg.so
  kq v1 / v2   Rust `kq materialize --max-games 1` (whole-file load + 1 game)
"""

import os
import struct
import subprocess
import sys
import tempfile
import time

import packed_games as pg

DATA = sys.argv[1] if len(sys.argv) > 1 else '/home/rrenaud/projects/KQ_hivemind_data'
NAMES = ['logged_in_games/encoded/all_games', 'quality_filtered/encoded/all_games',
         'late_tournament_games/encoded/all_games', 'late_tournament_games_2026/encoded/all_games',
         'late_tournament_games_2026/encoded/wide_gt7teams_last10']
KQ = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kq-rs', 'target', 'release', 'kq')
REPEATS = int(os.environ.get('REPEATS', 7))


def legacy_read(path: str):
    with open(path, 'rb') as f:
        (n,) = struct.unpack('<I', f.read(4))
        for _ in range(n):
            g, ln = struct.unpack('<IH', f.read(6))
            yield g, f.read(ln)


def evict(path: str) -> None:
    fd = os.open(path, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)


def best_ms(fn, path: str, cold: bool, k: int = REPEATS) -> float:
    best = float('inf')
    for _ in range(k):
        if cold:
            evict(path)
        t0 = time.perf_counter()
        fn(path)
        best = min(best, time.perf_counter() - t0)
    return best * 1e3


def kq_load(path: str) -> None:
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([KQ, 'materialize', '--bin', path, '--max-games', '1', '--out', os.path.join(d, 'x')],
                       check=True, capture_output=True)


def main() -> None:
    print(f'decoder: {pg.decoder_backend()}, best of {REPEATS}; load average {os.getloadavg()[0]:.1f}')
    for name in NAMES:
        v1, v2 = os.path.join(DATA, name + '.bin'), os.path.join(DATA, name + '.kqg')
        if not (os.path.exists(v1) and os.path.exists(v2)):
            continue
        s1, s2 = os.path.getsize(v1), os.path.getsize(v2)
        print(f'\n{name}: {s1:,} B -> {s2:,} B ({100 * (1 - s2 / s1):.1f}% smaller)')
        for cold in (False, True):
            r = {
                'v1 list': best_ms(lambda p: list(legacy_read(p)), v1, cold),
                'v2 list': best_ms(lambda p: list(pg.read_packed_games(p)), v2, cold),
                'v2 arrays': best_ms(pg.load_games, v2, cold),
                'v2 numpy': best_ms(lambda p: pg.load_games(p, backend='numpy'), v2, cold, max(2, REPEATS // 3)),
            }
            if os.path.exists(KQ):
                r['kq v1'] = best_ms(kq_load, v1, cold, 3)
                r['kq v2'] = best_ms(kq_load, v2, cold, 3)
            print(f"  {'cold' if cold else 'warm'}: " + ' | '.join(f'{k} {v:7.1f}ms' for k, v in r.items()))


if __name__ == '__main__':
    main()

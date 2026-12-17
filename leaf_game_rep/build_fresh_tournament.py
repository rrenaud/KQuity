#!/usr/bin/env python3
"""Pull the 2026 late-tournament holdout games (wide set, 1,239 games) out of the unfiltered CSV shards."""
import csv
import glob
import gzip
import os
from multiprocessing import Pool

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IDS = os.path.join(REPO, '..', 'KQ_hivemind_data', 'late_tournament_games_2026',
                   'wide_gt7teams_last10_game_ids.txt')
OUT = os.path.join(REPO, 'leaf_game_rep', 'cache', 'fresh', 'tourn2026.csv.gz')
ids = {line.strip() for line in open(IDS) if line.strip()}


def scan(path):
    with gzip.open(path, 'rt') as f:
        r = csv.reader(f)
        next(r)
        return [row for row in r if row[-1] in ids]


if __name__ == '__main__':
    shards = [p for p in sorted(glob.glob(os.path.join(REPO, 'unfiltered_partitioned', 'gameevents_*.csv.gz')))
              if int(os.path.basename(p)[11:-7]) >= 920]
    with Pool(4) as pool:
        rows = [row for part in pool.map(scan, shards) for row in part]
    with gzip.open(OUT, 'wt', newline='') as f:
        w = csv.writer(f)
        w.writerow(['id', 'timestamp', 'event_type', 'values', 'game_id'])
        w.writerows(rows)
    print(len(rows), 'events,', len({r[-1] for r in rows}), 'of', len(ids), 'games')

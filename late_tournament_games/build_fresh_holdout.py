#!/usr/bin/env python3
"""Late-tournament holdout from games on/after a date (default: the 2026-01-16 HiveMind refresh).

Re-clusters tournaments over the current game.csv (tournament_clustering.py), then applies the
original rule (tournaments with > MIN_TEAMS teams, last N matches by time) restricted to games
starting on/after --since. Writes ids and packed games files (.kqg) (from an encoded unfiltered .kqg/.bin)
for the strict rule (>15 teams, last 5 matches; same rule as late_tournament_games/) and a
wider rule with enough games to resolve sub-milli-nat differences.

    python late_tournament_games/build_fresh_holdout.py \\
        --encoded temporal_quality/cache/unfiltered_all.kqg \\
        --out-dir ~/projects/KQ_hivemind_data/late_tournament_games_2026

Output: OUT/tournament_clustering.json, OUT/<name>_game_ids.txt, OUT/encoded/<name>.kqg with
name in {all_games (strict), wide_gt7teams_last10}.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, ROOT]

import pandas as pd

from event_codec import read_packed_games, write_packed_games
from extract_late_tournament_games import get_late_tournament_game_ids
from tournament_clustering import cluster_tournaments, load_clustering, save_clustering

RULES = {'all_games': (15, 5), 'wide_gt7teams_last10': (7, 10)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--game-csv', default=os.path.join(ROOT, 'unfiltered_partitioned/game.csv'))
    ap.add_argument('--encoded', required=True, help='packed games file (.kqg or legacy .bin) containing (at least) the selected games')
    ap.add_argument('--since', default='2026-01-16')
    ap.add_argument('--out-dir', required=True)
    args = ap.parse_args()
    out = os.path.expanduser(args.out_dir)
    os.makedirs(os.path.join(out, 'encoded'), exist_ok=True)

    games = pd.read_csv(args.game_csv)
    clustering = os.path.join(out, 'tournament_clustering.json')
    if not os.path.exists(clustering):
        save_clustering(*cluster_tournaments(games), clustering)
    _, tournaments = load_clustering(clustering)

    start = pd.to_datetime(games['start_time'], utc=True, format='mixed')
    fresh = games[start >= pd.Timestamp(args.since, tz='UTC')]
    sets = {name: get_late_tournament_game_ids(fresh, tournaments, mt, n) for name, (mt, n) in RULES.items()}

    want = set().union(*sets.values())
    entries = {g: d for g, d in read_packed_games(args.encoded) if g in want}
    for name, ids in sets.items():
        with open(os.path.join(out, f'{name}_game_ids.txt'), 'w') as f:
            f.writelines(f'{g}\n' for g in sorted(ids))
        have = sorted(g for g in ids if g in entries)
        write_packed_games(((g, entries[g]) for g in have), os.path.join(out, 'encoded', f'{name}.kqg'))
        print(f'{name}: {len(ids):,} games, {len(have):,} encoded')


if __name__ == '__main__':
    main()

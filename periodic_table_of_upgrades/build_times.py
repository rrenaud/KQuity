r"""Measure when in a game teams have each formation.

Each formation has the seconds that teams spent in it during each slice of game time. The last
slice also holds everything later.

Run with the current KQuity checkout on PYTHONPATH and the game-ID files from
build_cohorts.py for the same packed QF dataset:

    PYTHONPATH=/path/to/KQuity python periodic_table_of_upgrades/build_times.py \
        --data quality_filtered/encoded/all_games.kqg \
        --tournament-ids /tmp/formation-stats/tournament_ids.txt \
        --late-tournament-ids /tmp/formation-stats/late_tournament_ids.txt \
        --output periodic_table_of_upgrades/formation_times.js
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
import json
from pathlib import Path

import numpy as np

from event_codec import walk_game_events
from game_version import unpack_header
from packed_games import read_packed_games
from worker_state_values.team_state_value import build_worker_state_index

STATE_INDEX = build_worker_state_index()
MAPS = ("day", "night", "dusk", "twilight")
COHORTS = ("qf", "tournament", "late_tournament")
SLICE = 10  # Seconds.
SLICES = 19


def initialize(tournament, late):
    global tournament_ids, late_ids
    tournament_ids = tournament
    late_ids = late


def formation_index(team_state):
    counts = [0, 0, 0, 0]
    for worker in team_state.workers:
        counts[int(worker.has_speed) + 2 * int(worker.has_wings)] += 1
    return STATE_INDEX[tuple(counts)]


def add_time(table, formation, start, end):
    """Split the seconds from start to end over the slices they fall in."""
    while start < end:
        index = min(int(start // SLICE), SLICES - 1)
        stop = end if index == SLICES - 1 else min(end, (index + 1) * SLICE)
        table[formation, index] += stop - start
        start = stop


def summarize(entries):
    totals = np.zeros((len(COHORTS), len(MAPS), len(STATE_INDEX), SLICES))
    for game_id, encoded in entries:
        map_idx, _, _ = unpack_header(encoded[0])
        seconds = np.zeros((len(STATE_INDEX), SLICES))
        previous = 0
        game = None
        # Each event comes with the state that held since the one before it.
        for timestamp, _, _, game in walk_game_events(encoded):
            for team in game.teams:
                add_time(seconds, formation_index(team), max(0, previous), timestamp)
            previous = timestamp
        if game is None or game.winning_team is None:
            continue
        for cohort, included in enumerate((True, game_id in tournament_ids, game_id in late_ids)):
            if included:
                totals[cohort, map_idx] += seconds
    return totals


def batches(entries, size):
    while batch := list(islice(entries, size)):
        yield batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--tournament-ids", type=Path, required=True)
    parser.add_argument("--late-tournament-ids", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    tournament = set(map(int, args.tournament_ids.read_text().split()))
    late = set(map(int, args.late_tournament_ids.read_text().split()))
    entries = islice(read_packed_games(args.data), args.limit)
    totals = 0
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(tournament, late)) as pool:
        for result in pool.map(summarize, batches(entries, 1000)):
            totals = totals + result
    data = {"slice": SLICE}
    for c, cohort in enumerate(COHORTS):
        data[cohort] = {"overall": totals[c].sum(axis=0), **{name: totals[c, m] for m, name in enumerate(MAPS)}}
        data[cohort] = {name: np.rint(values).astype(int).tolist() for name, values in data[cohort].items()}
    args.output.write_text("const FORMATION_TIMES = " + json.dumps(data, separators=(",", ":")) + ";\n")


if __name__ == "__main__":
    main()

r"""Find which formations' win rates clearly differ between maps and between sets of games.

A team's events within one game all share one result, so games are the unit here, not events. Each
game's pull on the difference between two win rates gives its standard error, including where the
two sets share games. Within each pair, at most about 5% of the marked formations should be chance
(Benjamini-Hochberg).

Run with the current KQuity checkout on PYTHONPATH and the game-ID files from
build_cohorts.py for the same packed QF dataset:

    PYTHONPATH=/path/to/KQuity python periodic_table_of_upgrades/build_switches.py \
        --data quality_filtered/encoded/all_games.kqg \
        --tournament-ids /tmp/formation-stats/tournament_ids.txt \
        --late-tournament-ids /tmp/formation-stats/late_tournament_ids.txt \
        --output periodic_table_of_upgrades/clear_switches.js
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, islice
import json
import math
from pathlib import Path

import numpy as np

from event_codec import materialize_entries
from packed_games import read_packed_games
from worker_state_values.team_state_value import (
    MAP_FEATURE_OFFSET,
    MAP_NAMES,
    _build_worker_lookup,
    build_worker_state_index,
    extract_worker_state_indices,
)

LOOKUP = _build_worker_lookup(build_worker_state_index())
FORMATIONS = 35
MAPS = ("overall", *MAP_NAMES)
MIN_SAMPLES = 100  # Stretches of a formation, as on the page.
FALSE_SHARE = 0.05


def per_game(entries):
    """Events, wins and separate stretches of each formation in each game."""
    features, blue_won, ids, _ = materialize_entries(entries, drop_state_probability=0.0)
    games, row = np.unique(ids, return_inverse=True)
    events, wins, stretches = (np.zeros((len(games), FORMATIONS), np.int32) for _ in range(3))
    maps = np.zeros(len(games), np.int8)
    maps[row] = np.argmax(features[:, MAP_FEATURE_OFFSET:MAP_FEATURE_OFFSET + 4], axis=1)
    new_game = np.r_[True, ids[1:] != ids[:-1]]
    blue_won = blue_won.astype(int)
    blue, gold = extract_worker_state_indices(features, LOOKUP)
    for formation, won in ((blue, blue_won), (gold, 1 - blue_won)):
        np.add.at(events, (row, formation), 1)
        np.add.at(wins, (row, formation), won)
        changed = new_game | np.r_[True, formation[1:] != formation[:-1]]
        np.add.at(stretches, (row[changed], formation[changed]), 1)
    return games, maps, events, wins, stretches


def clear(p_values):
    ranked = np.sort(p_values)
    passed = np.nonzero(ranked <= FALSE_SHARE * np.arange(1, len(ranked) + 1) / len(ranked))[0]
    return p_values <= (ranked[passed[-1]] if len(passed) else -1)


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
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        parts = pool.map(per_game, batches(read_packed_games(args.data), 1000))
        games, maps, events, wins, stretches = map(np.concatenate, zip(*parts))

    def listed(path):
        return np.isin(games, np.array(path.read_text().split(), dtype=games.dtype))

    cohorts = {"qf": np.ones(len(games), bool), "tournament": listed(args.tournament_ids),
               "late_tournament": listed(args.late_tournament_ids)}
    views = {}
    for cohort, included in cohorts.items():
        for m, name in enumerate(MAPS):
            chosen = included & ((m == 0) | (maps == m - 1))
            total = np.maximum(events[chosen].sum(axis=0), 1)
            rate = wins[chosen].sum(axis=0) / total
            pull = np.zeros((len(games), FORMATIONS))
            pull[chosen] = (wins[chosen] - rate * events[chosen]) / total
            views[f"{cohort} {name}"] = rate, pull, stretches[chosen].sum(axis=0) >= MIN_SAMPLES

    pairs = [(f"{c} {a}", f"{c} {b}") for c in cohorts for a, b in combinations(MAPS, 2)]
    pairs += [(f"{a} {m}", f"{b} {m}") for m in MAPS for a, b in combinations(cohorts, 2)]
    data = {}
    for a, b in pairs:
        (rate_a, pull_a, enough_a), (rate_b, pull_b, enough_b) = views[a], views[b]
        shown = enough_a & enough_b
        error = np.sqrt(((pull_b - pull_a) ** 2).sum(axis=0))[shown]
        z = np.abs(rate_b - rate_a)[shown] / error
        marks = np.zeros(FORMATIONS, int)
        marks[shown] = clear(np.array([math.erfc(value / math.sqrt(2)) for value in z]))
        data[f"{a}|{b}"] = "".join(map(str, marks))
    args.output.write_text("const CLEAR_SWITCHES = " + json.dumps(data, separators=(",", ":")) + ";\n")


if __name__ == "__main__":
    main()

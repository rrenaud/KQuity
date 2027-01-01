r"""Count how often each lineup beats each other one, for the lineup difference page.

Every moment of every game is one lineup against another. Moments within a game all share one result,
so games are counted too: how many had each matchup, and how many had each lead in speed and warriors.

Run with the KQuity checkout on PYTHONPATH, and the game-ID files from periodic_table_of_upgrades/build_cohorts.py:

    PYTHONPATH=. python lineup_diffs/build_lineup_diffs.py \
        --data quality_filtered/encoded/all_games.kqg \
        --tournament-ids /tmp/formation-stats/tournament_ids.txt \
        --late-tournament-ids /tmp/formation-stats/late_tournament_ids.txt \
        --times periodic_table_of_upgrades/formation_times.js \
        --output lineup_diffs/matchups.js

The times are how long teams have each lineup, from periodic_table_of_upgrades/build_times.py.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import islice, permutations
import json
from pathlib import Path

import numpy as np

from event_codec import materialize_entries
from packed_games import read_packed_games
from worker_state_values.team_state_value import (
    MAP_FEATURE_OFFSET,
    MAP_NAMES,
    _build_worker_lookup,
    build_worker_state_index,
    enumerate_worker_states,
    extract_worker_state_indices,
)

LINEUPS = np.array(enumerate_worker_states())  # Drones, speed drones, warriors, speed warriors.
LOOKUP = _build_worker_lookup(build_worker_state_index())
COUNT = len(LINEUPS)
SPEED, WARRIORS = LINEUPS[:, 1] + LINEUPS[:, 3], LINEUPS[:, 2] + LINEUPS[:, 3]
LEAD = 9 * (WARRIORS[:, None] - WARRIORS[None] + 4) + SPEED[:, None] - SPEED[None] + 4  # A square of the 9 x 9 map.
COHORTS = {"qf": [0, 1, 2], "tournament": [1, 2], "late_tournament": [2]}  # Kinds of game in each.


def initialize(tournament, late):
    global tournament_ids, late_ids
    tournament_ids = tournament
    late_ids = late


def tally(entries):
    """Moments, wins and games of each matchup, and games of each lead, by kind of game and map."""
    features, blue_won, games, _ = materialize_entries(entries, drop_state_probability=0.0)
    kind = np.isin(games, tournament_ids).astype(int) + np.isin(games, late_ids)
    maps = np.argmax(features[:, MAP_FEATURE_OFFSET:MAP_FEATURE_OFFSET + 4], axis=1)
    view = 4 * kind + maps
    blue, gold = extract_worker_state_indices(features, LOOKUP)
    blue_won = blue_won.astype(np.int64)
    game = np.unique(games, return_inverse=True)[1]
    counts = np.zeros((3, 12, COUNT, COUNT), np.int64)
    leads = np.zeros((12, 81), np.int64)
    for own, other, won in ((blue, gold, blue_won), (gold, blue, 1 - blue_won)):
        np.add.at(counts[0], (view, own, other), 1)
        np.add.at(counts[1], (view, own, other), won)
    # A game counts once for a matchup and its mirror image, whichever team had which side.
    size, views_of = game.max() + 1, np.zeros(game.max() + 1, int)
    views_of[game] = view
    pairs = np.unique(np.r_[game * COUNT**2 + blue * COUNT + gold, game * COUNT**2 + gold * COUNT + blue])
    np.add.at(counts[2], (views_of[pairs // COUNT**2], pairs % COUNT**2 // COUNT, pairs % COUNT), 1)
    squares = np.unique(np.r_[game * 81 + LEAD[blue, gold], game * 81 + LEAD[gold, blue]])
    np.add.at(leads, (views_of[squares // 81], squares % 81), 1)
    return counts, leads, np.bincount(views_of, minlength=12)


def choose_typical(share, size):
    """The few lineups that stay closest to what teams have, over all the seconds of all games.

    Two lineups are as far apart as the speed and warriors to change when their workers are paired up best.
    Being twice as far counts four times as much, so the choice is spread out as well as common.
    """
    workers = np.array([np.repeat([[0, 0], [1, 0], [0, 1], [1, 1]], lineup, axis=0) for lineup in LINEUPS])
    apart = np.min([np.abs(workers[:, None] - workers[None][:, :, list(order)]).sum(axis=(2, 3))
                    for order in permutations(range(4))], axis=0)
    cost = lambda chosen: share @ apart[:, chosen].min(axis=1) ** 2
    best = None
    for seed in range(40):
        chosen = list(np.random.default_rng(seed).permutation(COUNT)[:size])
        improved = True
        while improved:
            improved = False
            for place in range(size):
                for lineup in set(range(COUNT)) - set(chosen):
                    other = chosen[:place] + [lineup] + chosen[place + 1:]
                    if cost(other) < cost(chosen) - 1e-12:
                        chosen, improved = other, True
        if best is None or cost(chosen) < cost(best) - 1e-12:
            best = chosen
    # Every lineup is a variation of the closest one, or of the most common of those equally close.
    best.sort(key=lambda lineup: -share[lineup])
    closest = np.array(best)[apart[:, best].argmin(axis=1)]
    return {"lineups": sorted(map(int, best)), "closest": closest.tolist(),
            "near": round(float(share @ (apart[:, best].min(axis=1) <= 1)), 4)}


def batches(entries, size):
    while batch := list(islice(entries, size)):
        yield batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--tournament-ids", type=Path, required=True)
    parser.add_argument("--late-tournament-ids", type=Path, required=True)
    parser.add_argument("--times", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    ids = [np.array(path.read_text().split(), np.int64) for path in (args.tournament_ids, args.late_tournament_ids)]
    totals = (0, 0, 0)
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=ids) as pool:
        for part in pool.map(tally, batches(read_packed_games(args.data), 1500)):
            totals = [total + counts for total, counts in zip(totals, part)]
    views = {}
    upper = np.triu_indices(COUNT)
    for cohort, kinds in COHORTS.items():
        for m, name in enumerate(("overall", *MAP_NAMES)):
            rows = [4 * k + at for k in kinds for at in (range(4) if m == 0 else [m - 1])]
            counts, leads, games = (total[:, rows].sum(axis=1) if total.ndim == 4 else total[rows].sum(axis=0) for total in totals)
            moments, wins, shared = (count[upper] for count in counts)
            # The other half is the same matchups seen from the other side.
            views[f"{cohort} {name}"] = {"games": int(games), "moments": moments.tolist(), "wins": wins.tolist(),
                                         "matchupGames": shared.tolist(), "leadGames": leads.tolist()}
    times = json.loads(args.times.read_text().split("=", 1)[1].rstrip().rstrip(";"))
    seconds = np.array(times["qf"]["overall"]).sum(axis=1)
    typical = {size: choose_typical(seconds / seconds.sum(), size) for size in (8, 10)}
    data = {"lineups": LINEUPS.tolist(), "typical": typical, "views": views}
    args.output.write_text("const MATCHUPS = " + json.dumps(data, separators=(",", ":")) + ";\n")


if __name__ == "__main__":
    main()

r"""Count how often each lineup beats each other one, for the lineup difference page.

Every moment of every game is one lineup against another. Moments within a game all share one result,
so games are counted too: how many had each matchup, and how many had each lead in speed and warriors.
The errors are half the width of a 95% range, in points, and they vary whole games rather than moments.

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


SPOT = 5 * WARRIORS + SPEED  # A square of the 5 x 5 map of one team.


def initialize(tournament, late, typical):
    global tournament_ids, late_ids, typical_place
    tournament_ids = tournament
    late_ids = late
    # Where each typical lineup is in the list of them, and -1 for the others.
    typical_place = np.full(COUNT, -1)
    typical_place[typical] = np.arange(len(typical))


def per_game(game, group, won):
    """Moments and wins of each group in each game that has it, as (game, group, moments, wins)."""
    width = group.max() + 1
    keys, at = np.unique(game * width + group, return_inverse=True)
    return keys // width, keys % width, np.bincount(at), np.bincount(at, won)


def squares_of(view, group, size, moments, wins):
    """Sums over games that give the error of a win rate: of moments², moments × wins and wins²."""
    sums = np.zeros((3, 12, size))
    for total, values in zip(sums, (moments**2, moments * wins, wins**2)):
        np.add.at(total, (view, group), values)
    return sums


def rate_error(sums, hits, all_):
    """Half the 95% range of hits / all_, in points, where games are what varies.

    The sums over games are of all², all × hits and hits².
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = hits / all_
        variance = (sums[2] - 2 * rate * sums[1] + rate**2 * sums[0]) / all_**2
    return np.nan_to_num(196 * np.sqrt(np.maximum(variance, 0)))


def tally(entries):
    """Counts of each matchup, lead and spot against a typical lineup, by kind of game and map, and sums for errors."""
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

    # The same from both sides, added up within each game.
    both = np.r_[game, game]
    own, other, won = np.r_[blue, gold], np.r_[gold, blue], np.r_[blue_won, 1 - blue_won]
    at, pair, moments, wins = per_game(both, own * COUNT + other, won)
    pair_sums = squares_of(views_of[at], pair, COUNT**2, moments, wins)
    lead_at, lead, lead_moments, lead_wins = per_game(both, LEAD[own, other], won)
    lead_sums = squares_of(views_of[lead_at], lead, 81, lead_moments, lead_wins)
    # How much of its lead each matchup is, in the same game.
    in_lead = np.zeros((size, 81), np.int64)
    in_lead[lead_at, lead] = lead_moments
    seen_cross = np.zeros((12, COUNT**2))
    np.add.at(seen_cross, (views_of[at], pair), moments * in_lead[at, LEAD.ravel()[pair]])
    against = typical_place[other] >= 0
    at, spot, moments, wins = per_game(both[against], 25 * typical_place[other[against]] + SPOT[own[against]], won[against])
    spots = 25 * (typical_place.max() + 1)
    against_sums = squares_of(views_of[at], spot, spots, moments, wins)
    against_counts = np.zeros((2, 12, spots))
    np.add.at(against_counts[0], (views_of[at], spot), moments)
    np.add.at(against_counts[1], (views_of[at], spot), wins)
    return counts, leads, np.bincount(views_of, minlength=12), pair_sums, lead_sums, seen_cross, against_sums, against_counts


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


def short(numbers):
    """Rounded to a tenth, without the .0 of whole numbers."""
    return [int(n) if n == int(n) else n for n in np.round(numbers, 1).tolist()]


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
    times = json.loads(args.times.read_text().split("=", 1)[1].rstrip().rstrip(";"))
    seconds = np.array(times["qf"]["overall"]).sum(axis=1)
    typical = {size: choose_typical(seconds / seconds.sum(), size) for size in (8, 10)}
    either = sorted({lineup for choice in typical.values() for lineup in choice["lineups"]})
    totals = None
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(*ids, either)) as pool:
        for part in pool.map(tally, batches(read_packed_games(args.data), 1500)):
            totals = part if totals is None else [total + counts for total, counts in zip(totals, part)]
    views = {}
    upper = np.triu_indices(COUNT)
    for cohort, kinds in COHORTS.items():
        for m, name in enumerate(("overall", *MAP_NAMES)):
            rows = [4 * k + at for k in kinds for at in (range(4) if m == 0 else [m - 1])]
            # The views are the second axis of the stacks of counts or sums, and the first of the others.
            counts, leads, games, pair_sums, lead_sums, seen_cross, against_sums, (spot_moments, spot_wins) = (
                total[:, rows].sum(axis=1) if total.shape[0] in (2, 3) else total[rows].sum(axis=0) for total in totals)
            moments, wins, shared = (count[upper] for count in counts)
            lead_moments, lead_wins = (np.bincount(LEAD.ravel(), count.ravel(), 81) for count in counts[:2])
            wins_error = rate_error(pair_sums, counts[1].ravel(), counts[0].ravel()).reshape(COUNT, COUNT)
            seen_error = rate_error([lead_sums[0][LEAD.ravel()], seen_cross, pair_sums[0]],
                                    counts[0].ravel(), lead_moments[LEAD.ravel()]).reshape(COUNT, COUNT)
            against_error = rate_error(against_sums, spot_wins, spot_moments).reshape(-1, 25)
            # The other half is the same matchups seen from the other side.
            views[f"{cohort} {name}"] = {
                "games": int(games), "moments": moments.tolist(), "wins": wins.tolist(),
                "matchupGames": shared.tolist(), "leadGames": leads.tolist(),
                "winsError": short(wins_error[upper]), "seenError": short(seen_error[upper]),
                "leadError": short(rate_error(lead_sums, lead_wins, lead_moments)),
                "againstError": {lineup: short(errors) for lineup, errors in zip(either, against_error)}}
    data = {"lineups": LINEUPS.tolist(), "typical": typical, "views": views}
    args.output.write_text("const MATCHUPS = " + json.dumps(data, separators=(",", ":")) + ";\n")


if __name__ == "__main__":
    main()

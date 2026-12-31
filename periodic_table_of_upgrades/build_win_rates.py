r"""Work out how often each formation wins against a typical opponent, and where that differs
between maps and between sets of games.

A plain win rate also depends on who the team happened to face. Where everyone has more speed,
nearly every formation wins less. So each win rate here is against the same mix of opponents: the
formations seen in all games. That makes the changes balance, averaging zero over that same mix.

Few of the 35 x 35 matchups are common in every view, so each formation gets one strength per view,
and the difference between two strengths sets the odds between them (Bradley-Terry).

A team's events within one game all share one result, so errors come from leaving out groups of
whole games in turn (a jackknife). Within each pair of views, at most about 5% of the marked
formations should be chance (Benjamini-Hochberg).

Run with the current KQuity checkout on PYTHONPATH and the game-ID files from
build_cohorts.py for the same packed QF dataset:

    PYTHONPATH=/path/to/KQuity python periodic_table_of_upgrades/build_win_rates.py \
        --data quality_filtered/encoded/all_games.kqg \
        --tournament-ids /tmp/formation-stats/tournament_ids.txt \
        --late-tournament-ids /tmp/formation-stats/late_tournament_ids.txt \
        --output periodic_table_of_upgrades/win_rates.js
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
GROUPS = 100  # Of games, for the jackknife.
RIDGE = 2.0  # Holds the strength of a formation with next to no games near average.
COHORTS = {"qf": [0, 1, 2], "tournament": [1, 2], "late_tournament": [2]}  # Kinds of game in each.


def initialize(tournament, late):
    global tournament_ids, late_ids
    tournament_ids = tournament
    late_ids = late


def tally(entries):
    """Events and wins of each formation against each other one, and separate stretches of each."""
    features, blue_won, games, _ = materialize_entries(entries, drop_state_probability=0.0)
    kind = np.isin(games, tournament_ids).astype(int) + np.isin(games, late_ids)
    maps = np.argmax(features[:, MAP_FEATURE_OFFSET:MAP_FEATURE_OFFSET + 4], axis=1)
    group = np.random.default_rng(0).permutation(GROUPS)[games % GROUPS]
    events, wins = (np.zeros((3, 4, GROUPS, FORMATIONS, FORMATIONS), np.int32) for _ in range(2))
    stretches = np.zeros((3, 4, FORMATIONS), np.int64)
    new_game = np.r_[True, games[1:] != games[:-1]]
    blue_won = blue_won.astype(int)
    blue, gold = extract_worker_state_indices(features, LOOKUP)
    for own, other, won in ((blue, gold, blue_won), (gold, blue, 1 - blue_won)):
        np.add.at(events, (kind, maps, group, own, other), 1)
        np.add.at(wins, (kind, maps, group, own, other), won)
        changed = new_game | np.r_[True, own[1:] != own[:-1]]
        np.add.at(stretches, (kind[changed], maps[changed], own[changed]), 1)
    return events, wins, stretches


def win_chances(strengths):
    return 1 / (1 + np.exp(strengths[None] - strengths[:, None]))


def fit_strengths(events, wins, start):
    strengths = start.copy()
    for _ in range(60):
        chances = win_chances(strengths)
        slope = (wins - events * chances).sum(axis=1) - RIDGE * strengths
        weight = events * chances * (1 - chances)
        step = np.linalg.solve(np.diag(weight.sum(axis=1) + RIDGE) - weight, slope)
        strengths += np.clip(step, -1, 1)
        if np.abs(step).max() < 1e-7:
            return strengths
    raise RuntimeError("The strengths did not settle")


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
    ids = [np.array(path.read_text().split(), np.int64) for path in (args.tournament_ids, args.late_tournament_ids)]
    totals = (0, 0, 0)
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=ids) as pool:
        for part in pool.map(tally, batches(read_packed_games(args.data), 1500)):
            totals = [total + counts for total, counts in zip(totals, part)]
    events, wins, stretches = totals

    faced = events.sum(axis=(0, 1, 2, 3)) / events.sum()
    views = {}
    for cohort, kinds in COHORTS.items():
        for m, name in enumerate(MAPS):
            maps = slice(None) if m == 0 else slice(m - 1, m)
            seen, won = (counts[kinds][:, maps].sum(axis=(0, 1)) for counts in (events, wins))
            strengths = fit_strengths(seen.sum(axis=0), won.sum(axis=0), np.zeros(FORMATIONS))
            without = np.array([
                win_chances(fit_strengths(seen.sum(axis=0) - seen[g], won.sum(axis=0) - won[g], strengths)) @ faced
                for g in range(GROUPS)])
            enough = stretches[kinds][:, maps].sum(axis=(0, 1)) >= MIN_SAMPLES
            views[f"{cohort} {name}"] = win_chances(strengths) @ faced, without, enough

    pairs = [(f"{c} {a}", f"{c} {b}") for c in COHORTS for a, b in combinations(MAPS, 2)]
    pairs += [(f"{a} {m}", f"{b} {m}") for m in MAPS for a, b in combinations(COHORTS, 2)]
    marked = {}
    for a, b in pairs:
        (rate_a, without_a, enough_a), (rate_b, without_b, enough_b) = views[a], views[b]
        shown = enough_a & enough_b
        change = (without_b - without_a)[:, shown]
        error = np.sqrt((GROUPS - 1) / GROUPS * ((change - change.mean(axis=0)) ** 2).sum(axis=0))
        z = np.abs(rate_b - rate_a)[shown] / error
        marks = np.zeros(FORMATIONS, int)
        marks[shown] = clear(np.array([math.erfc(value / math.sqrt(2)) for value in z]))
        marked[f"{a}|{b}"] = "".join(map(str, marks))
    data = {"rates": {name: np.round(rate, 4).tolist() for name, (rate, _, _) in views.items()}, "clear": marked}
    args.output.write_text("const WIN_RATES = " + json.dumps(data, separators=(",", ":")) + ";\n")


if __name__ == "__main__":
    main()

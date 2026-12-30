r"""Score recorded maiden upgrades or worker deaths with held-out CatBoost-60 classifiers.

Each entry is [chance before, chance after, events, weight, share of the games won]. The page
uses the last to correct the model where actual results disagree with it.

Run with the current KQuity model checkout on PYTHONPATH and the game-ID
files from build_cohorts.py for the same packed QF dataset:

    PYTHONPATH=/path/to/KQuity python periodic_table_of_upgrades/build_model_changes.py \
        --data quality_filtered/encoded/all_games.kqg \
        --tournament-ids /tmp/formation-stats/tournament_ids.txt \
        --late-tournament-ids /tmp/formation-stats/late_tournament_ids.txt \
        --output periodic_table_of_upgrades/model_changes.js

Add --event deaths and use --output periodic_table_of_upgrades/model_deaths.js
to score deaths instead.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
import json
from pathlib import Path

import numpy as np

from event_codec import OP_PLAYER_KILL, OP_USE_MAIDEN, _game_state_to_vectorize_args, walk_game_events
from fast_materialize import _vectorize_state, berry_difficulty_counts
from game_version import unpack_header
from history_features import HistoryTracker
from packed_games import read_packed_games
from win_model import load_cv_win_models, predict_held_out
from worker_state_values.team_state_value import build_worker_state_index, compute_transitions, enumerate_worker_states

STATES = enumerate_worker_states()
STATE_INDEX = build_worker_state_index()
MAPS = ("day", "night", "dusk", "twilight")
MODES = ("naive", "time", "unique")
COHORTS = ("qf", "tournament", "late_tournament")
def edge_pairs(event):
    return sorted({
        (transition["src"], action["target"])
        for transition in compute_transitions(STATES, np.zeros(len(STATES)), STATE_INDEX)
        for action in transition["actions"]
        if (action["type"] == "death") == (event == "deaths")
    })


def initialize(tournament, late, event, edges):
    global models, tournament_ids, late_ids, score_deaths, edge_index
    models = load_cv_win_models()
    tournament_ids = tournament
    late_ids = late
    score_deaths = event == "deaths"
    edge_index = {pair: index for index, pair in enumerate(edges)}


def formation_index(team_state):
    counts = [0, 0, 0, 0]
    for worker in team_state.workers:
        counts[int(worker.has_speed) + 2 * int(worker.has_wings)] += 1
    return STATE_INDEX[tuple(counts)]


def feature_row(game, timestamp, history, berry_weights, berries_at_event=None):
    workers, eggs, food, maidens, map_idx, snail_x, snail_vel, snail_ts, berries, gold_sym = (
        _game_state_to_vectorize_args(game))
    if berries_at_event is not None:
        berries = berries_at_event
    adjusted_berries = berry_difficulty_counts(
        [team.food_deposited for team in game.teams], map_idx, berry_weights)
    row = [None]
    _vectorize_state(row, 0, workers, eggs, food, maidens, map_idx, snail_x, snail_vel,
                     snail_ts, timestamp, berries, gold_sym, None, adjusted_berries)
    return row[0] + history


def recorded_transitions(encoded, berry_weights, for_deaths, edges):
    """Pair each recorded formation change with its immediate post-event state. Also returns the winner."""
    tracker = HistoryTracker()
    pending = None
    transitions = []
    game = None
    for timestamp, opcode, payload, game in walk_game_events(encoded):
        if pending is not None:
            team, source, event_time, history, berries, before = pending
            target = formation_index(game.teams[team])
            edge = edges.get((source, target))
            if edge is not None:
                # Replay exposes the result at the next yield. Score it at the
                # timestamp and exclude any berry respawn due at the next event.
                after = feature_row(game, event_time, history, berry_weights, berries)
                transitions.append((team, edge, timestamp - event_time, before, after))
            pending = None
        if timestamp <= 5:
            continue
        victim = payload & 0xF
        team = victim % 2
        capture = opcode == OP_USE_MAIDEN and not for_deaths
        if for_deaths and opcode == OP_PLAYER_KILL and victim > 2:
            worker = game.teams[team].workers[(victim - 3) // 2]
            capture = worker.has_speed or worker.has_wings
        if capture:
            if for_deaths:
                tracker.advance(timestamp)
            before_history = tracker.row()
            before = feature_row(game, timestamp, before_history, berry_weights)
            source = formation_index(game.teams[team])
        tracker.update(timestamp, opcode, payload, game)
        if capture:
            after_history = tracker.row() if for_deaths else before_history
            berries = game.berries_available - (0 if for_deaths else 1)
            pending = (team, source, timestamp, after_history, berries, before)
    if game is None or game.winning_team is None:
        return [], None
    return transitions, game.winning_team


def summarize(entries):
    n_edges = len(edge_index)
    gids, teams, keys, durations, before_rows, after_rows, won = [], [], [], [], [], [], []
    for game_id, encoded in entries:
        map_idx, _, _ = unpack_header(encoded[0])
        transitions, winner = recorded_transitions(encoded, models[0].berry_weights, score_deaths, edge_index)
        for team, edge, duration, before, after in transitions:
            gids.append(game_id)
            teams.append(team)
            keys.append(map_idx * n_edges + edge)
            durations.append(duration)
            before_rows.append(before)
            after_rows.append(after)
            won.append(winner.value == team)
    accum = np.zeros((len(COHORTS), len(MODES), len(MAPS), n_edges, 5))
    if not gids:
        return accum
    gids = np.asarray(gids)
    keys = np.asarray(keys)
    gold = np.asarray(teams) == 1
    won = np.asarray(won, dtype=float)
    before, after = np.split(predict_held_out(
        models, np.asarray(before_rows + after_rows, dtype=np.float32),
        np.tile(gids, 2), thread_count=1,
    ), 2)
    before[gold] = 1 - before[gold]
    after[gold] = 1 - after[gold]

    every = np.ones(len(gids))
    tournament = np.fromiter((gid in tournament_ids for gid in gids), dtype=bool)
    late = np.fromiter((gid in late_ids for gid in gids), dtype=bool)
    # Every scored transition begins a formation stretch, so event and stretch
    # weighting agree here. Time weighting uses the interval to the next event.
    for cohort, included in enumerate((every > 0, tournament, late)):
        for mode, weight in enumerate((every, np.asarray(durations), every)):
            usable = included & (weight > 0)
            w = weight[usable]
            for col, values in enumerate((w, w * before[usable], w * after[usable], None, w * won[usable])):
                accum[cohort, mode, :, :, col] = np.bincount(
                    keys[usable], weights=values, minlength=len(MAPS) * n_edges,
                ).reshape(len(MAPS), n_edges)
    return accum


def batches(entries, size):
    while batch := list(islice(entries, size)):
        yield batch


def rates(totals):
    return [
        [round(float(before / weight), 8), round(float(after / weight), 8), int(count), float(weight), round(float(wins / weight), 8)]
        if weight else None
        for weight, before, after, count, wins in totals
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--tournament-ids", type=Path, required=True)
    parser.add_argument("--late-tournament-ids", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--event", choices=("upgrades", "deaths"), default="upgrades")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    tournament = set(map(int, args.tournament_ids.read_text().split()))
    late = set(map(int, args.late_tournament_ids.read_text().split()))
    entries = islice(read_packed_games(args.data), args.limit)
    edges = edge_pairs(args.event)
    totals = np.zeros((len(COHORTS), len(MODES), len(MAPS), len(edges), 5))
    with ProcessPoolExecutor(args.workers, initializer=initialize,
                             initargs=(tournament, late, args.event, edges)) as pool:
        for index, result in enumerate(pool.map(summarize, batches(entries, 1000)), 1):
            totals += result
            if index % 10 == 0:
                print(f"Processed {index} batches", flush=True)
    data = {}
    for c, cohort in enumerate(COHORTS):
        data[cohort] = {}
        for m, mode in enumerate(MODES):
            by_map = totals[c, m]
            data[cohort][mode] = {"overall": rates(by_map.sum(axis=0)), **{
                map_name: rates(by_map[i]) for i, map_name in enumerate(MAPS)
            }}
    variable = "MODEL_DEATHS" if args.event == "deaths" else "MODEL_CHANGES"
    args.output.write_text(f"const {variable} = " + json.dumps(data, separators=(",", ":")) + ";\n")


if __name__ == "__main__":
    main()

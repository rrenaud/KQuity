r"""Flatten the 35 worker formations to speed x warriors, as surfaces the page can draw contours on.

A speed warrior counts toward both, so there are 25 points. For each set of games and each map:

- observed: how often teams there win against a typical opponent, in log-odds.
- value: one height per formation that best explains every measured upgrade and death as a step up or
  down (weighted least squares). Upgrades also pay a fixed berry cost, fitted once on all games.
  Its average is set to match the observed one, because steps only say how heights differ.
- share: how much of the time teams spend there, overall and in each twentieth of the game. Going by how much of
  its game is left lines up short and long games, where the clock would leave only long ones late on.
- flow: the average step a team takes when it leaves, counting upgrades, deaths and nothing at the
  end of the game.

Formations at one point are averaged by how often they occur. Points with too few games are marked
and filled in from a quadratic, only so that contours have somewhere to go; the page fades them.

Reads the periodic table's data files. Run with the KQuity checkout on PYTHONPATH:

    PYTHONPATH=/path/to/KQuity python unit_contour_viz/build_landscape.py \
        --data quality_filtered/encoded/all_games.kqg \
        --tournament-ids /tmp/formation-stats/tournament_ids.txt \
        --late-tournament-ids /tmp/formation-stats/late_tournament_ids.txt \
        --table periodic_table_of_upgrades --output unit_contour_viz/landscape_data.js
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
MIN_SAMPLES = 100  # Stretches of a formation, or events of a change, as in the periodic table.
END = len(STATE_INDEX)  # The game ended.
SLICES = 20  # Equal parts of each game.


def initialize(*ids):
    global id_sets
    id_sets = ids


def formation_index(team):
    counts = [0, 0, 0, 0]
    for worker in team.workers:
        counts[int(worker.has_speed) + 2 * int(worker.has_wings)] += 1
    return STATE_INDEX[tuple(counts)]


def add_time(seconds, formation, start, end, length):
    """Split the seconds from start to end over the parts of the game they fall in."""
    edges = np.linspace(0, length, SLICES + 1)
    seconds[formation] += np.clip(np.minimum(edges[1:], end) - np.maximum(edges[:-1], start), 0, None)


def count_games(entries):
    """How often teams go from each formation straight to each other one, or to the end of the game,
    and the seconds they spend in each formation during each part of the game."""
    totals = np.zeros((len(COHORTS), len(MAPS), END, END + 1), np.int64)
    times = np.zeros((len(COHORTS), len(MAPS), END, SLICES))
    for game_id, encoded in entries:
        moves, seconds, stretches = np.zeros((END, END + 1), np.int64), np.zeros((END, SLICES)), []
        current, previous, game = [None, None], 0, None
        for timestamp, _, _, game in walk_game_events(encoded):
            if timestamp > max(0, previous):
                for side, team in enumerate(game.teams):
                    formation = formation_index(team)
                    if current[side] not in (None, formation):
                        moves[current[side], formation] += 1
                    current[side] = formation
                    stretches.append((formation, max(0, previous), timestamp))
            previous = timestamp
        if game is None or game.winning_team is None:
            continue
        for formation in current:
            if formation is not None:
                moves[formation, END] += 1
        for stretch in stretches:
            add_time(seconds, *stretch, previous)
        map_idx, _, _ = unpack_header(encoded[0])
        for cohort, included in enumerate((True, *(game_id in ids for ids in id_sets))):
            if included:
                totals[cohort, map_idx] += moves
                times[cohort, map_idx] += seconds
    return totals, times


def batches(entries, size):
    while batch := list(islice(entries, size)):
        yield batch


def read_js(path):
    return json.loads(path.read_text().split("=", 1)[1].strip().rstrip(";"))


def log_odds(chance):
    return np.log(chance / (1 - chance))


class Table:
    def __init__(self, folder):
        self.data = read_js(folder / "formation_data.js")
        self.rates = read_js(folder / "win_rates.js")["rates"]
        self.formations = np.array(self.data["formations"])
        self.changes = [(pairs, read_js(folder / f"model_{name}.js"), cost) for pairs, name, cost in (
            (self.data["upgrades"], "changes", 1), (self.data["deaths"], "deaths", 0))]
        # As in the table: how far the model is off just after each kind of change.
        off = {}
        for pairs, model, _ in self.changes:
            for (start, end, *_), entry in zip(pairs, model["qf"]["naive"]["overall"]):
                if entry:
                    total = off.setdefault(self.kind(start, end), np.zeros(2))
                    total += [(entry[4] - entry[1]) * entry[2], entry[2]]
        self.misses = {kind: total[0] / total[1] for kind, total in off.items()}

    def kind(self, start, end):
        return tuple(self.formations[end] - self.formations[start])

    def heights(self, cohort, name, berry=None):
        """A height per formation (nan where no chain of changes reaches it), the berry cost, and fit."""
        count = len(self.formations)
        rows, steps, weights, linked = [], [], [], np.eye(count, dtype=bool)
        for pairs, model, cost in self.changes:
            for (start, end, *_), entry in zip(pairs, model[cohort]["naive"][name]):
                if not entry or entry[2] < MIN_SAMPLES:
                    continue
                row = np.zeros(count + 1)
                row[[start, end, count]] = -1, 1, -cost
                rows.append(row)
                steps.append(log_odds(entry[1] + self.misses[self.kind(start, end)]) - log_odds(entry[0]))
                weights.append(entry[2])
                linked[start, end] = linked[end, start] = True
        rows, steps, weights = np.array(rows), np.array(steps), np.array(weights, float)
        if berry is not None:
            steps = steps - rows[:, count] * berry
            rows = rows[:, :count]
        solution = np.linalg.lstsq(rows * np.sqrt(weights)[:, None], steps * np.sqrt(weights), rcond=None)[0]
        missed = steps - rows @ solution
        explained = 1 - (weights * missed ** 2).sum() / (weights * steps ** 2).sum()
        for _ in range(6):
            linked = linked @ linked
        main_part = linked[np.argmax(linked.sum(axis=1))]
        return np.where(main_part, solution[:count], np.nan), solution[count] if berry is None else berry, explained


def filled(values, weights, speed, warriors):
    """Where values are missing, follow a quadratic through the rest."""
    known = np.isfinite(values)
    terms = np.stack([np.ones(25), speed, warriors, speed ** 2, warriors ** 2, speed * warriors], axis=1)
    scale = np.sqrt(np.maximum(weights, weights.max() * 1e-3))
    fit = np.linalg.lstsq((terms * scale[:, None])[known], (values * scale)[known], rcond=None)[0]
    return np.where(known, values, terms @ fit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--tournament-ids", type=Path, required=True)
    parser.add_argument("--late-tournament-ids", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    ids = [set(map(int, path.read_text().split())) for path in (args.tournament_ids, args.late_tournament_ids)]
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=ids) as pool:
        moves, times = map(sum, zip(*pool.map(count_games, batches(read_packed_games(args.data), 1000))))

    table = Table(args.table)
    speed, warriors = table.formations[:, 1] + table.formations[:, 3], table.formations[:, 2] + table.formations[:, 3]
    point = 5 * warriors + speed
    grid_speed, grid_warriors = np.arange(25) % 5, np.arange(25) // 5
    member = np.eye(25)[point]  # Formation x point.
    _, berry, explained = table.heights("qf", "overall")
    print(f"One height per formation and a berry cost explain {explained:.1%} of all measured changes")

    views = {}
    for c, cohort in enumerate(COHORTS):
        samples = table.data["cohorts"][cohort]["samples"]
        for name in ("overall", *MAPS):
            seen, stretches = (np.array(samples[mode][name], float)[:, 1] for mode in ("naive", "unique"))
            at_point = seen @ member
            weight = np.divide(seen, at_point[point], out=np.zeros(END), where=at_point[point] > 0)

            def flatten(values):
                """Average over the formations at each point that have a value."""
                known = np.isfinite(values)
                with np.errstate(invalid="ignore"):
                    return ((np.where(known, values, 0) * weight) @ member) / ((known * weight) @ member)

            enough = stretches @ member >= MIN_SAMPLES
            observed = flatten(log_odds(np.array(table.rates[f"{cohort} {name}"])))
            observed[~enough] = np.nan
            heights, _, _ = table.heights(cohort, name, berry)
            value = flatten(heights)
            value[~enough] = np.nan
            both = np.isfinite(value) & np.isfinite(observed)
            shift = np.average((observed - value)[both], weights=at_point[both])
            value += shift

            seconds = times[c].sum(axis=0) if name == "overall" else times[c, MAPS.index(name)]
            slices = seconds.T @ member
            left = (moves[c].sum(axis=0) if name == "overall" else moves[c, MAPS.index(name)])
            departures = left.sum(axis=1) @ member
            flow = [((left[:, :END] * (axis[None] - axis[:, None])).sum(axis=1) @ member) / np.maximum(departures, 1)
                    for axis in (speed, warriors)]
            views[f"{cohort} {name}"] = {
                "observed": filled(observed, at_point, grid_speed, grid_warriors).round(4).tolist(),
                "value": filled(value, at_point, grid_speed, grid_warriors).round(4).tolist(),
                "families": [round(height + shift, 4) if np.isfinite(height) else None for height in heights.tolist()],
                "enough": np.isfinite(observed).astype(int).tolist(),
                "valued": np.isfinite(value).astype(int).tolist(),
                "share": (slices.sum(axis=0) / slices.sum()).round(6).tolist(),
                "slices": (slices / slices.sum(axis=1, keepdims=True)).round(5).tolist(),
                "flow": np.array(flow).T.round(3).tolist(),
            }
    data = {"berry": round(float(berry), 4), "explained": round(float(explained), 4), "views": views}
    args.output.write_text("const LANDSCAPE = " + json.dumps(data, separators=(",", ":")) + ";\n")


if __name__ == "__main__":
    main()

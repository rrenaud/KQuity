"""Snail against berries on Night: how often the team with the snail on its side wins, by how far the
snail is and how many berries the other team has in. Writes surface_data.js.

    python snail_vs_berries/build_surface.py quality_filtered/encoded/all_games.kqg [--tournament ids.txt]

Every game is replayed once a second. A moment counts when the snail is on one team's side of the
middle and the other team has at least as many berries in. Each game counts once per spot (2% of the
track by one berry). The surface is a smooth logistic fit; errors drop a sixtieth of the games at a time.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from event_codec import (OP_GET_OFF_SNAIL, OP_GET_ON_SNAIL, OP_PLAYER_KILL, OP_SNAIL_EAT, OP_SNAIL_ESCAPE,
                         OP_VICTORY, walk_game_events)
from fast_materialize import SPEED_SNAIL_PPS, VANILLA_SNAIL_PPS, _snail_mult
from packed_games import read_packed_games

NIGHT, TRACK = 1, 700          # Map index, and pixels from the middle to either net.
BINS, FOLDS = 50, 60


def replay(entries):
    """Rows of (game, snail toward Blue's net in px, berries x2, queen lives x2), and per game
    (id, winner, how, final snail, final berries x2, seconds ridden x2). Blue is 0, Gold is 1.

    The snail stops while it eats, and an escape is logged 50 px ahead of it: see docs/snail_state_plan.md."""
    rows, games = [], []
    for game_id, encoded in entries:
        x, speed, last, eating, rider, before, tick = 960.0, 0.0, 0.0, None, None, 0.0, 0
        ridden, seen, end = [0.0, 0.0], [], None
        for ts, op, payload, state in walk_game_events(encoded):
            left = state.map_info.gold_on_left
            blue, gold = state.teams

            def now(t):
                return (len(games), (x + (t - last) * speed - 960) * (1 if left else -1),
                        sum(blue.food_deposited), sum(gold.food_deposited), blue.eggs, gold.eggs)

            def pace(pid):
                fast = state.teams[pid % 2].workers[(pid - 3) // 2].has_speed
                return (SPEED_SNAIL_PPS if fast else VANILLA_SNAIL_PPS) * _snail_mult(left, pid % 2)

            while tick < ts:
                seen.append(now(tick))
                tick += 1
            if rider is not None:
                ridden[rider] += ts - before
            before = ts
            if op == OP_GET_ON_SNAIL:
                pid = payload & 15
                x, last, speed, eating, rider = float(payload >> 4), ts, pace(pid), None, pid % 2
            elif op == OP_SNAIL_EAT:
                pid = payload >> 4 & 15
                x, last, speed, eating, rider = float(payload >> 8), ts, 0.0, (pid, payload & 15), pid % 2
            elif op == OP_GET_OFF_SNAIL:
                x, last, speed, eating, rider = float(payload >> 4), ts, 0.0, None, None
            elif op == OP_SNAIL_ESCAPE:
                x = float(payload >> 4) - 50 * _snail_mult(left, 1 - (payload & 15) % 2)
                last, speed, eating, rider = ts, 0.0, None, None
            elif op == OP_PLAYER_KILL and eating and payload & 15 == eating[1]:
                last, speed, eating = ts, pace(eating[0]), None
            elif op == OP_VICTORY:
                end = (payload >> 2, payload & 3, now(ts))
        if end is None:
            continue
        rows += seen
        games.append((game_id, *end[:2], *end[2][1:4], *ridden))
    return np.array(rows, np.float32).reshape(-1, 6), np.array(games, float).reshape(-1, 8)


def splines(values, high, pieces):
    step = high / pieces
    knots = step * np.arange(-3, pieces + 4)
    return BSpline(knots, np.eye(pieces + 3), 3)(np.clip(values, 0, high - 1e-9))


ACROSS, UP = splines((np.arange(BINS) + 0.5) / BINS, 1, 10), splines(np.arange(12.0), 11.001, 7)
CELLS = np.einsum("ia,jb->ijab", ACROSS, UP).reshape(BINS * 12, -1)
GRID = np.linspace(0, 1, 101)


def _penalty(smooth=20.0):
    bend = lambda k: np.diff(np.eye(k), 2, axis=0).T @ np.diff(np.eye(k), 2, axis=0)
    a, b = ACROSS.shape[1], UP.shape[1]
    return smooth * (np.kron(bend(a), np.eye(b)) + np.kron(np.eye(a), bend(b)))


def fit(wins, count, start=None, penalty=_penalty()):
    coefs = np.zeros(CELLS.shape[1]) if start is None else start
    for _ in range(25):
        p = 1 / (1 + np.exp(-CELLS @ coefs))
        bend = (CELLS * (count * p * (1 - p))[:, None]).T @ CELLS + penalty + 1e-6 * np.eye(len(coefs))
        step = np.linalg.solve(bend, CELLS.T @ (wins - count * p) - penalty @ coefs)
        coefs = coefs + step
        if np.abs(step).max() < 1e-7:
            break
    return coefs


def log_odds(coefs, berries):
    return splines(GRID, 1, 10) @ coefs.reshape(ACROSS.shape[1], -1) @ splines(berries, 11.001, 7).T


def even_line(coefs):
    """For 0 to 11 berries, how far the snail has to be for an even game."""
    out = []
    for column in log_odds(coefs, np.arange(12.0)).T:
        k = np.flatnonzero((column[:-1] < 0) & (column[1:] >= 0))
        out.append(np.interp(0, column[[k[0], k[0] + 1]], GRID[[k[0], k[0] + 1]]) if len(k) else float(column[0] < 0))
    return np.array(out)


def surface(name, mask, game, side, spot, won):
    key = (game.astype(np.int64) * 2 + side) * BINS * 12 + spot
    at = np.flatnonzero(mask)[np.unique(key[mask], return_index=True)[1]]
    count, wins = np.zeros((FOLDS, BINS * 12)), np.zeros((FOLDS, BINS * 12))
    np.add.at(count, (game[at] % FOLDS, spot[at]), 1)
    np.add.at(wins, (game[at] % FOLDS, spot[at]), won[at])
    coefs = fit(wins.sum(0), count.sum(0))
    lines = np.array([even_line(fit(wins.sum(0) - w, count.sum(0) - n, coefs)) for w, n in zip(wins, count)])
    even, error = even_line(coefs), 1.96 * np.sqrt((FOLDS - 1) / FOLDS * ((lines - lines.mean(0)) ** 2).sum(0))
    print(f"{name}: {len(np.unique(game[at]))} games\n  even at {np.round(100 * even, 1)}\n  +-      {np.round(100 * error, 1)}")
    return coefs, even, error


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("games")
    parser.add_argument("--tournament", help="a file of tournament game ids, to check the even line")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    entries = [entry for entry in read_packed_games(args.games) if entry[1][0] >> 1 & 3 == NIGHT]
    with ProcessPoolExecutor(args.workers) as pool:
        parts = list(pool.map(replay, [entries[i:i + 400] for i in range(0, len(entries), 400)]))
    start = np.cumsum([0] + [len(games) for _, games in parts])
    game = np.concatenate([rows[:, 0].astype(int) + s for (rows, _), s in zip(parts, start)])
    rows, games = np.concatenate([r for r, _ in parts]), np.concatenate([g for _, g in parts])

    # How many games split into a snail team and a berry team by the end.
    far, lead = np.abs(games[:, 3]) / TRACK, (games[:, 5] - games[:, 4]) * np.sign(games[:, 3])
    side = (games[:, 3] <= 0).astype(int)
    split = (far >= 0.25) & (lead >= 4)
    share = games[np.arange(len(games)), 6 + side] / np.maximum(games[:, 6:].sum(1), 1e-9)
    print(f"{len(games)} Night games, {split.sum()} split ({split.mean():.1%}), {(split & (share >= 0.8)).sum()} with 80% of the riding")
    print(f"  the snail team won {np.mean(games[split, 1] == side[split]):.1%}; by queens, berries, snail: {np.bincount(games[split, 2].astype(int)) / split.sum()}")

    far, side = np.abs(rows[:, 1]) / TRACK, (rows[:, 1] <= 0).astype(int)
    pick = lambda column, team: rows[np.arange(len(rows)), column + team].astype(int)
    theirs, ours = pick(2, 1 - side), pick(2, side)
    spot = np.minimum((far * BINS).astype(int), BINS - 1) * 12 + np.minimum(theirs, 11)
    won = (games[game, 1] == side).astype(float)
    mask = (far > 0) & (far < 1) & (theirs >= ours) & (theirs < 12)
    coefs, even, error = surface("all", mask, game, side, spot, won)
    surface("level queen lives", mask & (pick(4, side) == pick(4, 1 - side)), game, side, spot, won)
    if args.tournament:
        ids = [int(line) for line in Path(args.tournament).read_text().split()]
        surface("tournament", mask & np.isin(games[:, 0], ids)[game], game, side, spot, won)
    wins = 100 / (1 + np.exp(-log_odds(coefs, np.linspace(0, 11, 45)))).T
    data = {"wins": np.round(wins, 1).tolist(), "even": np.round(100 * even, 1).tolist(), "error": np.round(100 * error, 1).tolist()}
    Path(__file__).with_name("surface_data.js").write_text("// Made by build_surface.py.\nconst SURFACE = " + json.dumps(data, separators=(",", ":")) + ";\n")


if __name__ == "__main__":
    main()

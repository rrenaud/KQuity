#!/usr/bin/env python3
"""Per-kill records for the military piece values notebook.

For every playerKill in a packed games file, record who killed whom (piece type
read from the state before the kill, so the victim still has its upgrades) and
the win probability of the victim's team just before and just after the kill.

Win probabilities come from the 5 held-out copies of the preferred model
(models/catboost_nl90_cv): each game is scored by the copy that never trained on
it, so the numbers are honest on the quality-filtered set the model was fit on.

"Before" is the model's row for the kill event (state before its mutation);
"after" is the row for the next event, which sees the kill applied and nothing
else. A kill of a queen on her last life (eggs == 0) ends the game, so its
"after" is set to exactly 0 for the victim's team.

Usage:
  python -m military_values.compute [--data ...] [--out ...] [--workers 32]

Columns: game_id, map (0 day, 1 night, 2 dusk, 3 twilight), version (game_version id), ts (s since
start), killer / victim (index into PIECES; killer 255 = not a player), victim_team (0 blue, 1 gold),
victim_eggs (queen lives left before the kill), victim_warriors / killer_warriors (warriors on each
team before the kill, the victim included), wp_before / wp_after (P(victim's team wins)).
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

DEFAULT_DATA = os.path.expanduser('~/KQ_hivemind_data/quality_filtered/encoded/all_games.kqg')
DEFAULT_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_cache', 'kills.npz')

# Piece codes. Military pieces (the ones that can strike) first.
PIECES = ['queen', 'speed_warrior', 'vanilla_warrior', 'speed_drone', 'drone']
NO_PIECE = 255  # killer that is not a queen or worker pid

_models = None


def _piece(gs, pid: int) -> int:
    if pid in (1, 2):
        return 0
    if 3 <= pid <= 10:
        w = gs.teams[pid % 2].workers[(pid - 3) // 2]
        if w.has_wings:
            return 1 if w.has_speed else 2
        return 3 if w.has_speed else 4
    return NO_PIECE


def _init():
    global _models
    import win_model
    _models = win_model.load_cv_win_models()


def _process(chunk):
    import game_version
    from event_codec import materialize_entries, walk_game_events, OP_PLAYER_KILL
    import win_model

    m0 = _models[0]
    cols = {k: [] for k in ('game_id', 'map', 'version', 'ts', 'killer', 'victim',
                            'victim_team', 'victim_eggs', 'victim_warriors', 'killer_warriors',
                            'wp_before', 'wp_after')}
    for game_id, enc in chunk:
        X, _y, _g, _ts = materialize_entries([(game_id, enc)], berry_difficulty=True,
                                             berry_weights=m0.berry_weights, history=True)
        if len(X) == 0:
            continue  # failed decode or no winner
        kills = []  # (row index, killer, victim, victim_team, victim_eggs, ts)
        j = -1
        for rel_ts, op, payload, gs in walk_game_events(enc):
            if rel_ts <= 5.0:
                continue
            j += 1
            if op != OP_PLAYER_KILL:
                continue
            killer_pid, victim_pid = payload >> 4, payload & 0xF
            victim = _piece(gs, victim_pid)
            if victim == NO_PIECE:
                continue
            vt = victim_pid % 2
            nw = [sum(w.has_wings for w in gs.teams[t].workers) for t in (0, 1)]
            kills.append((j, _piece(gs, killer_pid), victim, vt, gs.teams[vt].eggs, rel_ts,
                          nw[vt], nw[1 - vt]))
        if j + 1 != len(X):
            continue  # row/event misalignment: skip the game rather than guess
        if not kills:
            continue
        p_blue = win_model.predict_held_out(_models, X, np.full(len(X), game_id), thread_count=1)
        map_idx, _gol, vid = game_version.unpack_header(enc[0])
        for (j, killer, victim, vt, eggs, ts, vw, kw) in kills:
            before = p_blue[j] if vt == 0 else 1.0 - p_blue[j]
            if victim == 0 and eggs == 0:
                after = 0.0
            elif j + 1 < len(X):
                after = p_blue[j + 1] if vt == 0 else 1.0 - p_blue[j + 1]
            else:
                continue
            cols['game_id'].append(game_id); cols['map'].append(map_idx); cols['version'].append(vid)
            cols['ts'].append(ts); cols['killer'].append(killer); cols['victim'].append(victim)
            cols['victim_team'].append(vt); cols['victim_eggs'].append(eggs)
            cols['victim_warriors'].append(vw); cols['killer_warriors'].append(kw)
            cols['wp_before'].append(before); cols['wp_after'].append(after)
    return cols


DTYPES = {'game_id': np.int64, 'map': np.uint8, 'version': np.uint8, 'ts': np.float32,
          'killer': np.uint8, 'victim': np.uint8, 'victim_team': np.uint8, 'victim_eggs': np.int8,
          'victim_warriors': np.uint8, 'killer_warriors': np.uint8,
          'wp_before': np.float32, 'wp_after': np.float32}


def compute(data: str = DEFAULT_DATA, workers: int = 32, max_games: int | None = None,
            chunk_size: int = 500) -> dict[str, np.ndarray]:
    from packed_games import read_packed_games
    games = list(read_packed_games(data))
    if max_games:
        games = games[:max_games]
    chunks = [games[i:i + chunk_size] for i in range(0, len(games), chunk_size)]
    out = {k: [] for k in DTYPES}
    t0 = time.time()
    with mp.get_context('fork').Pool(workers, initializer=_init) as pool:
        for i, cols in enumerate(pool.imap_unordered(_process, chunks)):
            for k in DTYPES:
                out[k].append(np.asarray(cols[k], dtype=DTYPES[k]))
            if (i + 1) % 20 == 0:
                print(f'\r  {i + 1}/{len(chunks)} chunks, {time.time() - t0:.0f}s', end='', flush=True)
    print()
    res = {k: np.concatenate(v) for k, v in out.items()}
    res['n_games'] = np.array(len(games))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default=DEFAULT_DATA)
    ap.add_argument('--out', default=DEFAULT_OUT)
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--max-games', type=int, default=None)
    args = ap.parse_args()
    res = compute(args.data, args.workers, args.max_games)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, **res)
    print(f'{len(res["victim"]):,} kills from {int(res["n_games"]):,} games -> {args.out}')


if __name__ == '__main__':
    main()

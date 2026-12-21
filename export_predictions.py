#!/usr/bin/env python3
"""Export model predictions for specified games as standalone JSON files.

Each model/experiment exports its predictions independently, so experiments
can make breaking changes to featurization — they just need to produce
{game_id: [{t, p}]} output.

Usage:
    # Export predictions for games referenced in a chapter file
    python export_predictions.py \
        --model model_experiments/new_data_model/model.mdl \
        --chapters ~/kq_stream_highlights/chapters/league_nights/sf-2026-01-06.json \
        --output predictions/baseline.json

    # Export predictions for specific game IDs
    python export_predictions.py \
        --model model_experiments/new_data_model/model.mdl \
        --game-ids 1714334 1714340 1714355 \
        --output predictions/baseline.json

    # EBM model (see ebm_model.py): same output, plus per-term logit
    # contributions ("x") grouped by game concept at every point
    python export_predictions.py \
        --model model_experiments/ebm/ebm_qf_12m.ebm.pkl \
        --game-ids 1714334 --counterfactuals --contributions groups \
        --output predictions/ebm.json
"""

import argparse
import copy
import csv
import datetime
import glob
import gzip
import json
import multiprocessing
import os
import sys
from typing import Any

import numpy as np
import numpy.typing as npt

import game_version
from ebm_model import load_win_model
from win_model import preferred_berry_counts
from history_features import HistoryTracker
from fast_materialize import (
    NUM_FEATURES, SKIP_EVENTS, _NO_VALS_EVENTS,
    COL_TS, COL_TYPE, COL_VALUES, COL_GAME_ID,
    _MAP_LOOKUPS, _parse_ts, _snail_mult, _vectorize_state,
    SCREEN_WIDTH, VANILLA_SNAIL_PPS, SPEED_SNAIL_PPS,
)


def _vectorize_counterfactual(
    w: list[list[list[bool]]], eggs: list[int], food_count: list[int],
    maiden_states: list[int], map_idx: int, snail_x: float,
    snail_vel: float, snail_last_ts: float, rel_ts: float,
    berries_avail: int, gold_sym: float,
) -> list[float] | None:
    """Vectorize a counterfactual state, return feature list."""
    buf: list[list[float] | None] = [None]
    _vectorize_state(buf, 0, w, eggs, food_count, maiden_states,
                     map_idx, snail_x, snail_vel, snail_last_ts,
                     rel_ts, berries_avail, gold_sym)
    return buf[0]


def _compute_counterfactuals(
    w: list[list[list[bool]]], eggs: list[int], food_count: list[int],
    maiden_states: list[int], map_idx: int, snail_x: float,
    snail_vel: float, snail_last_ts: float, rel_ts: float,
    berries_avail: int, gold_sym: float,
) -> list[tuple[str, list[float] | None]]:
    """Compute counterfactual feature vectors for all possible events.

    Returns list of (event_name, feature_vector) tuples.
    Operates on deep copies of mutable state to avoid side effects.
    """
    results: list[tuple[str, list[float] | None]] = []

    def _vz(cw: list[list[list[bool]]], ce: list[int], cfc: list[int],
            cms: list[int], csx: float, cba: int | None = None) -> list[float] | None:
        return _vectorize_counterfactual(
            cw, ce, cfc, cms, map_idx, csx, snail_vel, snail_last_ts,
            rel_ts, berries_avail if cba is None else cba, gold_sym)

    # --- Queen kills (2) ---
    for team, name in [(0, 'bqk'), (1, 'gqk')]:
        if eggs[team] > 0:
            ce = list(eggs)
            ce[team] -= 1
            results.append((name, _vz(w, ce, food_count, maiden_states, snail_x)))

    # --- Warrior deaths (4) ---
    # Worker state: [is_bot, has_food, has_speed, has_wings]
    # Speed warrior: has_wings=True, has_speed=True
    # Vanilla warrior: has_wings=True, has_speed=False
    for team, team_prefix in [(0, 'b'), (1, 'g')]:
        for has_speed, type_suffix in [(True, 'swd'),
                                       (False, 'vwd')]:
            # Find any matching worker
            for widx in range(4):
                worker = w[team][widx]
                if worker[3] and worker[2] == has_speed:  # has_wings and speed match
                    cw = copy.deepcopy(w)
                    cw[team][widx][1] = False  # has_food
                    cw[team][widx][2] = False  # has_speed
                    cw[team][widx][3] = False  # has_wings
                    results.append((f'{team_prefix}{type_suffix}',
                                    _vz(cw, eggs, food_count, maiden_states, snail_x)))
                    break

    # --- Warrior formations / maiden use (6) ---
    for team, team_prefix in [(0, 'b'), (1, 'g')]:
        # Speed drone gets wings: has_speed=True, has_wings=False
        for widx in range(4):
            worker = w[team][widx]
            if worker[2] and not worker[3]:  # has_speed, no wings
                cw = copy.deepcopy(w)
                cw[team][widx][3] = True   # gets wings
                cw[team][widx][1] = False  # drops food at maiden
                # the berry is spent at the gate
                results.append((f'{team_prefix}sdw',
                                _vz(cw, eggs, food_count, maiden_states, snail_x,
                                    max(0, berries_avail - 1))))
                break

        # Non-speed drone gets wings: no speed, no wings
        for widx in range(4):
            worker = w[team][widx]
            if not worker[2] and not worker[3]:  # no speed, no wings
                cw = copy.deepcopy(w)
                cw[team][widx][3] = True   # gets wings
                cw[team][widx][1] = False  # drops food at maiden
                # the berry is spent at the gate
                results.append((f'{team_prefix}dw',
                                _vz(cw, eggs, food_count, maiden_states, snail_x,
                                    max(0, berries_avail - 1))))
                break

        # Warrior gets speed: has_wings=True, has_speed=False
        for widx in range(4):
            worker = w[team][widx]
            if worker[3] and not worker[2]:  # has wings, no speed
                cw = copy.deepcopy(w)
                cw[team][widx][2] = True   # gets speed
                cw[team][widx][1] = False  # drops food at maiden
                # the berry is spent at the gate
                results.append((f'{team_prefix}ws',
                                _vz(cw, eggs, food_count, maiden_states, snail_x,
                                    max(0, berries_avail - 1))))
                break

    # --- Snail (2) ---
    # gold_sym: +1 when gold_on_left (right = toward blue), -1 otherwise
    # toward blue = snail_x + 50*gold_sym, toward gold = snail_x - 50*gold_sym
    csx_blue = snail_x + 50.0 * gold_sym
    csx_blue = max(0.0, min(float(SCREEN_WIDTH), csx_blue))
    results.append(('sb',
                    _vz(w, eggs, food_count, maiden_states, csx_blue)))

    csx_gold = snail_x - 50.0 * gold_sym
    csx_gold = max(0.0, min(float(SCREEN_WIDTH), csx_gold))
    results.append(('sg',
                    _vz(w, eggs, food_count, maiden_states, csx_gold)))

    # --- Maiden flips (per-gate) ---
    for target_color, prefix in [(1, 'mb'), (-1, 'mg')]:
        for midx in range(len(maiden_states)):
            if maiden_states[midx] != target_color:
                cms = list(maiden_states)
                cms[midx] = target_color
                results.append((f'{prefix}{midx}',
                                _vz(w, eggs, food_count, cms, snail_x)))

    return results


def _compute_egg_grid(
    w: list[list[list[bool]]], food_count: list[int],
    maiden_states: list[int], map_idx: int, snail_x: float,
    snail_vel: float, snail_last_ts: float, rel_ts: float,
    berries_avail: int, gold_sym: float,
) -> list[list[float] | None]:
    """Compute feature vectors for all 9 (blue_eggs, gold_eggs) combinations.

    Returns list of 9 feature vectors indexed as [blue_eggs * 3 + gold_eggs].
    """
    vectors: list[list[float] | None] = []
    for be in range(3):
        for ge in range(3):
            ce = [be, ge]
            vec = _vectorize_counterfactual(
                w, ce, food_count, maiden_states, map_idx, snail_x,
                snail_vel, snail_last_ts, rel_ts, berries_avail, gold_sym)
            vectors.append(vec)
    return vectors


SNAIL_CHUNKS = 12
# Snail track endpoints in pixel space (hive x-coordinates, same for all maps).
# Must match mapStructures snail_left/snail_right in the viewer's SnailBar.
SNAIL_LEFT_PX = 60
SNAIL_RIGHT_PX = 1860
SNAIL_TRACK_PX = SNAIL_RIGHT_PX - SNAIL_LEFT_PX
# Grid positions: 12 evenly-spaced pixel positions along the track
SNAIL_POSITIONS_PX = [SNAIL_LEFT_PX + (i + 0.5) / SNAIL_CHUNKS * SNAIL_TRACK_PX
                      for i in range(SNAIL_CHUNKS)]


def _snail_px_to_index(px: float) -> int:
    """Quantize a pixel x-position to a snail bar cell index 0-11."""
    frac = (px - SNAIL_LEFT_PX) / SNAIL_TRACK_PX
    idx = int(frac * SNAIL_CHUNKS)
    return max(0, min(SNAIL_CHUNKS - 1, idx))


def _compute_snail_grid(
    w: list[list[list[bool]]], eggs: list[int], food_count: list[int],
    maiden_states: list[int], map_idx: int, snail_x: float,
    snail_vel: float, snail_last_ts: float, rel_ts: float,
    berries_avail: int, gold_sym: float,
) -> tuple[list[list[float]], list[float] | None]:
    """Compute feature vectors for 12 discrete snail positions + 1 takeover.

    Positions are evenly spaced along the track (pixel 60-1860).
    gold_on_left: pixel 60=gold hive (left), pixel 1860=blue hive (right).

    Returns (position_vectors, takeover_vector) where:
    - position_vectors: 12 feature vectors with snail at each discrete position
      (keeping current velocity/owner)
    - takeover_vector: feature vector with current position but flipped velocity,
      or None when snail_vel == 0 (takeover is identical to baseline)
    """
    vectors: list[list[float]] = []
    for px in SNAIL_POSITIONS_PX:
        # gold_on_left: px is the actual pixel position
        # !gold_on_left: the game mirror flips, so pixel 60 is blue hive
        # _vectorize_counterfactual handles the gold_sym normalization internally
        actual_px = px if gold_sym > 0 else (SCREEN_WIDTH - px)
        # rel_ts passed as both snail_last_ts and event_ts so that
        # inferred_pos = actual_px + (event_ts - snail_last_ts)*vel = actual_px
        vec = _vectorize_counterfactual(
            w, eggs, food_count, maiden_states, map_idx, actual_px,
            snail_vel, rel_ts, rel_ts, berries_avail, gold_sym)
        vectors.append(vec)

    # Takeover vector: same position, flipped velocity.
    # Skip when vel==0 — flipping zero produces identical baseline prediction.
    if snail_vel == 0.0:
        return vectors, None
    takeover_vec = _vectorize_counterfactual(
        w, eggs, food_count, maiden_states, map_idx, snail_x,
        -snail_vel, snail_last_ts, rel_ts, berries_avail, gold_sym)
    return vectors, takeover_vec


FORMATION_COUNT = 35

def _load_formations() -> list[dict[str, int]]:
    """Load and sort 35 canonical formations by avg_win_prob ascending."""
    json_path = os.path.join(os.path.dirname(__file__), 'worker_state_values.json')
    with open(json_path) as f:
        data = json.load(f)
    states = data['states']
    # `win_prob` is the current key; `avg_win_prob` / `empirical_win_prob` are older files.
    probs = next(data[k] for k in ('win_prob', 'empirical_win_prob', 'avg_win_prob') if k in data)
    indexed = sorted(range(len(states)), key=lambda i: probs[i])
    return [states[i] for i in indexed]

_FORMATIONS: list[dict[str, int]] | None = None

def _get_formations() -> list[dict[str, int]]:
    global _FORMATIONS
    if _FORMATIONS is None:
        _FORMATIONS = _load_formations()
    return _FORMATIONS


def _compute_formation_grid(
    w: list[list[list[bool]]], eggs: list[int], food_count: list[int],
    maiden_states: list[int], map_idx: int, snail_x: float,
    snail_vel: float, snail_last_ts: float, rel_ts: float,
    berries_avail: int, gold_sym: float,
) -> tuple[list[list[float]], list[int]]:
    """Compute feature vectors for 35 formations x 2 teams.

    For each team, sweep all 35 canonical worker formations while holding
    the other team constant. Returns (70 vectors, [blue_current_idx, gold_current_idx]).
    """
    formations = _get_formations()
    vectors: list[list[float]] = []
    current_indices = [0, 0]

    # Find current formation index for each team
    for team in range(2):
        n_warrior = sum(1 for wi in range(4) if w[team][wi][3] and not w[team][wi][2])
        n_speed_warrior = sum(1 for wi in range(4) if w[team][wi][3] and w[team][wi][2])
        n_speed_drone = sum(1 for wi in range(4) if not w[team][wi][3] and w[team][wi][2])
        n_drone = sum(1 for wi in range(4) if not w[team][wi][3] and not w[team][wi][2])
        for fi, f in enumerate(formations):
            if (f['n_warrior'] == n_warrior and f['n_speed_warrior'] == n_speed_warrior
                    and f['n_speed_drone'] == n_speed_drone and f['n_drone'] == n_drone):
                current_indices[team] = fi
                break

    for team in range(2):
        for f in formations:
            w_copy = copy.deepcopy(w)
            # Assign formation to workers in canonical order:
            # speed warriors first, then warriors, then speed drones, then drones
            wi = 0
            for _ in range(f['n_speed_warrior']):
                w_copy[team][wi][2] = True   # has_speed
                w_copy[team][wi][3] = True   # has_wings
                wi += 1
            for _ in range(f['n_warrior']):
                w_copy[team][wi][2] = False
                w_copy[team][wi][3] = True
                wi += 1
            for _ in range(f['n_speed_drone']):
                w_copy[team][wi][2] = True
                w_copy[team][wi][3] = False
                wi += 1
            for _ in range(f['n_drone']):
                w_copy[team][wi][2] = False
                w_copy[team][wi][3] = False
                wi += 1
            vec = _vectorize_counterfactual(
                w_copy, eggs, food_count, maiden_states, map_idx, snail_x,
                snail_vel, snail_last_ts, rel_ts, berries_avail, gold_sym)
            vectors.append(vec)

    return vectors, current_indices


# Per-piece forms (has_food, has_speed, has_wings): the five ladder slots,
# then a speed drone with a berry (drawn in the berry slot for speed drones).
PIECE_FORMS = (
    (False, False, False),  # drone
    (True, False, False),   # drone carrying a berry
    (False, True, False),   # speed drone
    (False, False, True),   # warrior
    (False, True, True),    # speed warrior
    (True, True, False),    # speed drone carrying a berry
)


def _compute_piece_grid(
    w: list[list[list[bool]]], eggs: list[int], food_count: list[int],
    maiden_states: list[int], map_idx: int, snail_x: float,
    snail_vel: float, snail_last_ts: float, rel_ts: float,
    berries_avail: int, gold_sym: float,
) -> tuple[list[list[int]], list[tuple[int, int, int, list[float] | None]]]:
    """Win chance with one specific worker set to each PIECE_FORMS form.

    Returns (codes, vecs): codes[team][widx] is the worker's current form
    (speed | wings << 1 | food << 2), and vecs lists
    (team, widx, form_idx, feature_vector), everything else held fixed.
    """
    codes: list[list[int]] = [[0] * 4, [0] * 4]
    vecs: list[tuple[int, int, int, list[float] | None]] = []
    for team in range(2):
        for widx in range(4):
            _, food, speed, wings = w[team][widx]
            codes[team][widx] = int(speed) + 2 * int(wings) + 4 * int(food)
            for fi, (f_food, f_speed, f_wings) in enumerate(PIECE_FORMS):
                cw = copy.deepcopy(w)
                cw[team][widx][1] = f_food
                cw[team][widx][2] = f_speed
                cw[team][widx][3] = f_wings
                vecs.append((team, widx, fi, _vectorize_counterfactual(
                    cw, eggs, food_count, maiden_states, map_idx, snail_x,
                    snail_vel, snail_last_ts, rel_ts, berries_avail, gold_sym)))
    return codes, vecs


def _vectorize_game(
    raw_events: list[tuple[datetime.datetime, str, str]],
    counterfactuals: bool = False,
    berry_difficulty: bool = False,
    history: bool = False,
) -> dict[str, Any] | None:
    """Replay one game's events and produce all feature vectors.

    Returns a dict with vectorized data (no model needed), or None if invalid.
    This is the CPU-heavy step that benefits from multiprocessing.
    """
    raw_events.sort(key=lambda x: x[0])

    gamestart_dt: datetime.datetime | None = None
    map_name: str | None = None
    gold_on_left: bool | None = None
    vid = 0

    for dt, event_type, values_str in raw_events:
        if event_type == 'gamestart' and gamestart_dt is None:
            gamestart_dt = dt
        if event_type == 'mapstart' and map_name is None:
            vals = values_str[1:-1].split(',')
            map_name = vals[0]
            gold_on_left = (vals[1] == 'True')
            vid = game_version.version_id(vals[4]) if len(vals) > 4 else 0

    if gamestart_dt is None or map_name is None or gold_on_left is None:
        return None

    map_lookup = _MAP_LOOKUPS.get((map_name, gold_on_left))
    if map_lookup is None:
        return None

    berry_lookup: dict[tuple[int, int], int] = map_lookup['berry_lookup']  # type: ignore[assignment]
    maiden_lookup: dict[tuple[int, int], tuple[str, int]] = map_lookup['maiden_lookup']  # type: ignore[assignment]
    map_idx: int = map_lookup['map_index']  # type: ignore[assignment]
    total_berries: int = game_version.total_berries(
        map_name, vid, map_lookup['total_berries'])  # type: ignore[arg-type]

    # Initialize game state
    w: list[list[list[bool]]] = [[[False, False, False, False] for _ in range(4)] for _ in range(2)]
    eggs = [2, 2]
    food_dep = [[False] * 12, [False] * 12]
    food_count = [0, 0]
    maiden_states = [0, 0, 0, 0, 0]
    berries_avail = total_berries
    famine_t: float | None = None  # when the map ran out of berries; they respawn FAMINE_RESPAWN_S later
    snail_x = float(SCREEN_WIDTH) / 2.0
    snail_vel = 0.0
    snail_last_ts = 0.0
    snail_rider = 0  # pid riding the snail, 0 if none
    # Per state: (snail pixel x now, velocity px/s, rider pid), for the viewer's snail marker
    snail_info: list[tuple[float, float, int]] = []
    gold_sym = 1.0 if gold_on_left else -1.0
    # Game-history columns (60-feature model); what-if rows keep the actual history
    tracker = HistoryTracker() if history else None

    # Collect feature vectors and timestamps
    states: list[list[float] | None] = []
    timestamps: list[float] = []
    # For counterfactuals: list of (event_idx, event_name, feature_vec_or_list)
    cf_entries: list[tuple[int, str, list[float] | None]] = [] if counterfactuals else []
    # For egg grid: list of (event_idx, 9 feature vectors, [current_blue_eggs, current_gold_eggs])
    eg_entries: list[tuple[int, list[list[float] | None], list[int]]] = [] if counterfactuals else []
    # Each range holds all legal single-slot successors or an exact terminal win.
    br_entries: list[tuple[int, str, list[list[float]], float | None]] = []
    # For snail grid: list of (event_idx, 12 position vectors, takeover vector, snail_x, snail_vel, gold_sym)
    sg_entries: list[tuple[int, list[list[float]], list[float] | None, float, float, float]] = [] if counterfactuals else []
    # For formation grid: list of (event_idx, 70 feature vectors, [blue_current_idx, gold_current_idx])
    fg_entries: list[tuple[int, list[list[float]], list[int]]] = [] if counterfactuals else []
    # For piece grid: list of (event_idx, codes, [(team, widx, action, vec)])
    pg_entries: list[tuple[int, list[list[int]], list[tuple[int, int, int, list[float] | None]]]] = []

    for dt, event_type, values_str in raw_events:
        rel_ts = (dt - gamestart_dt).total_seconds()
        if famine_t is not None and rel_ts >= famine_t + game_version.FAMINE_RESPAWN_S:
            berries_avail = total_berries  # famine over: the berries respawned
            famine_t = None
        vals = values_str[1:-1].split(',') if event_type not in _NO_VALS_EVENTS else []

        # Vectorize BEFORE applying this event (same as fast_materialize)
        if rel_ts > 5.0:
            buf: list[list[float] | None] = [None]
            _vectorize_state(buf, 0, w, eggs, food_count, maiden_states,
                             map_idx, snail_x, snail_vel, snail_last_ts,
                             rel_ts, berries_avail, gold_sym)
            hist = tracker.row() if tracker is not None else []
            adjusted = preferred_berry_counts(food_dep, map_idx) + hist if berry_difficulty else None
            if adjusted is not None:
                assert buf[0] is not None
                buf[0].extend(adjusted)
            states.append(buf[0])
            timestamps.append(rel_ts)
            snail_info.append((snail_x + (rel_ts - snail_last_ts) * snail_vel,
                               snail_vel, snail_rider))

            if counterfactuals:
                event_idx = len(states) - 1
                cfs = _compute_counterfactuals(
                    w, eggs, food_count, maiden_states,
                    map_idx, snail_x, snail_vel, snail_last_ts,
                    rel_ts, berries_avail, gold_sym)
                for name, vec_or_list in cfs:
                    if adjusted is not None and vec_or_list is not None:
                        vec_or_list.extend(adjusted)
                    cf_entries.append((event_idx, name, vec_or_list))
                # A next berry can fill any currently empty hole. With 11
                # already filled, victory is exact and never scored by the model.
                for team, name in ((0, 'bb'), (1, 'gb')):
                    open_slots = [i for i, filled in enumerate(food_dep[team]) if not filled]
                    if not open_slots:
                        continue
                    if len(open_slots) == 1:
                        br_entries.append((event_idx, name, [], 1.0 if team == 0 else 0.0))
                        continue
                    successors = []
                    # The 52-feature models cannot distinguish holes.
                    for slot in (open_slots if berry_difficulty else open_slots[:1]):
                        hypothetical_food = [list(dep) for dep in food_dep]
                        hypothetical_food[team][slot] = True
                        counts = list(food_count)
                        counts[team] += 1
                        v = _vectorize_counterfactual(w, eggs, counts, maiden_states, map_idx,
                                                      snail_x, snail_vel, snail_last_ts, rel_ts,
                                                      max(0, berries_avail - 1), gold_sym)
                        assert v is not None
                        if berry_difficulty:
                            v.extend(preferred_berry_counts(hypothetical_food, map_idx) + hist)
                        successors.append(v)
                    br_entries.append((event_idx, name, successors, None))
                eg_vecs = _compute_egg_grid(
                    w, food_count, maiden_states,
                    map_idx, snail_x, snail_vel, snail_last_ts,
                    rel_ts, berries_avail, gold_sym)
                if adjusted is not None:
                    for vec in eg_vecs:
                        if vec is not None: vec.extend(adjusted)
                eg_entries.append((event_idx, eg_vecs, list(eggs)))
                sg_vecs, sg_takeover = _compute_snail_grid(
                    w, eggs, food_count, maiden_states,
                    map_idx, snail_x, snail_vel, snail_last_ts,
                    rel_ts, berries_avail, gold_sym)
                if adjusted is not None:
                    for vec in sg_vecs: vec.extend(adjusted)
                    if sg_takeover is not None: sg_takeover.extend(adjusted)
                sg_entries.append((event_idx, sg_vecs, sg_takeover, snail_x, snail_vel, gold_sym))
                fg_vecs, fg_current = _compute_formation_grid(
                    w, eggs, food_count, maiden_states,
                    map_idx, snail_x, snail_vel, snail_last_ts,
                    rel_ts, berries_avail, gold_sym)
                if adjusted is not None:
                    for vec in fg_vecs: vec.extend(adjusted)
                fg_entries.append((event_idx, fg_vecs, fg_current))
                pg_codes, pg_vecs = _compute_piece_grid(
                    w, eggs, food_count, maiden_states,
                    map_idx, snail_x, snail_vel, snail_last_ts,
                    rel_ts, berries_avail, gold_sym)
                if adjusted is not None:
                    for _, _, _, vec in pg_vecs:
                        if vec is not None: vec.extend(adjusted)
                pg_entries.append((event_idx, pg_codes, pg_vecs))

        if tracker is not None and rel_ts > 5.0:
            if event_type == 'playerKill':
                kp = int(vals[3])
                if vals[4] == 'Queen':
                    tracker.kill(rel_ts, int(vals[2]) % 2, True, False, False)
                else:
                    victim = w[kp % 2][(kp - 3) // 2]
                    tracker.kill(rel_ts, int(vals[2]) % 2, False, victim[3], victim[2])
            tracker.advance(rel_ts)

        # Apply state mutation (copied from fast_materialize._process_game)
        if event_type == 'spawn':
            pid = int(vals[0])
            is_bot = vals[1] == 'True'
            team = pid % 2
            widx = (pid - 3) // 2
            w[team][widx][0] = is_bot
        elif event_type == 'carryFood':
            pid = int(vals[0])
            team = pid % 2
            widx = (pid - 3) // 2
            w[team][widx][1] = True
        elif event_type == 'berryDeposit':
            hole_x, hole_y = int(vals[0]), int(vals[1])
            pid = int(vals[2])
            team = pid % 2
            widx = (pid - 3) // 2
            w[team][widx][1] = False
            bi = berry_lookup[(hole_x, hole_y)]
            if not food_dep[team][bi]:
                food_dep[team][bi] = True
                food_count[team] += 1
            berries_avail -= 1
            if berries_avail <= 0 and famine_t is None:
                famine_t = rel_ts
        elif event_type == 'berryKickIn':
            hole_x, hole_y = int(vals[0]), int(vals[1])
            pid = int(vals[2])
            own_team = vals[3] == 'True'
            team = pid % 2
            if not own_team:
                team = 1 - team
            bi = berry_lookup[(hole_x, hole_y)]
            if not food_dep[team][bi]:
                food_dep[team][bi] = True
                food_count[team] += 1
            berries_avail -= 1
            if berries_avail <= 0 and famine_t is None:
                famine_t = rel_ts
        elif event_type == 'blessMaiden':
            mx, my = int(vals[0]), int(vals[1])
            color = 1 if vals[2] == 'Blue' else -1
            _, midx = maiden_lookup[(mx, my)]
            maiden_states[midx] = color
        elif event_type == 'useMaiden':
            mtype = vals[2]
            pid = int(vals[3])
            team = pid % 2
            widx = (pid - 3) // 2
            if mtype == 'maiden_speed':
                w[team][widx][2] = True
            else:
                w[team][widx][3] = True
            w[team][widx][1] = False
            berries_avail -= 1  # the carried berry is spent at the gate
            if berries_avail <= 0 and famine_t is None:
                famine_t = rel_ts
        elif event_type == 'playerKill':
            killed_pid = int(vals[3])
            killed_cat = vals[4]
            team = killed_pid % 2
            if killed_cat == 'Queen':
                eggs[team] -= 1
            else:
                widx = (killed_pid - 3) // 2
                w[team][widx][1] = False
                w[team][widx][2] = False
                w[team][widx][3] = False
        elif event_type == 'getOnSnail':
            sx = int(vals[0])
            rider_pid = int(vals[2])
            snail_x = float(sx)
            snail_rider = rider_pid
            snail_last_ts = rel_ts
            rider_team = rider_pid % 2
            rider_widx = (rider_pid - 3) // 2
            has_speed = w[rider_team][rider_widx][2]
            base_speed = SPEED_SNAIL_PPS if has_speed else VANILLA_SNAIL_PPS
            snail_vel = base_speed * _snail_mult(gold_on_left, rider_team)
        elif event_type == 'snailEat':
            sx = int(vals[0])
            rider_pid = int(vals[2])
            snail_x = float(sx)
            snail_rider = rider_pid
            snail_last_ts = rel_ts
            rider_team = rider_pid % 2
            rider_widx = (rider_pid - 3) // 2
            has_speed = w[rider_team][rider_widx][2]
            base_speed = SPEED_SNAIL_PPS if has_speed else VANILLA_SNAIL_PPS
            snail_vel = base_speed * _snail_mult(gold_on_left, rider_team)
        elif event_type == 'getOffSnail':
            snail_x = float(int(vals[0]))
            snail_last_ts = rel_ts
            snail_vel = 0.0
            snail_rider = 0
        elif event_type == 'snailEscape':
            snail_x = float(int(vals[0]))
            snail_last_ts = rel_ts
            snail_vel = 0.0
            snail_rider = 0

    if not states:
        return None

    return {
        'states': states,
        'timestamps': timestamps,
        'snail_info': snail_info,
        'gold_on_left': gold_on_left,
        'counterfactuals': counterfactuals,
        'cf_entries': cf_entries,
        'eg_entries': eg_entries,
        'br_entries': br_entries,
        'sg_entries': sg_entries,
        'fg_entries': fg_entries,
        'pg_entries': pg_entries,
    }


def _vectorize_game_wrapper(
    args: tuple[int, list[tuple[datetime.datetime, str, str]], bool] |
          tuple[int, list[tuple[datetime.datetime, str, str]], bool, bool],
) -> tuple[int, dict[str, Any] | None]:
    """Wrapper for multiprocessing Pool — unpacks args tuple."""
    game_id, events, counterfactuals, *extra = args
    return game_id, _vectorize_game(events, counterfactuals, *extra)


def _predict_and_assemble(
    vec_data: dict[str, Any],
    model: Any,
    contributions: str | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Run model prediction on vectorized game data and assemble results.

    model is anything with .predict(X) -> P(blue wins): LightGBM, CatBoost,
    or an ebm_model.EBMPredictor. With contributions set (EBM only), each entry
    also gets 'x': logit contributions, see _add_contributions.
    """
    states = vec_data['states']
    timestamps = vec_data['timestamps']
    snail_info = vec_data.get('snail_info', [])
    gold_on_left = vec_data['gold_on_left']
    counterfactuals = vec_data['counterfactuals']
    cf_entries = vec_data['cf_entries']
    eg_entries = vec_data['eg_entries']
    br_entries = vec_data.get('br_entries', [])
    sg_entries = vec_data['sg_entries']
    fg_entries = vec_data['fg_entries']
    pg_entries = vec_data.get('pg_entries', [])

    if not counterfactuals or not cf_entries:
        # Simple path: just baseline predictions
        X = np.array(states, dtype=np.float32)
        preds = model.predict(X)
        results = [{'t': round(t, 2), 'p': round(float(p), 4)}
                   for t, p in zip(timestamps, preds)]
        _add_contributions(results, model, X, contributions)
        return results, gold_on_left

    # Counterfactual path: batch all vectors into one predict call
    n_baselines = len(states)
    all_vectors = list(states)

    cf_map: list[tuple[int, str, int]] = []
    for event_idx, name, vec in cf_entries:
        start = len(all_vectors)
        all_vectors.append(vec)
        cf_map.append((event_idx, name, start))

    eg_map: list[tuple[int, int, list[int]]] = []
    for event_idx, eg_vecs, current_eggs in eg_entries:
        start = len(all_vectors)
        all_vectors.extend(eg_vecs)
        eg_map.append((event_idx, start, current_eggs))

    br_map: list[tuple[int, str, int, int, float | None]] = []
    for event_idx, name, vectors, terminal in br_entries:
        start = len(all_vectors)
        all_vectors.extend(vectors)
        br_map.append((event_idx, name, start, len(vectors), terminal))

    sg_map: list[tuple[int, int, int | None, float, float, float]] = []
    for event_idx, sg_vecs, sg_takeover, sx, sv, gsym in sg_entries:
        pos_start = len(all_vectors)
        # _vectorize_counterfactual always returns a vector (never None) for
        # snail positions, so we extend without filtering unlike berry grid.
        all_vectors.extend(sg_vecs)
        takeover_idx: int | None = None
        if sg_takeover is not None:
            takeover_idx = len(all_vectors)
            all_vectors.append(sg_takeover)
        sg_map.append((event_idx, pos_start, takeover_idx, sx, sv, gsym))

    fg_map: list[tuple[int, int, list[int]]] = []
    for event_idx, fg_vecs, fg_current in fg_entries:
        start = len(all_vectors)
        all_vectors.extend(fg_vecs)
        fg_map.append((event_idx, start, fg_current))

    pg_map: list[tuple[int, list[list[int]], list[tuple[int, int, int, int]]]] = []
    for event_idx, pg_codes, pg_vecs in pg_entries:
        slots = []
        for team, widx, a, vec in pg_vecs:
            if vec is None:
                continue
            slots.append((team, widx, a, len(all_vectors)))
            all_vectors.append(vec)
        pg_map.append((event_idx, pg_codes, slots))

    X = np.array(all_vectors, dtype=np.float32)
    all_preds = model.predict(X)
    baseline_preds = all_preds[:n_baselines]

    # Build per-event counterfactual dicts
    cf_dicts: list[dict[str, float]] = [{} for _ in range(n_baselines)]
    for event_idx, name, start in cf_map:
        delta = float(all_preds[start] - baseline_preds[event_idx])
        if abs(delta) >= 0.001:  # skip negligible
            cf_dicts[event_idx][name] = round(delta, 4)

    # Build per-event egg grid arrays
    eg_arrays: dict[int, list[float]] = {}
    ee_arrays: dict[int, list[int]] = {}
    for event_idx, start, current_eggs in eg_map:
        eg_arrays[event_idx] = [round(float(all_preds[start + i]), 4) for i in range(9)]
        ee_arrays[event_idx] = current_eggs

    # Ranges are differences in P(blue wins), not confidence intervals.
    berry_ranges: list[dict[str, list[float]]] = [{} for _ in range(n_baselines)]
    for event_idx, name, start, count, terminal in br_map:
        vals = [terminal] if terminal is not None else all_preds[start:start + count]
        deltas = [float(p) - float(baseline_preds[event_idx]) for p in vals]
        berry_ranges[event_idx][name] = [round(min(deltas), 4), round(max(deltas), 4)]

    # Build per-event snail grid arrays
    sp_arrays: dict[int, list[float]] = {}
    sc_arrays: dict[int, int] = {}
    st_arrays: dict[int, float] = {}
    for event_idx, pos_start, takeover_idx, sx, sv, gsym in sg_map:
        sp_arrays[event_idx] = [round(float(all_preds[pos_start + i]), 4) for i in range(SNAIL_CHUNKS)]
        # Quantize current snail position to track-relative index 0-11
        baseline_vec = states[event_idx]
        if baseline_vec is not None:
            norm_pos = baseline_vec[49]  # snail_pos feature
            # Recover pixel position: norm_pos = (px / 1920 - 0.5) * gold_sym
            inferred_px = (norm_pos / gsym + 0.5) * SCREEN_WIDTH
            # For !gold_on_left (gsym=-1), pixel space is mirrored
            if gsym < 0:
                inferred_px = SCREEN_WIDTH - inferred_px
            sc_arrays[event_idx] = _snail_px_to_index(inferred_px)
        if takeover_idx is not None:
            st_arrays[event_idx] = round(float(all_preds[takeover_idx]), 4)

    # Build per-event formation grid arrays
    fp_arrays: dict[int, list[float]] = {}
    fi_arrays: dict[int, list[int]] = {}
    for event_idx, start, fg_current in fg_map:
        fp_arrays[event_idx] = [round(float(all_preds[start + i]), 4)
                                for i in range(FORMATION_COUNT * 2)]
        fi_arrays[event_idx] = fg_current

    # Per-piece arrays: pw[team][widx] = current form code; pf[team][widx]
    # = P(blue wins) with that worker in each PIECE_FORMS form.
    pw_arrays: dict[int, list[list[int]]] = {}
    pf_arrays: dict[int, list[list[list[float | None]]]] = {}
    for event_idx, pg_codes, slots in pg_map:
        pf: list[list[list[float | None]]] = [
            [[None] * len(PIECE_FORMS) for _ in range(4)] for _ in range(2)]
        for team, widx, a, idx in slots:
            pf[team][widx][a] = round(float(all_preds[idx]), 4)
        pw_arrays[event_idx] = pg_codes
        pf_arrays[event_idx] = pf

    results: list[dict[str, Any]] = []
    for i, (t, p) in enumerate(zip(timestamps, baseline_preds)):
        entry: dict[str, Any] = {'t': round(t, 2), 'p': round(float(p), 4)}
        if i < len(snail_info):
            # Snail marker: pixel x (screen frame), velocity px/s, rider pid (0 = none)
            sx_px, sv, sr = snail_info[i]
            entry['sx'] = round(sx_px, 1)
            if sv:
                entry['sv'] = round(sv, 2)
            if sr:
                entry['sr'] = sr
        if cf_dicts[i]:
            entry['c'] = cf_dicts[i]
        if i in eg_arrays:
            entry['eg'] = eg_arrays[i]
            entry['ee'] = ee_arrays[i]
        if berry_ranges[i]:
            entry['cr'] = berry_ranges[i]
        if i in sp_arrays:
            entry['sp'] = sp_arrays[i]
            # sc absent if baseline_vec was None (shouldn't happen in practice)
            if i in sc_arrays:
                entry['sc'] = sc_arrays[i]
            # st absent when snail is idle (vel==0, takeover == baseline)
            if i in st_arrays:
                entry['st'] = st_arrays[i]
        if i in fp_arrays:
            entry['fp'] = fp_arrays[i]
            entry['fi'] = fi_arrays[i]
        if i in pw_arrays:
            entry['pw'] = pw_arrays[i]
            entry['pf'] = pf_arrays[i]
        results.append(entry)
    _add_contributions(results, model, np.array(states, dtype=np.float32),
                       contributions)
    return results, gold_on_left


TOP_TERMS = 8


def _add_contributions(results: list[dict[str, Any]], model: Any,
                       X: npt.NDArray[np.float32], mode: str | None) -> None:
    """Attach EBM logit contributions (Blue-positive) to each entry as 'x'.

    mode 'groups': every game-concept group (ebm_model.GROUP_NAMES), which
    sum to logit P(blue wins). mode 'terms': the TOP_TERMS largest-|value| raw
    EBM terms.
    """
    if not mode or not hasattr(model, 'contributions') or len(X) == 0:
        return
    if mode == 'groups':
        from ebm_model import GROUP_NAMES
        for entry, row in zip(results, model.group_contributions(X)):
            entry['x'] = {g: round(float(v), 4) for g, v in zip(GROUP_NAMES, row)}
        return
    contribs, _ = model.contributions(X)
    names = model.term_names
    top = np.argsort(-np.abs(contribs), axis=1)[:, :TOP_TERMS]
    for entry, row, idx in zip(results, contribs, top):
        entry['x'] = {names[j]: round(float(row[j]), 4) for j in idx}


def load_games_from_partitions(
    data_dir: str,
    target_game_ids: set[int],
) -> dict[int, list[tuple[datetime.datetime, str, str]]]:
    """Scan partition files and load events for target game IDs.

    Returns dict {game_id: [(datetime, event_type, values_str), ...]}.
    """
    games: dict[int, list[tuple[datetime.datetime, str, str]]] = {}
    found_ids: set[int] = set()
    target_set = set(target_game_ids)

    files = sorted(glob.glob(os.path.join(data_dir, 'gameevents_*.csv.gz')))
    if not files:
        print(f"No partition files found in {data_dir}", file=sys.stderr)
        return games

    for filename in files:
        with gzip.open(filename, 'rt') as f:
            reader = csv.reader(f)
            next(reader)  # skip header
            for row in reader:
                game_id = int(row[COL_GAME_ID])
                if game_id not in target_set:
                    continue
                event_type = row[COL_TYPE]
                if event_type in SKIP_EVENTS:
                    continue
                if game_id not in games:
                    games[game_id] = []
                    found_ids.add(game_id)
                games[game_id].append(
                    (_parse_ts(row[COL_TS]), event_type, row[COL_VALUES])
                )

        # Early exit if we found all target games
        if found_ids == target_set:
            break

    missing = target_set - found_ids
    if missing:
        print(f"Warning: {len(missing)} games not found: {sorted(missing)[:10]}",
              file=sys.stderr)

    return games


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Export model predictions for specified games')
    parser.add_argument('--model', required=True,
                        help='Path to LightGBM, CatBoost, or EBM model')
    parser.add_argument('--chapters',
                        help='Path to chapter JSON file (extracts game IDs)')
    parser.add_argument('--game-ids', type=int, nargs='+',
                        help='Specific game IDs to export')
    parser.add_argument('--output', '-o', required=True,
                        help='Output JSON file path')
    parser.add_argument('--name',
                        help='Model name (default: derived from model filename)')
    parser.add_argument('--data-dir', default='unfiltered_partitioned',
                        help='Directory containing gameevents partitions '
                             '(default: unfiltered_partitioned)')
    parser.add_argument('--counterfactuals', action='store_true',
                        help='Compute counterfactual event deltas for each '
                             'prediction point')
    parser.add_argument('--contributions', choices=['groups', 'terms'],
                        help='EBM models only: add logit contributions to each '
                             'point as "x" (groups: per game concept, summing '
                             'to the logit; terms: top raw EBM terms)')
    args = parser.parse_args()

    # Collect target game IDs
    target_game_ids: set[int] = set()
    if args.chapters:
        with open(args.chapters) as f:
            chapter_data = json.load(f)
        for ch in chapter_data['chapters']:
            target_game_ids.add(ch['game_id'])
        print(f"Loaded {len(target_game_ids)} game IDs from {args.chapters}")
    if args.game_ids:
        target_game_ids.update(args.game_ids)

    if not target_game_ids:
        parser.error('Must specify --chapters or --game-ids')

    # Load model
    print(f"Loading model from {args.model}...")
    model = load_win_model(args.model)
    if args.contributions and not hasattr(model, 'contributions'):
        parser.error('--contributions needs an EBM (.ebm.pkl) model')

    # Load game events from partitions
    print(f"Scanning {args.data_dir}/ for {len(target_game_ids)} games...")
    games = load_games_from_partitions(args.data_dir, target_game_ids)
    print(f"Found {len(games)} games")

    # Phase 1: Vectorize all games in parallel (CPU-bound Python)
    work_items = [(game_id, events, args.counterfactuals, getattr(model, 'berry_difficulty', False),
                   getattr(model, 'history', False))
                  for game_id, events in sorted(games.items())]
    n_workers = min(len(work_items), multiprocessing.cpu_count() or 1)
    print(f"Vectorizing {len(work_items)} games with {n_workers} workers...")
    with multiprocessing.Pool(n_workers) as pool:
        vec_results = pool.map(_vectorize_game_wrapper, work_items)

    # Phase 2: Predict sequentially (LightGBM uses threads internally)
    results: dict[str, list[dict[str, Any]]] = {}
    gold_on_left_map: dict[str, bool] = {}
    for game_id, vec_data in vec_results:
        if vec_data is None:
            continue
        preds, gol = _predict_and_assemble(vec_data, model,
                                           args.contributions)
        results[str(game_id)] = preds
        gold_on_left_map[str(game_id)] = gol

    print(f"Generated predictions for {len(results)} games")

    # Build output
    model_name = args.name or os.path.splitext(os.path.basename(args.model))[0]
    output: dict[str, object] = {
        'name': model_name,
        'model_path': args.model,
        'exported_at': datetime.datetime.now().isoformat(),
        'games': results,
        'gold_on_left': gold_on_left_map,
    }

    # Ensure output directory exists
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)

    with open(args.output, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"Saved to {args.output}")


if __name__ == '__main__':
    main()

"""Fast path for game state materialization: CSV events -> numpy feature matrix.

Produces numerically identical output to preprocess.create_game_states_matrix
but avoids the OO overhead: no GameEvent/GameState classes, no copy.deepcopy,
no per-event numpy array creation. Writes directly into pre-allocated buffers.
"""

import csv
import datetime
import glob
import gzip
import json
import os
import random

import numpy as np
import numpy.typing as npt

from _types import MaterializeResult

# --- Constants (inlined from constants.py) ---

SCREEN_WIDTH = 1920
VANILLA_SNAIL_PPS = 20.896215463
SPEED_SNAIL_PPS = 28.209890875

MAP_NAMES = ['map_day', 'map_night', 'map_dusk', 'map_twilight']
MAP_INDEX: dict[str, int] = {name: i for i, name in enumerate(MAP_NAMES)}

NUM_FEATURES = 52
NUM_FEATURES_WITH_RATINGS = 62
# Opt-in: 2 difficulty-adjusted berry counts (blue, gold) appended after the base features.
NUM_BERRY_DIFFICULTY_FEATURES = 2
NUM_FEATURES_WITH_BERRY_DIFFICULTY = NUM_FEATURES + NUM_BERRY_DIFFICULTY_FEATURES

# Opt-in time-since features: seconds since each team's most recent event of each
# kind, blue kinds then gold kinds, after the berry difficulty columns (if any).
# An event that has not happened yet counts from gamestart. kq-rs: state::time_since.
TIME_SINCE_KINDS: tuple[str, ...] = (
    'queen_death',    # this team's queen died
    'warrior_death',  # this team lost a warrior
    'drone_death',    # this team lost a drone (non-warrior worker)
    'gate_flip',      # a gate changed to this team's color
    'snail_push',     # a rider of this team started moving the snail (getOnSnail / snailEat)
    'berry',          # a berry went into this team's hive (deposit or kick-in)
)
TS_QUEEN_DEATH, TS_WARRIOR_DEATH, TS_DRONE_DEATH, TS_GATE_FLIP, TS_SNAIL_PUSH, TS_BERRY = range(len(TIME_SINCE_KINDS))
NUM_TIME_SINCE_FEATURES = 2 * len(TIME_SINCE_KINDS)

# Opt-in gate age: seconds since each of the 5 gates last changed color (gamestart if never),
# after the time-since columns (if any). Team-neutral. kq-rs: State::gate_ts.
NUM_GATE_AGE_FEATURES = 5

SKIP_EVENTS = frozenset({
    'gameend', 'playernames',
    'reserveMaiden', 'unreserveMaiden',
    'cabinetOnline', 'cabinetOffline',
    'bracket', 'tstart', 'tournamentValidation', 'checkIfTournamentRunning',
    'glance',
    'enteredGameScreen', 'signInPlayer', 'signOutPlayer',
})

# Events that don't need values parsing
_NO_VALS_EVENTS = frozenset({'gamestart', 'victory', 'mapstart'})

# CSV column indices (id, timestamp, event_type, values, game_id)
COL_TS = 1
COL_TYPE = 2
COL_VALUES = 3
COL_GAME_ID = 4


# --- Map lookup tables (built once at module load) ---

def _build_map_lookups(json_path: str | None = None) -> dict[tuple[str, bool], dict[str, object]]:
    """Build flat lookup dicts for all 8 map configurations (4 maps x 2 orientations).

    Returns dict keyed by (map_name_str, gold_on_left_bool) -> {
        'berry_lookup': {(x,y) -> berry_index},
        'maiden_lookup': {(x,y) -> (type_str, maiden_index)},
        'total_berries': int,
        'snail_track_width': float,
        'map_index': int,
    }
    """
    if json_path is None:
        json_path = os.path.join(os.path.dirname(__file__), 'map_structure_info.json')

    with open(json_path, 'rb') as f:
        raw = json.load(f)

    lookups: dict[tuple[str, bool], dict[str, object]] = {}
    for map_name, info in raw.items():
        map_idx = MAP_INDEX[map_name]

        # gold_on_left=True: left_berries=gold, right_berries=blue
        berry_gol: dict[tuple[int, int], int] = {}
        for i, (x, y) in enumerate(info['left_berries']):
            berry_gol[(x, y)] = i
        for i, (x, y) in enumerate(info['right_berries']):
            berry_gol[(x, y)] = i

        maiden_gol: dict[tuple[int, int], tuple[str, int]] = {}
        for idx, (mtype, x, y) in enumerate(info['maiden_info']):
            maiden_gol[(x, y)] = (mtype, idx)

        lookups[(map_name, True)] = {
            'berry_lookup': berry_gol,
            'maiden_lookup': maiden_gol,
            'total_berries': info['total_berries'],
            'snail_track_width': info['snail_track_width'],
            'map_index': map_idx,
        }

        # gold_on_left=False: swap berry ownership, flip maiden x coords
        berry_gor: dict[tuple[int, int], int] = {}
        for i, (x, y) in enumerate(info['right_berries']):
            berry_gor[(x, y)] = i
        for i, (x, y) in enumerate(info['left_berries']):
            berry_gor[(x, y)] = i

        maiden_gor: dict[tuple[int, int], tuple[str, int]] = {}
        for idx, (mtype, x, y) in enumerate(info['maiden_info']):
            maiden_gor[(SCREEN_WIDTH - x, y)] = (mtype, idx)

        lookups[(map_name, False)] = {
            'berry_lookup': berry_gor,
            'maiden_lookup': maiden_gor,
            'total_berries': info['total_berries'],
            'snail_track_width': info['snail_track_width'],
            'map_index': map_idx,
        }

    return lookups


_MAP_LOOKUPS = _build_map_lookups()


# --- Berry difficulty (opt-in features) ---

def _load_berry_difficulty(json_path: str | None = None) -> list[list[float]]:
    """Per-map (MAP_NAMES order) list of 12 per-hole difficulty weights, mean 1."""
    if json_path is None:
        json_path = os.path.join(os.path.dirname(__file__), 'berry_difficulty_weights.json')
    with open(json_path) as f:
        raw = json.load(f)
    return [[float(x) for x in raw[name]] for name in MAP_NAMES]


BERRY_DIFFICULTY_WEIGHTS = _load_berry_difficulty()


def berry_difficulty_counts(food_dep: list[list[bool]], map_idx: int) -> list[float]:
    """Difficulty-adjusted berry counts [blue, gold]: 12 - sum of weights of empty holes.

    Equals the raw berry count when every hole weighs 1. Subtraction runs in hole
    order in float64; kq-rs state::berry_difficulty matches it bit for bit.
    """
    wts = BERRY_DIFFICULTY_WEIGHTS[map_idx]
    out = []
    for team in (0, 1):
        adj = 12.0
        dep = food_dep[team]
        for s in range(12):
            if not dep[s]:
                adj -= wts[s]
        out.append(adj)
    return out


def new_time_since() -> list[list[float]]:
    """last_ts[team][kind], all at gamestart (0.0)."""
    return [[0.0] * len(TIME_SINCE_KINDS), [0.0] * len(TIME_SINCE_KINDS)]


def time_since_values(last_ts: list[list[float]], event_ts: float) -> list[float]:
    """The 12 time-since features at event_ts: blue kinds, then gold kinds."""
    return [event_ts - t for t in last_ts[0]] + [event_ts - t for t in last_ts[1]]


# --- Timestamp parsing ---

def _parse_ts(ts_str: str) -> datetime.datetime:
    """Parse ISO timestamp to datetime. Uses C-implemented fromisoformat."""
    return datetime.datetime.fromisoformat(ts_str)


# --- Snail direction helper ---

def _snail_mult(gold_on_left: bool, team_int: int) -> int:
    """Snail movement multiplier. team_int: 0=blue, 1=gold."""
    if gold_on_left:
        return -1 if team_int == 1 else 1
    else:
        return 1 if team_int == 1 else -1


# --- Direct buffer vectorization ---

# Pre-built map one-hot vectors
_MAP_ONE_HOT: list[list[float]] = [[1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0]]


def _vectorize_team(tw: list[list[bool]], eggs: int, fc: int,
                    queen_mu: float = 0.0,
                    worker_mus: list[float] | None = None) -> list[float]:
    """Vectorize one team into a 20 or 25-element list. Returns list of floats.

    When worker_mus is provided, produces 25 features (with queen_mu and per-worker mu).
    Otherwise produces 20 features (original layout).
    """
    # Compute powers and sort indices
    w0, w1, w2, w3 = tw[0], tw[1], tw[2], tw[3]
    pw: list[tuple[float, int, list[bool]]] = [
        (w0[3] + w0[2] * 0.5 + w0[1] * 0.25, 0, w0),
        (w1[3] + w1[2] * 0.5 + w1[1] * 0.25, 1, w1),
        (w2[3] + w2[2] * 0.5 + w2[1] * 0.25, 2, w2),
        (w3[3] + w3[2] * 0.5 + w3[1] * 0.25, 3, w3),
    ]
    pw.sort()

    # Count warrior types
    nv = 0
    ns = 0
    if w0[3]:
        ns += w0[2]; nv += (not w0[2])
    if w1[3]:
        ns += w1[2]; nv += (not w1[2])
    if w2[3]:
        ns += w2[2]; nv += (not w2[2])
    if w3[3]:
        ns += w3[2]; nv += (not w3[2])

    if worker_mus is not None:
        a_w, a_i, a = pw[0]; b_w, b_i, b = pw[1]; c_w, c_i, c = pw[2]; d_w, d_i, d = pw[3]
        return [float(eggs), float(fc), float(nv), float(ns), queen_mu,
                float(a[0]), float(a[1]), float(a[2]), float(a[3]), worker_mus[a_i],
                float(b[0]), float(b[1]), float(b[2]), float(b[3]), worker_mus[b_i],
                float(c[0]), float(c[1]), float(c[2]), float(c[3]), worker_mus[c_i],
                float(d[0]), float(d[1]), float(d[2]), float(d[3]), worker_mus[d_i]]
    else:
        a, b, c, d = pw[0][2], pw[1][2], pw[2][2], pw[3][2]
        return [float(eggs), float(fc), float(nv), float(ns),
                float(a[0]), float(a[1]), float(a[2]), float(a[3]),
                float(b[0]), float(b[1]), float(b[2]), float(b[3]),
                float(c[0]), float(c[1]), float(c[2]), float(c[3]),
                float(d[0]), float(d[1]), float(d[2]), float(d[3])]


def _vectorize_state(buf: npt.NDArray[np.float32] | list[list[float] | None],
                     idx: int,
                     w: list[list[list[bool]]],
                     eggs: list[int],
                     food_count: list[int],
                     maiden_states: list[int],
                     map_idx: int,
                     snail_x: float,
                     snail_vel: float,
                     snail_last_ts: float,
                     event_ts: float,
                     berries_avail: int,
                     gold_sym: float,
                     game_ratings: npt.NDArray[np.float32] | None = None,
                     extra: list[float] | None = None) -> None:
    """Write features directly into buf[idx] via list assignment.

    52 features when game_ratings is None, 62 when provided; `extra` (e.g. the
    berry difficulty counts) is appended at the end.
    """
    inferred_pos = snail_x + (event_ts - snail_last_ts) * snail_vel
    snail_pos = (inferred_pos / SCREEN_WIDTH - 0.5) * gold_sym
    snail_spd = (snail_vel / SPEED_SNAIL_PPS) * gold_sym

    if game_ratings is not None:
        # Blue: queen=ratings[1], workers widx 0-3=ratings[3,5,7,9]
        blue_queen_mu = float(game_ratings[1])
        blue_worker_mus = [float(game_ratings[3]), float(game_ratings[5]),
                           float(game_ratings[7]), float(game_ratings[9])]
        # Gold: queen=ratings[0], workers widx 0-3=ratings[2,4,6,8]
        gold_queen_mu = float(game_ratings[0])
        gold_worker_mus = [float(game_ratings[2]), float(game_ratings[4]),
                           float(game_ratings[6]), float(game_ratings[8])]
        blue_team = _vectorize_team(w[0], eggs[0], food_count[0], blue_queen_mu, blue_worker_mus)
        gold_team = _vectorize_team(w[1], eggs[1], food_count[1], gold_queen_mu, gold_worker_mus)
    else:
        blue_team = _vectorize_team(w[0], eggs[0], food_count[0])
        gold_team = _vectorize_team(w[1], eggs[1], food_count[1])

    buf[idx] = (
        blue_team
        + gold_team
        + [float(maiden_states[0]), float(maiden_states[1]),
           float(maiden_states[2]), float(maiden_states[3]),
           float(maiden_states[4])]
        + _MAP_ONE_HOT[map_idx]
        + [snail_pos, snail_spd, berries_avail / 70.0]
        + (extra or [])
    )


# --- Per-game processing ---

def _process_game(raw_events: list[tuple[datetime.datetime, str, str]],
                  output_buf: npt.NDArray[np.float32],
                  label_buf: npt.NDArray[np.int8],
                  timestamp_buf: npt.NDArray[np.float32],
                  write_idx: int,
                  drop_prob: float,
                  rng: random.Random,
                  game_ratings: npt.NDArray[np.float32] | None = None,
                  berry_difficulty: bool = False,
                  time_since: bool = False,
                  gate_age: bool = False) -> int:
    """Process one game's events, write feature vectors into output_buf.

    raw_events: list of (datetime, event_type, values_str)
    game_ratings: optional 10-element array of pre-game mu values (positions 1-10)
    Returns: new write_idx, or -1 if buffer needs growth.
    """
    # Sort by timestamp
    raw_events.sort(key=lambda x: x[0])

    # Find gamestart for time normalization, mapstart for map config
    gamestart_dt: datetime.datetime | None = None
    map_name: str | None = None
    gold_on_left: bool | None = None

    for dt, event_type, values_str in raw_events:
        if event_type == 'gamestart' and gamestart_dt is None:
            gamestart_dt = dt
        if event_type == 'mapstart' and map_name is None:
            vals = values_str[1:-1].split(',')
            map_name = vals[0]
            gold_on_left = (vals[1] == 'True')

    if gamestart_dt is None or map_name is None or gold_on_left is None:
        return write_idx

    # Check last event is victory
    last_type = raw_events[-1][1]
    if last_type != 'victory':
        return write_idx

    last_vals = raw_events[-1][2][1:-1].split(',')
    label = 1 if last_vals[0] == 'Blue' else 0

    # Get map lookup
    map_lookup = _MAP_LOOKUPS.get((map_name, gold_on_left))
    if map_lookup is None:
        return write_idx

    berry_lookup: dict[tuple[int, int], int] = map_lookup['berry_lookup']  # type: ignore[assignment]
    maiden_lookup: dict[tuple[int, int], tuple[str, int]] = map_lookup['maiden_lookup']  # type: ignore[assignment]
    map_idx: int = map_lookup['map_index']  # type: ignore[assignment]
    total_berries: int = map_lookup['total_berries']  # type: ignore[assignment]

    # Initialize game state as local variables
    # w[team][worker_idx] = [is_bot, has_food, has_speed, has_wings]
    w: list[list[list[bool]]] = [[[False, False, False, False] for _ in range(4)] for _ in range(2)]
    eggs = [2, 2]
    food_dep = [[False] * 12, [False] * 12]
    food_count = [0, 0]
    maiden_states = [0, 0, 0, 0, 0]  # 0=neutral, 1=blue, -1=gold
    berries_avail = total_berries
    snail_x = float(SCREEN_WIDTH) / 2.0
    snail_vel = 0.0
    snail_last_ts = 0.0

    gold_sym = 1.0 if gold_on_left else -1.0
    last_ts = new_time_since()
    gate_ts = [0.0] * 5

    # Pre-compute drop_prob check
    no_drop = (drop_prob == 0.0)

    # Event replay loop
    for dt, event_type, values_str in raw_events:
        rel_ts = (dt - gamestart_dt).total_seconds()

        # Pre-split values once per event
        ev_vals: list[str] = values_str[1:-1].split(',') if event_type not in _NO_VALS_EVENTS else []

        # Vectorize BEFORE applying this event
        if rel_ts > 5.0 and (no_drop or rng.random() > drop_prob):
            extra = ((berry_difficulty_counts(food_dep, map_idx) if berry_difficulty else [])
                     + (time_since_values(last_ts, rel_ts) if time_since else [])
                     + ([rel_ts - t for t in gate_ts] if gate_age else []))
            _vectorize_state(output_buf, write_idx,
                             w, eggs, food_count, maiden_states,
                             map_idx, snail_x, snail_vel, snail_last_ts,
                             rel_ts, berries_avail, gold_sym, game_ratings, extra)
            label_buf[write_idx] = label
            timestamp_buf[write_idx] = rel_ts
            write_idx += 1

        # Apply state mutation
        if event_type == 'spawn':
            pid = int(ev_vals[0])
            is_bot = ev_vals[1] == 'True'
            team = pid % 2
            widx = (pid - 3) // 2
            w[team][widx][0] = is_bot

        elif event_type == 'carryFood':
            pid = int(ev_vals[0])
            team = pid % 2
            widx = (pid - 3) // 2
            w[team][widx][1] = True

        elif event_type == 'berryDeposit':
            hole_x, hole_y = int(ev_vals[0]), int(ev_vals[1])
            pid = int(ev_vals[2])
            team = pid % 2
            widx = (pid - 3) // 2
            w[team][widx][1] = False
            bi = berry_lookup[(hole_x, hole_y)]
            last_ts[team][TS_BERRY] = rel_ts
            if not food_dep[team][bi]:
                food_dep[team][bi] = True
                food_count[team] += 1
            berries_avail -= 1

        elif event_type == 'berryKickIn':
            hole_x, hole_y = int(ev_vals[0]), int(ev_vals[1])
            pid = int(ev_vals[2])
            own_team = ev_vals[3] == 'True'
            team = pid % 2
            if not own_team:
                team = 1 - team
            bi = berry_lookup[(hole_x, hole_y)]
            last_ts[team][TS_BERRY] = rel_ts
            if not food_dep[team][bi]:
                food_dep[team][bi] = True
                food_count[team] += 1
            berries_avail -= 1

        elif event_type == 'blessMaiden':
            mx, my = int(ev_vals[0]), int(ev_vals[1])
            color = 1 if ev_vals[2] == 'Blue' else -1
            _, midx = maiden_lookup[(mx, my)]
            if maiden_states[midx] != color:
                last_ts[0 if color == 1 else 1][TS_GATE_FLIP] = rel_ts
                gate_ts[midx] = rel_ts
            maiden_states[midx] = color

        elif event_type == 'useMaiden':
            mtype = ev_vals[2]
            pid = int(ev_vals[3])
            team = pid % 2
            widx = (pid - 3) // 2
            if mtype == 'maiden_speed':
                w[team][widx][2] = True
            else:
                w[team][widx][3] = True
            w[team][widx][1] = False

        elif event_type == 'playerKill':
            killed_pid = int(ev_vals[3])
            killed_cat = ev_vals[4]
            team = killed_pid % 2
            if killed_cat == 'Queen':
                eggs[team] -= 1
                last_ts[team][TS_QUEEN_DEATH] = rel_ts
            else:
                widx = (killed_pid - 3) // 2
                last_ts[team][TS_WARRIOR_DEATH if w[team][widx][3] else TS_DRONE_DEATH] = rel_ts
                w[team][widx][1] = False
                w[team][widx][2] = False
                w[team][widx][3] = False

        elif event_type == 'getOnSnail':
            sx = int(ev_vals[0])
            rider_pid = int(ev_vals[2])
            snail_x = float(sx)
            snail_last_ts = rel_ts
            rider_team = rider_pid % 2
            rider_widx = (rider_pid - 3) // 2
            last_ts[rider_team][TS_SNAIL_PUSH] = rel_ts
            has_speed = w[rider_team][rider_widx][2]
            base_speed = SPEED_SNAIL_PPS if has_speed else VANILLA_SNAIL_PPS
            snail_vel = base_speed * _snail_mult(gold_on_left, rider_team)

        elif event_type == 'snailEat':
            sx = int(ev_vals[0])
            rider_pid = int(ev_vals[2])
            snail_x = float(sx)
            snail_last_ts = rel_ts
            rider_team = rider_pid % 2
            rider_widx = (rider_pid - 3) // 2
            last_ts[rider_team][TS_SNAIL_PUSH] = rel_ts
            has_speed = w[rider_team][rider_widx][2]
            base_speed = SPEED_SNAIL_PPS if has_speed else VANILLA_SNAIL_PPS
            snail_vel = base_speed * _snail_mult(gold_on_left, rider_team)

        elif event_type == 'getOffSnail':
            snail_x = float(int(ev_vals[0]))
            snail_last_ts = rel_ts
            snail_vel = 0.0

        elif event_type == 'snailEscape':
            snail_x = float(int(ev_vals[0]))
            snail_last_ts = rel_ts
            snail_vel = 0.0

        # gamestart, mapstart, victory: no state mutation

    return write_idx


# --- Main entry point ---

def fast_materialize(csv_path: str,
                     drop_state_probability: float = 0.0,
                     ratings_by_game: dict[int, npt.NDArray[np.float32]] | None = None,
                     max_games: int | None = None,
                     berry_difficulty: bool = False,
                     time_since: bool = False,
                     gate_age: bool = False) -> MaterializeResult:
    """Fast path: CSV events -> (feature_matrix, labels, game_ids, timestamps).

    Args:
        csv_path: Glob pattern for CSV/gzip files (e.g. 'data/gameevents_*.csv.gz')
        drop_state_probability: Probability of dropping each eligible state (0.0 = keep all)
        ratings_by_game: Optional dict {game_id: np.array(10)} of pre-game mu values.
            When provided, output has 62 features (with rating features).
            When None, output has 52 features (original layout).
        max_games: Optional limit on number of games to process.
        berry_difficulty: Append the 2 difficulty-adjusted berry counts (blue, gold)
            as the last columns (52 -> 54, or 62 -> 64 with ratings).
        time_since: Append the 12 time-since features (TIME_SINCE_KINDS, blue then
            gold) after those.
        gate_age: Append the 5 gate ages (seconds since each gate last changed color) after those.

    Returns:
        (states, labels, game_ids, timestamps): numpy arrays of shape
        (N, num_features), (N,), (N,), (N,). timestamps are seconds since gamestart.
    """
    num_features = NUM_FEATURES_WITH_RATINGS if ratings_by_game is not None else NUM_FEATURES
    if berry_difficulty:
        num_features += NUM_BERRY_DIFFICULTY_FEATURES
    if time_since:
        num_features += NUM_TIME_SINCE_FEATURES
    if gate_age:
        num_features += NUM_GATE_AGE_FEATURES

    # Phase 1: Read all CSV rows, group by game_id
    games: dict[int, list[tuple[datetime.datetime, str, str]]] = {}
    game_order: list[int] = []

    for filename in sorted(glob.glob(csv_path)):
        opener = gzip.open if filename.endswith('.gz') else open
        with opener(filename, 'rt') as f:
            reader = csv.reader(f)
            next(reader)  # skip header
            for row in reader:
                event_type = row[COL_TYPE]
                if event_type in SKIP_EVENTS:
                    continue
                game_id = int(row[COL_GAME_ID])
                if game_id not in games:
                    if max_games is not None and len(game_order) >= max_games:
                        break
                    games[game_id] = []
                    game_order.append(game_id)
                games[game_id].append((_parse_ts(row[COL_TS]), event_type, row[COL_VALUES]))
        if max_games is not None and len(game_order) >= max_games:
            break

    # Phase 2: Pre-allocate output buffers (total_events is the absolute max rows)
    total_events = sum(len(evts) for evts in games.values())
    output_buf = np.empty((total_events, num_features), dtype=np.float32)
    label_buf = np.empty(total_events, dtype=np.int8)
    game_id_buf = np.empty(total_events, dtype=np.int64)
    timestamp_buf = np.empty(total_events, dtype=np.float32)
    write_idx = 0

    # Phase 3: Process each game
    rng = random.Random(42)

    for game_id in game_order:
        raw_events = games[game_id]
        game_ratings: npt.NDArray[np.float32] | None = None
        if ratings_by_game is not None:
            game_ratings = ratings_by_game.get(game_id)
        start_idx = write_idx
        try:
            write_idx = _process_game(raw_events, output_buf, label_buf,
                                      timestamp_buf, write_idx,
                                      drop_state_probability, rng, game_ratings,
                                      berry_difficulty, time_since, gate_age)
        except Exception:
            continue
        game_id_buf[start_idx:write_idx] = game_id

    # Phase 4: Trim to actual size
    return (output_buf[:write_idx], label_buf[:write_idx],
            game_id_buf[:write_idx], timestamp_buf[:write_idx])

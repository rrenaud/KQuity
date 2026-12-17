"""Feature extraction for game quality classification.

Computes per-game summary features from CSV event streams.
Designed for fast iteration: modify features here, re-run classifier.
"""

import os
import sys
from collections import defaultdict
from itertools import combinations, groupby

import pandas as pd

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from preprocess import (
    iterate_events_from_csv,
    normalize_times, GameValidationError,
    GameStartEvent, MapStartEvent, VictoryEvent, SpawnEvent,
    PlayerKillEvent, CarryFoodEvent, BerryDepositEvent, BerryKickInEvent,
    BlessMaidenEvent, UseMaidenEvent, GetOnSnailEvent, SnailEatEvent,
    GetOffSnailEvent, SnailEscapeEvent, GlanceEvent,
    position_id_to_team,
)
from constants import PlayerCategory, Map, VictoryCondition, Team, ContestableState, MaidenType
import map_structure

GAMEPLAY_EVENT_TYPES: tuple[type, ...] = (
    PlayerKillEvent, CarryFoodEvent, BerryDepositEvent, BerryKickInEvent,
    BlessMaidenEvent, UseMaidenEvent, GetOnSnailEvent, SnailEatEvent,
    GetOffSnailEvent, SnailEscapeEvent,
)

ALL_PIDS: range = range(1, 11)     # PIDs 1-10: all cabinet positions
WORKER_PIDS: range = range(3, 11)  # PIDs 3-10 are workers; 1-2 are queens


def _best_gate_triple_window(gate_bless_times: defaultdict[int, list[float]]) -> float:
    """Find minimum time window covering a bless at 3 different maidens.

    gate_bless_times: dict mapping maiden_index -> [timestamps]
    Returns the minimum time span, or float('inf') if no triple exists.
    """
    best = float('inf')
    maiden_indices = [idx for idx, times in gate_bless_times.items() if times]
    if len(maiden_indices) < 3:
        return best

    for triple in combinations(maiden_indices, 3):
        # Merge-style sliding window across 3 sorted timestamp lists
        lists = [gate_bless_times[idx] for idx in triple]
        # For each combination, find minimum window covering one from each list
        # Use pointer-based approach: advance the pointer with the smallest value
        ptrs = [0] * 3
        while True:
            times = [lists[i][ptrs[i]] for i in range(3)]
            window = max(times) - min(times)
            if window < best:
                best = window
            # Advance the pointer with the smallest time
            min_idx = times.index(min(times))
            ptrs[min_idx] += 1
            if ptrs[min_idx] >= len(lists[min_idx]):
                break
    return best


# A bump (glance) counts as an assist when the bumped player is killed (or
# eaten by the snail) by a teammate of the bumper within this many seconds.
# Kills show a clear excess of victim-vs-killer's-teammate glances in the
# ~1s before them, falling to a flat baseline after that.
BUMP_ASSIST_WINDOW = 1.0

BUMPER_ROLES: tuple[str, ...] = ('queen', 'warrior', 'drone', 'snail_rider')


class BumpAssistTracker:
    """Credits bump assists within one game.

    A bump assist: player B bumps (glances) enemy V, and within
    BUMP_ASSIST_WINDOW seconds V is killed by K, a teammate of B (K != B), or
    eaten by the snail with K riding it. At most one assist per kill/eat,
    credited to the most recent qualifying bumper. The bumper's role is taken
    at bump time: queen, warrior (wings), snail_rider (on the snail), else
    drone (speed drones included).

    The playerKill that completes a snail eat is not a second kill: the eat is
    the event a bump can set up, so it is scored at eat time.
    """

    def __init__(self) -> None:
        self.glances = 0
        self.assists = {role: 0 for role in BUMPER_ROLES}
        self.assists_on_kill = 0        # victim killed by a teammate's strike
        self.assists_on_snail_eat = 0   # victim bumped into the snail's mouth
        self.assists_on_queen = 0       # victim was a queen
        self.kill_events = 0            # kills + eats an assist could set up
        self.assisting_pids: set[int] = set()
        self._wings: set[int] = set()
        self._riders: set[int] = set()
        self._being_eaten: set[int] = set()
        # victim pid -> list of (timestamp, bumper pid, bumper role)
        self._bumps: defaultdict[int, list[tuple[float, int, str]]] = defaultdict(list)

    def _role(self, pid: int) -> str:
        if pid in (1, 2):
            return 'queen'
        if pid in self._riders:
            return 'snail_rider'
        if pid in self._wings:
            return 'warrior'
        return 'drone'

    def _credit(self, victim: int, killer: int, t: float) -> str | None:
        self.kill_events += 1
        for bt, bumper, role in reversed(self._bumps.get(victim, ())):
            if t - bt > BUMP_ASSIST_WINDOW:
                break
            if bumper != killer and bumper % 2 == killer % 2:
                self.assists[role] += 1
                self.assisting_pids.add(bumper)
                if victim in (1, 2):
                    self.assists_on_queen += 1
                return role
        return None

    def observe(self, event: object) -> None:
        t = event.timestamp  # type: ignore[attr-defined]
        if isinstance(event, GlanceEvent):
            self.glances += 1
            a, b = event.position_ids
            if a % 2 != b % 2:  # glances are only ever between opponents
                self._bumps[b].append((t, a, self._role(a)))
                self._bumps[a].append((t, b, self._role(b)))
        elif isinstance(event, UseMaidenEvent):
            if event.maiden_type == MaidenType.maiden_wings:
                self._wings.add(event.position_id)
        elif isinstance(event, GetOnSnailEvent):
            self._riders.add(event.rider_position_id)
        elif isinstance(event, GetOffSnailEvent):
            self._riders.discard(event.position_id)
        elif isinstance(event, SnailEatEvent):
            self._being_eaten.add(event.eaten_position_id)
            if self._credit(event.eaten_position_id, event.rider_position_id, t):
                self.assists_on_snail_eat += 1
        elif isinstance(event, SnailEscapeEvent):
            self._being_eaten.discard(event.escaped_position_id)
        elif isinstance(event, PlayerKillEvent):
            victim = event.killed_position_id
            if victim in self._being_eaten:
                self._being_eaten.discard(victim)  # eat completed; scored at eat
            elif self._credit(victim, event.killer_position_id, t):
                self.assists_on_kill += 1
            self._wings.discard(victim)
            self._riders.discard(victim)
            self._bumps.pop(victim, None)

    def features(self, duration: float) -> dict[str, float]:
        total = sum(self.assists.values())
        row: dict[str, float] = {
            'total_glances': self.glances,
            'glance_rate': self.glances / duration,
            'bump_assists': total,
            'bump_assist_rate': total / duration,
            'bump_assist_kill_frac': total / self.kill_events if self.kill_events else 0.0,
            'bump_assist_players': len(self.assisting_pids),
            'bump_assists_on_kill': self.assists_on_kill,
            'bump_assists_on_snail_eat': self.assists_on_snail_eat,
            'bump_assists_on_queen': self.assists_on_queen,
        }
        for role in BUMPER_ROLES:
            row[f'bump_assists_by_{role}'] = self.assists[role]
        return row


def _iterate_games(events):  # type: ignore[no-untyped-def]
    """Group events by consecutive game_id and normalize times, skipping games
    with no gamestart (e.g. unparseable maps), as the Rust port does."""
    for game_id, group in groupby(events, key=lambda e: e.game_id):
        try:
            yield game_id, normalize_times(list(group))
        except GameValidationError:
            continue


def compute_quality_features(csv_path: str, bump_assists: bool = False) -> pd.DataFrame:
    """Compute per-game quality features from a CSV event stream.

    Args:
        csv_path: Glob pattern or path to CSV/CSV.gz game event files.
        bump_assists: Also parse glance (bump) events and add the
            BUMP_FEATURE_COLUMNS. Off by default, so the 69 default features
            (and the Rust port's parity with them) are unchanged.

    Returns:
        pd.DataFrame with one row per game and len(FEATURE_COLUMNS) feature
        columns (+ len(BUMP_FEATURE_COLUMNS) with bump_assists).
    """
    map_structure_infos = map_structure.MapStructureInfos()
    rows = []
    game_count = 0

    events = iterate_events_from_csv(csv_path, include_glance=bump_assists)
    for game_id, game_events in _iterate_games(events):
        game_count += 1

        # Find key structural events (gamestart/map_start are near the
        # beginning; victory is always the last event)
        gamestart = None
        map_start = None
        victory = None

        for event in game_events:
            if isinstance(event, GameStartEvent) and gamestart is None:
                gamestart = event
            elif isinstance(event, MapStartEvent) and map_start is None:
                map_start = event
            elif isinstance(event, VictoryEvent):
                victory = event

        if gamestart is None or victory is None:
            continue

        duration = victory.timestamp  # already normalized
        if duration <= 0:
            continue

        # Resolve map info for maiden index lookup
        map_info = None
        if map_start is not None:
            try:
                map_info = map_structure_infos.get_map_info(
                    map_start.map, map_start.gold_on_left)
            except (KeyError, ValueError):
                pass

        # --- Accumulators ---
        bot_pids = set()
        total_kills = 0
        queen_kills = 0
        first_kill_t = None
        total_carry = 0
        first_carry_t = None
        total_deposit = 0
        total_kick_in = 0
        total_bless = 0
        first_bless_t = None
        total_use_maiden = 0
        first_maiden_use_t = None
        total_get_on_snail = 0
        first_snail_t = None
        total_snail_eat = 0
        total_snail_escape = 0
        first_snail_escape_t = None
        total_get_off_snail = 0
        first_get_off_snail_t = None
        gameplay_event_count = 0

        player_event_counts: defaultdict[int, int] = defaultdict(int)
        active_pids = set()
        worker_first_objective_t = {}  # pid -> timestamp
        first_event_by_pid = {}  # pid -> timestamp of first gameplay event
        first_maiden_use_by_team = {}  # Team -> timestamp
        first_maiden_use_by_pid = {}   # pid -> timestamp
        carry_timestamps = []          # all CarryFood timestamps (for Nth pickup)
        bless_timestamps = []          # all BlessMaiden timestamps (for Nth bless)

        # Gate triple tracking: team -> maiden_index -> [timestamps]
        gate_bless_times: dict[Team, defaultdict[int, list[float]]] = {
            Team.BLUE: defaultdict(list),
            Team.GOLD: defaultdict(list),
        }
        bump_tracker = BumpAssistTracker() if bump_assists else None

        for event in game_events:
            if bump_tracker is not None:
                bump_tracker.observe(event)
            if isinstance(event, SpawnEvent):
                if event.is_bot:
                    bot_pids.add(event.position_id)

            elif isinstance(event, PlayerKillEvent):
                total_kills += 1
                if event.killed_player_category == PlayerCategory.Queen:
                    queen_kills += 1
                if first_kill_t is None:
                    first_kill_t = event.timestamp
                active_pids.add(event.killer_position_id)
                active_pids.add(event.killed_position_id)
                player_event_counts[event.killer_position_id] += 1

            elif isinstance(event, CarryFoodEvent):
                total_carry += 1
                carry_timestamps.append(event.timestamp)
                if first_carry_t is None:
                    first_carry_t = event.timestamp
                pid = event.position_id
                active_pids.add(pid)
                player_event_counts[pid] += 1
                if pid in WORKER_PIDS and pid not in worker_first_objective_t:
                    worker_first_objective_t[pid] = event.timestamp

            elif isinstance(event, BerryDepositEvent):
                total_deposit += 1
                active_pids.add(event.position_id)
                player_event_counts[event.position_id] += 1

            elif isinstance(event, BerryKickInEvent):
                total_kick_in += 1
                active_pids.add(event.position_id)
                player_event_counts[event.position_id] += 1

            elif isinstance(event, BlessMaidenEvent):
                total_bless += 1
                bless_timestamps.append(event.timestamp)
                if first_bless_t is None:
                    first_bless_t = event.timestamp
                # Track gate bless times for triple window
                if map_info is not None:
                    try:
                        _, maiden_index = map_info.get_type_and_maiden_index(
                            event.maiden_x, event.maiden_y)
                        team = Team.BLUE if event.gate_color == ContestableState.BLUE else Team.GOLD
                        gate_bless_times[team][maiden_index].append(event.timestamp)
                    except ValueError:
                        pass

            elif isinstance(event, UseMaidenEvent):
                total_use_maiden += 1
                if first_maiden_use_t is None:
                    first_maiden_use_t = event.timestamp
                pid = event.position_id
                active_pids.add(pid)
                player_event_counts[pid] += 1
                team = position_id_to_team(pid)
                if team not in first_maiden_use_by_team:
                    first_maiden_use_by_team[team] = event.timestamp
                if pid not in first_maiden_use_by_pid:
                    first_maiden_use_by_pid[pid] = event.timestamp

            elif isinstance(event, GetOnSnailEvent):
                total_get_on_snail += 1
                if first_snail_t is None:
                    first_snail_t = event.timestamp
                pid = event.rider_position_id
                active_pids.add(pid)
                player_event_counts[pid] += 1
                if pid in WORKER_PIDS and pid not in worker_first_objective_t:
                    worker_first_objective_t[pid] = event.timestamp

            elif isinstance(event, SnailEatEvent):
                total_snail_eat += 1
                active_pids.add(event.rider_position_id)
                player_event_counts[event.rider_position_id] += 1

            elif isinstance(event, GetOffSnailEvent):
                total_get_off_snail += 1
                if first_get_off_snail_t is None:
                    first_get_off_snail_t = event.timestamp
                active_pids.add(event.position_id)
                player_event_counts[event.position_id] += 1

            elif isinstance(event, SnailEscapeEvent):
                total_snail_escape += 1
                if first_snail_escape_t is None:
                    first_snail_escape_t = event.timestamp
                active_pids.add(event.escaped_position_id)
                player_event_counts[event.escaped_position_id] += 1

            if isinstance(event, GAMEPLAY_EVENT_TYPES):
                gameplay_event_count += 1
                # Track first gameplay event per cabinet position
                pids_in_event = []
                if hasattr(event, 'position_id'):
                    pids_in_event.append(event.position_id)
                if hasattr(event, 'killer_position_id'):
                    pids_in_event.append(event.killer_position_id)
                if hasattr(event, 'killed_position_id'):
                    pids_in_event.append(event.killed_position_id)
                if hasattr(event, 'rider_position_id'):
                    pids_in_event.append(event.rider_position_id)
                if hasattr(event, 'eaten_position_id'):
                    pids_in_event.append(event.eaten_position_id)
                if hasattr(event, 'escaped_position_id'):
                    pids_in_event.append(event.escaped_position_id)
                for pid in pids_in_event:
                    if pid not in first_event_by_pid:
                        first_event_by_pid[pid] = event.timestamp

        # --- Derived features ---
        # Glances are excluded so the default features don't depend on bump_assists
        total_events = sum(1 for e in game_events if not isinstance(e, GlanceEvent))
        active_player_count = len(active_pids)
        total_player_events = sum(player_event_counts.values())
        max_player_share = (
            max(player_event_counts.values()) / total_player_events
            if total_player_events > 0 else 1.0
        )

        # Workers who never touched berry or snail
        objective_times = [worker_first_objective_t.get(pid) for pid in WORKER_PIDS]
        workers_never_touched = sum(1 for t in objective_times if t is None)
        workers_with_objective = [t for t in objective_times if t is not None]
        max_worker_first_objective = (
            max(workers_with_objective) if workers_with_objective else duration
        )

        # Gate triple window
        best_triple = min(
            _best_gate_triple_window(gate_bless_times[Team.BLUE]),
            _best_gate_triple_window(gate_bless_times[Team.GOLD]),
        )
        if best_triple == float('inf'):
            best_triple = 9999.0

        # NaN-fill for time_to_first_*: use duration if event never happened
        first_kill_t = first_kill_t if first_kill_t is not None else duration
        first_carry_t = first_carry_t if first_carry_t is not None else duration
        first_bless_t = first_bless_t if first_bless_t is not None else duration
        first_maiden_use_t = first_maiden_use_t if first_maiden_use_t is not None else duration
        first_snail_t = first_snail_t if first_snail_t is not None else duration
        first_snail_escape_t = first_snail_escape_t if first_snail_escape_t is not None else duration
        first_get_off_snail_t = first_get_off_snail_t if first_get_off_snail_t is not None else duration

        # Victory condition one-hot
        vc = victory.victory_condition
        # Map one-hot
        map_id = map_start.map if map_start else None

        # Per-team first maiden use (sorted so team identity doesn't matter)
        team_maiden_times = sorted([
            first_maiden_use_by_team.get(Team.BLUE, duration),
            first_maiden_use_by_team.get(Team.GOLD, duration),
        ])
        # Per-PID first maiden use (sorted ascending, 8 workers only — queens can't use maidens)
        pid_maiden_times = sorted(
            first_maiden_use_by_pid.get(pid, duration) for pid in WORKER_PIDS
        )

        # Time to Nth berry pickup (fill with duration if fewer than N pickups)
        time_to_6_carry = carry_timestamps[5] if len(carry_timestamps) >= 6 else duration

        # Time to Nth maiden bless (fill with duration if fewer than N blesses)
        def _time_to_nth(timestamps: list[float], n: int) -> float:
            return timestamps[n - 1] if len(timestamps) >= n else duration
        time_to_3_bless = _time_to_nth(bless_timestamps, 3)
        time_to_5_bless = _time_to_nth(bless_timestamps, 5)
        time_to_10_bless = _time_to_nth(bless_timestamps, 10)

        # Per-cab-position first event times, sorted ascending (team-agnostic)
        cab_first_times = sorted(
            first_event_by_pid.get(pid, duration) for pid in ALL_PIDS
        )

        row = {
            'game_id': game_id,
            # Basic (10)
            'duration_seconds': duration,
            'total_event_count': total_events,
            'bot_count': len(bot_pids),
            'vc_military': float(vc == VictoryCondition.military),
            'vc_economic': float(vc == VictoryCondition.economic),
            'vc_snail': float(vc == VictoryCondition.snail),
            'map_day': float(map_id == Map.map_day) if map_id else 0.0,
            'map_night': float(map_id == Map.map_night) if map_id else 0.0,
            'map_dusk': float(map_id == Map.map_dusk) if map_id else 0.0,
            'map_twilight': float(map_id == Map.map_twilight) if map_id else 0.0,
            # Counts (12)
            'total_kills': total_kills,
            'queen_kills': queen_kills,
            'total_carry_food': total_carry,
            'total_berry_deposits': total_deposit,
            'total_berry_kick_ins': total_kick_in,
            'total_bless_maiden': total_bless,
            'total_use_maiden': total_use_maiden,
            'total_get_on_snail': total_get_on_snail,
            'total_snail_eat': total_snail_eat,
            'total_snail_escape': total_snail_escape,
            'total_get_off_snail': total_get_off_snail,
            'gameplay_events': gameplay_event_count,
            # Rates (10)
            'gameplay_eps': gameplay_event_count / duration,
            'events_per_second': total_events / duration,
            'kill_rate': total_kills / duration,
            'carry_rate': total_carry / duration,
            'bless_rate': total_bless / duration,
            'deposit_rate': total_deposit / duration,
            'maiden_use_rate': total_use_maiden / duration,
            'snail_rate': total_get_on_snail / duration,
            'snail_escape_rate': total_snail_escape / duration,
            'get_off_snail_rate': total_get_off_snail / duration,
            # Temporal (7)
            'time_to_first_kill': first_kill_t,
            'time_to_first_carry': first_carry_t,
            'time_to_first_bless': first_bless_t,
            'time_to_first_maiden_use': first_maiden_use_t,
            'time_to_first_snail': first_snail_t,
            'time_to_first_snail_escape': first_snail_escape_t,
            'time_to_first_get_off_snail': first_get_off_snail_t,
            # Engagement (4)
            'active_player_count': active_player_count,
            'workers_never_touched_objective': workers_never_touched,
            'max_player_event_share': max_player_share,
            'max_worker_first_objective': max_worker_first_objective,
            # Gate triples (2)
            'best_gate_triple_window': best_triple,
            'best_gate_triple_window_frac': best_triple / duration if best_triple < 9999.0 else 9999.0,
        }
        # Per-cab first event (10) — sorted ascending
        for i, t in enumerate(cab_first_times):
            row[f'first_event_cab_{i+1:02d}'] = t
        # Per-team first maiden use (2) — sorted ascending
        row['first_maiden_use_team_1'] = team_maiden_times[0]
        row['first_maiden_use_team_2'] = team_maiden_times[1]
        # Per-PID first maiden use (8) — sorted ascending across workers
        for i, t in enumerate(pid_maiden_times):
            row[f'first_maiden_use_pid_{i+1:02d}'] = t
        # Time to 6 berry pickups (1)
        row['time_to_6_carry'] = time_to_6_carry
        # Time to Nth maiden bless (3)
        row['time_to_3_bless'] = time_to_3_bless
        row['time_to_5_bless'] = time_to_5_bless
        row['time_to_10_bless'] = time_to_10_bless
        if bump_tracker is not None:
            row.update(bump_tracker.features(duration))
        rows.append(row)

    df = pd.DataFrame(rows)
    print(f'{csv_path}: {game_count} games streamed, {len(df)} with gamestart+victory')
    return df


# Feature columns (excludes game_id)
FEATURE_COLUMNS: list[str] = [
    # Basic (10)
    'duration_seconds', 'total_event_count', 'bot_count',
    'vc_military', 'vc_economic', 'vc_snail',
    'map_day', 'map_night', 'map_dusk', 'map_twilight',
    # Counts (12)
    'total_kills', 'queen_kills', 'total_carry_food',
    'total_berry_deposits', 'total_berry_kick_ins',
    'total_bless_maiden', 'total_use_maiden',
    'total_get_on_snail', 'total_snail_eat', 'total_snail_escape', 'total_get_off_snail',
    'gameplay_events',
    # Rates (10)
    'gameplay_eps', 'events_per_second', 'kill_rate', 'carry_rate',
    'bless_rate', 'deposit_rate', 'maiden_use_rate', 'snail_rate', 'snail_escape_rate',
    'get_off_snail_rate',
    # Temporal (7)
    'time_to_first_kill', 'time_to_first_carry', 'time_to_first_bless',
    'time_to_first_maiden_use', 'time_to_first_snail', 'time_to_first_snail_escape',
    'time_to_first_get_off_snail',
    # Engagement (4)
    'active_player_count', 'workers_never_touched_objective',
    'max_player_event_share', 'max_worker_first_objective',
    # Gate triples (2)
    'best_gate_triple_window', 'best_gate_triple_window_frac',
    # Per-cab first event (10)
] + [f'first_event_cab_{i:02d}' for i in range(1, 11)] + [
    # Per-team first maiden use (2)
    'first_maiden_use_team_1', 'first_maiden_use_team_2',
    # Per-PID first maiden use (8)
] + [f'first_maiden_use_pid_{i:02d}' for i in range(1, 9)] + [
    # Time to Nth (4)
    'time_to_6_carry',
    'time_to_3_bless', 'time_to_5_bless', 'time_to_10_bless',
]

# Opt-in bump-assist features (compute_quality_features(..., bump_assists=True)).
BUMP_FEATURE_COLUMNS: list[str] = [
    'total_glances', 'glance_rate',
    'bump_assists', 'bump_assist_rate', 'bump_assist_kill_frac', 'bump_assist_players',
    'bump_assists_on_kill', 'bump_assists_on_snail_eat', 'bump_assists_on_queen',
] + [f'bump_assists_by_{role}' for role in BUMPER_ROLES]

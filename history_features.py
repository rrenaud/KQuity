"""Game-history features for the preferred win model (the "Nl90" set; 6 columns appended after the 54).

Per team, computed only from events strictly before the state and anchored at the previous event's
time (the state before event t never sees ts_t, which would leak when the next event happens):

  [54] uplost_ema90_b   upgrades destroyed BY blue (gold's losses), 90 s half-life EMA:
  [55] uplost_ema90_g   speed warrior 2, warrior 1, speed drone 1 (has_speed + has_wings of the victim,
                        read from the state before the kill); queens and plain drones count 0
  [56] since_kill_soldier_b  seconds since blue last killed a warrior (gold warrior died); 400 cap,
  [57] since_kill_soldier_g  clock + 30 if it never happened
  [58] since_kill_queen_b    seconds since blue last killed the gold queen (same encoding)
  [59] since_kill_queen_g

"Now" for the state before event t is the time of the previous kept event (rel_ts > 5), or 5.0 for the
first state. Only events with rel_ts > 5 update the tracker, like the materializer's rows.
Selected in state_seq/history_cv.py (5-fold CV over 200K quality-filtered games, arm Nl90); the
definitions match state_seq/history_gbm.py.
"""
import numpy as np

NUM_HISTORY_FEATURES = 6
HISTORY_NAMES = ['uplost_ema90_b', 'uplost_ema90_g', 'since_kill_soldier_b', 'since_kill_soldier_g',
                 'since_kill_queen_b', 'since_kill_queen_g']
HALF_LIFE = 90.0
SINCE_CAP = 400.0
SINCE_NEVER = 30.0
MIN_TS = 5.0
OP_PLAYER_KILL = 12  # event_codec.OP_PLAYER_KILL (not imported: event_codec imports this module)

# blue/gold swap of the 6 columns, relative to their own block (no sign flips)
SWAP_PERM = [1, 0, 3, 2, 5, 4]


class HistoryTracker:
    """Feed every event of one game in order: row() before update() for the same event."""

    __slots__ = ('now', 'ema', 'ema_t', 'last_soldier', 'last_queen')

    def __init__(self):
        self.now = MIN_TS
        self.ema = [0.0, 0.0]
        self.ema_t = [0.0, 0.0]
        self.last_soldier = [None, None]
        self.last_queen = [None, None]

    @staticmethod
    def _since(now, last):
        return min(now - last if last is not None else now + SINCE_NEVER, SINCE_CAP)

    def row(self):
        """The 6 features for the state before the next event (history so far)."""
        now = self.now
        ema = [self.ema[t] * 2.0 ** (-(now - self.ema_t[t]) / HALF_LIFE) if self.ema[t] else 0.0
               for t in (0, 1)]
        return [ema[0], ema[1],
                self._since(now, self.last_soldier[0]), self._since(now, self.last_soldier[1]),
                self._since(now, self.last_queen[0]), self._since(now, self.last_queen[1])]

    def update(self, rel_ts, opcode, payload, game_state):
        """Apply one codec event (rel_ts > 5) given the state before its mutation."""
        if opcode == OP_PLAYER_KILL:
            killer, killed = payload >> 4, payload & 0xF
            if killed <= 2:
                self.kill(rel_ts, killer % 2, True, False, False)
            else:
                w = game_state.teams[killed % 2].workers[(killed - 3) // 2]
                self.kill(rel_ts, killer % 2, False, w.has_wings, w.has_speed)
        self.now = rel_ts

    def kill(self, rel_ts, killer_team, queen, has_wings, has_speed):
        """Record a kill by killer_team (victim's upgrades from the state before the kill)."""
        t = killer_team
        if queen:
            self.last_queen[t] = rel_ts
            return
        if has_wings:
            self.last_soldier[t] = rel_ts
        weight = int(has_wings) + int(has_speed)
        if weight:
            self.ema[t] = self.ema[t] * 2.0 ** (-(rel_ts - self.ema_t[t]) / HALF_LIFE) + weight
            self.ema_t[t] = rel_ts

    def advance(self, rel_ts):
        """After any event (rel_ts > 5) that is not fed through update()."""
        self.now = rel_ts


def game_history(encoded: bytes):
    """(rel_ts array, (n, 6) float32) for every state the materializer can emit (rel_ts > 5)."""
    from event_codec import walk_game_events
    tr = HistoryTracker()
    ts, rows = [], []
    for rel_ts, opcode, payload, gs in walk_game_events(encoded):
        if rel_ts <= MIN_TS:
            continue
        ts.append(rel_ts)
        rows.append(tr.row())
        tr.update(rel_ts, opcode, payload, gs)
    return np.asarray(ts), np.asarray(rows, np.float32).reshape(-1, NUM_HISTORY_FEATURES)

//! Game-history columns of the 60-feature model (port of history_features.py).
//!
//! [54] uplost_ema90_b, [55] uplost_ema90_g: upgrades destroyed by blue / gold (victim's has_wings +
//! has_speed, from the state before the kill), 90 s half-life EMA; [56..58] since_kill_soldier_{b,g},
//! [58..60] since_kill_queen_{b,g}: seconds since the team last killed a warrior / the queen (400 cap,
//! clock + 30 if never).  "Now" is the previous event's time (5.0 before any): the state before event t
//! never sees ts_t.  Only events with rel_ts > 5 update the tracker.

use crate::codec::OP_PLAYER_KILL;
use crate::state::{State, HAS_SPEED, HAS_WINGS};

pub const NUM_HISTORY_FEATURES: usize = 6;
const HALF_LIFE: f64 = 90.0;
const SINCE_CAP: f64 = 400.0;
const SINCE_NEVER: f64 = 30.0;
const MIN_TS: f64 = 5.0;

#[derive(Clone, Copy)]
pub struct History {
    now: f64,
    ema: [f64; 2],
    ema_t: [f64; 2],
    last_soldier: [Option<f64>; 2],
    last_queen: [Option<f64>; 2],
}

impl Default for History {
    fn default() -> Self {
        History { now: MIN_TS, ema: [0.0; 2], ema_t: [0.0; 2], last_soldier: [None; 2], last_queen: [None; 2] }
    }
}

impl History {
    fn since(now: f64, last: Option<f64>) -> f64 {
        match last {
            Some(t) => now - t,
            None => now + SINCE_NEVER,
        }
        .min(SINCE_CAP)
    }

    /// The 6 columns for the state before the next event.
    pub fn row(&self) -> [f32; NUM_HISTORY_FEATURES] {
        let now = self.now;
        let ema = |t: usize| if self.ema[t] != 0.0 { self.ema[t] * 2f64.powf(-(now - self.ema_t[t]) / HALF_LIFE) } else { 0.0 };
        [
            ema(0) as f32,
            ema(1) as f32,
            Self::since(now, self.last_soldier[0]) as f32,
            Self::since(now, self.last_soldier[1]) as f32,
            Self::since(now, self.last_queen[0]) as f32,
            Self::since(now, self.last_queen[1]) as f32,
        ]
    }

    /// A kill by `killer_team`; the victim's upgrades are read before the kill is applied.
    pub fn kill(&mut self, rel_ts: f64, killer_team: usize, queen: bool, has_wings: bool, has_speed: bool) {
        let t = killer_team;
        if queen {
            self.last_queen[t] = Some(rel_ts);
            return;
        }
        if has_wings {
            self.last_soldier[t] = Some(rel_ts);
        }
        let weight = has_wings as i64 + has_speed as i64;
        if weight > 0 {
            self.ema[t] = self.ema[t] * 2f64.powf(-(rel_ts - self.ema_t[t]) / HALF_LIFE) + weight as f64;
            self.ema_t[t] = rel_ts;
        }
    }

    /// After every event with rel_ts > 5 (kills recorded first).
    pub fn advance(&mut self, rel_ts: f64) {
        self.now = rel_ts;
    }

    /// One codec event (rel_ts > 5), given the state before its mutation.
    pub fn update(&mut self, rel_ts: f64, op: u8, payload: u32, st: &State) {
        if op == OP_PLAYER_KILL {
            let (killer, killed) = ((payload >> 4) as usize, (payload & 0xF) as usize);
            if killed <= 2 {
                self.kill(rel_ts, killer % 2, true, false, false);
            } else if let Some(w) = st.w[killed % 2].get((killed - 3) / 2) {
                self.kill(rel_ts, killer % 2, false, w[HAS_WINGS], w[HAS_SPEED]);
            }
        }
        self.advance(rel_ts);
    }
}

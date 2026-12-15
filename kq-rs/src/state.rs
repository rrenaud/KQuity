//! Game state + the 52-feature vectorizer shared by every path
//! (CSV fast path, binary codec path, prediction export).
//!
//! Feature layout (52):
//!   [0:20]  Blue team: eggs, food_count, n_vanilla_warriors, n_speed_warriors,
//!           then 4 workers sorted by power, each [is_bot, has_food, has_speed, has_wings]
//!   [20:40] Gold team (same)
//!   [40:45] maiden control (+1 blue, -1 gold, 0 neutral)
//!   [45:49] map one-hot
//!   [49]    snail position, [50] snail velocity, [51] berries_available / 70
//!
//! Opt-in (`berry_difficulty`), 54 features: [52] blue, [53] gold difficulty-adjusted
//! berry count, 12 - sum of the weights of the team's empty holes
//! (fast_materialize.berry_difficulty_counts; weights in berry_difficulty_weights.json).
//!
//! Opt-in (`time_since`), 12 more features after those: seconds since each team's most
//! recent event of each `TimeSince` kind, blue kinds then gold kinds (fast_materialize
//! TIME_SINCE_KINDS). An event that has not happened yet counts from gamestart.

use anyhow::{anyhow, Result};
use std::sync::OnceLock;

pub const NUM_FEATURES: usize = 52;
pub const NUM_BERRY_DIFFICULTY_FEATURES: usize = 2;

/// Per-team event kinds for the opt-in time-since features. Most swing back and forth
/// between the teams (queen kills, warrior trades, gate flips, snail pushes).
pub mod time_since {
    /// this team's queen died
    pub const QUEEN_DEATH: usize = 0;
    /// this team lost a warrior
    pub const WARRIOR_DEATH: usize = 1;
    /// this team lost a drone (non-warrior worker)
    pub const DRONE_DEATH: usize = 2;
    /// a gate changed to this team's color
    pub const GATE_FLIP: usize = 3;
    /// a rider of this team started moving the snail (getOnSnail / snailEat)
    pub const SNAIL_PUSH: usize = 4;
    /// a berry went into this team's hive (deposit or kick-in)
    pub const BERRY: usize = 5;
    pub const N_KINDS: usize = 6;
}
pub const NUM_TIME_SINCE_FEATURES: usize = 2 * time_since::N_KINDS;
/// Opt-in gate age: seconds since each of the 5 gates last changed color (gamestart if never).
pub const NUM_GATE_AGE_FEATURES: usize = 5;

/// Which opt-in columns follow the 52 base features, in this order:
/// berry difficulty (2), then time-since (12).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FeatureSet {
    pub berry_difficulty: bool,
    pub time_since: bool,
    pub gate_age: bool,
}

impl FeatureSet {
    pub fn num_features(&self) -> usize {
        NUM_FEATURES
            + if self.berry_difficulty { NUM_BERRY_DIFFICULTY_FEATURES } else { 0 }
            + if self.time_since { NUM_TIME_SINCE_FEATURES } else { 0 }
            + if self.gate_age { NUM_GATE_AGE_FEATURES } else { 0 }
    }
    /// Column of the first gate-age feature (only meaningful with `gate_age`).
    pub fn gate_age_offset(&self) -> usize {
        self.time_since_offset() + if self.time_since { NUM_TIME_SINCE_FEATURES } else { 0 }
    }
    /// The feature set of a row width (all 8 combinations have distinct widths).
    pub fn from_width(nf: usize) -> Option<FeatureSet> {
        (0..8u8)
            .map(|b| FeatureSet { berry_difficulty: b & 1 != 0, time_since: b & 2 != 0, gate_age: b & 4 != 0 })
            .find(|fs| fs.num_features() == nf)
    }
    /// Column of the first time-since feature (only meaningful with `time_since`).
    pub fn time_since_offset(&self) -> usize {
        NUM_FEATURES + if self.berry_difficulty { NUM_BERRY_DIFFICULTY_FEATURES } else { 0 }
    }
}

/// Per-map (MAP_NAMES order) per-hole difficulty weights, embedded at build time.
pub fn berry_difficulty_weights() -> &'static [[f64; 12]; 4] {
    static W: OnceLock<[[f64; 12]; 4]> = OnceLock::new();
    W.get_or_init(|| {
        let v: serde_json::Value = serde_json::from_str(include_str!("../../berry_difficulty_weights.json"))
            .expect("berry_difficulty_weights.json");
        let mut out = [[0f64; 12]; 4];
        for (m, name) in crate::maps::MAP_NAMES.iter().enumerate() {
            let a = v[*name].as_array().expect("12 weights per map");
            assert_eq!(a.len(), 12, "{name}: need 12 weights");
            for (s, x) in a.iter().enumerate() {
                out[m][s] = x.as_f64().expect("weight");
            }
        }
        out
    })
}

/// Difficulty-adjusted berry counts [blue, gold]; same subtraction order as Python (f64).
#[inline]
pub fn berry_difficulty(food_dep: &[[bool; 12]; 2], map_idx: usize) -> [f64; 2] {
    let wts = &berry_difficulty_weights()[map_idx];
    let mut out = [12.0f64; 2];
    for team in 0..2 {
        for s in 0..12 {
            if !food_dep[team][s] {
                out[team] -= wts[s];
            }
        }
    }
    out
}
pub const VANILLA_SNAIL_PPS: f64 = 20.896215463;
pub const SPEED_SNAIL_PPS: f64 = 28.209890875;
pub const SCREEN_WIDTH: f64 = 1920.0;

pub const IS_BOT: usize = 0;
pub const HAS_FOOD: usize = 1;
pub const HAS_SPEED: usize = 2;
pub const HAS_WINGS: usize = 3;

/// Python list indexing semantics: negative indices wrap once, out of range errors.
/// This matters: queen PIDs 1/2 give worker index (pid-3)//2 == -1, which Python
/// silently maps to worker 3, and the reference outputs depend on that.
#[inline]
pub fn py_index(i: i64, len: usize) -> Result<usize> {
    let l = len as i64;
    let j = if i < 0 { i + l } else { i };
    if j < 0 || j >= l {
        Err(anyhow!("index {i} out of range for length {len}"))
    } else {
        Ok(j as usize)
    }
}

/// (team, worker index) for a position id, with Python's `%` / `//` semantics.
#[inline]
pub fn team_and_worker(pid: i64) -> Result<(usize, usize)> {
    let team = pid.rem_euclid(2) as usize;
    let widx = py_index((pid - 3).div_euclid(2), 4)?;
    Ok((team, widx))
}

#[inline]
pub fn snail_mult(gold_on_left: bool, team: usize) -> f64 {
    if gold_on_left {
        if team == 1 { -1.0 } else { 1.0 }
    } else if team == 1 {
        1.0
    } else {
        -1.0
    }
}

#[derive(Clone, Debug)]
pub struct State {
    /// w[team][worker] = [is_bot, has_food, has_speed, has_wings]; team 0=blue, 1=gold
    pub w: [[[bool; 4]; 4]; 2],
    pub eggs: [i64; 2],
    pub food_dep: [[bool; 12]; 2],
    pub food_count: [i64; 2],
    /// 0 neutral, 1 blue, -1 gold
    pub maidens: [i64; 5],
    pub berries_avail: i64,
    pub snail_x: f64,
    pub snail_vel: f64,
    pub snail_last_ts: f64,
    pub map_idx: usize,
    pub gold_on_left: bool,
    /// last_ts[team][time_since kind]: seconds since gamestart of the most recent such event
    pub last_ts: [[f64; time_since::N_KINDS]; 2],
    /// gate_ts[m]: seconds since gamestart when gate m last changed color
    pub gate_ts: [f64; 5],
}

impl State {
    pub fn new(map_idx: usize, gold_on_left: bool, total_berries: i64) -> Self {
        State {
            w: [[[false; 4]; 4]; 2],
            eggs: [2, 2],
            food_dep: [[false; 12]; 2],
            food_count: [0, 0],
            maidens: [0; 5],
            berries_avail: total_berries,
            snail_x: SCREEN_WIDTH / 2.0,
            snail_vel: 0.0,
            snail_last_ts: 0.0,
            map_idx,
            gold_on_left,
            last_ts: [[0.0; time_since::N_KINDS]; 2],
            gate_ts: [0.0; 5],
        }
    }

    #[inline]
    pub fn gold_sym(&self) -> f64 {
        if self.gold_on_left { 1.0 } else { -1.0 }
    }

    /// Record that a `kind` event happened for `team` at `rel_ts`.
    #[inline]
    pub fn mark(&mut self, team: usize, kind: usize, rel_ts: f64) {
        self.last_ts[team][kind] = rel_ts;
    }

    /// Mark berry `bi` deposited for `team` (index checked like a Python list of 12).
    #[inline]
    pub fn deposit(&mut self, team: usize, bi: i64, rel_ts: f64) -> Result<()> {
        let bi = py_index(bi, 12)?;
        self.mark(team, time_since::BERRY, rel_ts);
        if !self.food_dep[team][bi] {
            self.food_dep[team][bi] = true;
            self.food_count[team] += 1;
        }
        self.berries_avail -= 1;
        Ok(())
    }

    #[inline]
    pub fn start_snail(&mut self, sx: i64, rider_pid: i64, rel_ts: f64) -> Result<()> {
        let (team, widx) = team_and_worker(rider_pid)?;
        self.mark(team, time_since::SNAIL_PUSH, rel_ts);
        let base = if self.w[team][widx][HAS_SPEED] { SPEED_SNAIL_PPS } else { VANILLA_SNAIL_PPS };
        self.snail_x = sx as f64;
        self.snail_last_ts = rel_ts;
        self.snail_vel = base * snail_mult(self.gold_on_left, team);
        Ok(())
    }

    #[inline]
    pub fn stop_snail(&mut self, sx: i64, rel_ts: f64) {
        self.snail_x = sx as f64;
        self.snail_last_ts = rel_ts;
        self.snail_vel = 0.0;
    }

    /// Bless gate `m` to `color` (+1 blue, -1 gold); a color change marks GATE_FLIP.
    #[inline]
    pub fn bless(&mut self, m: usize, color: i64, rel_ts: f64) {
        if self.maidens[m] != color {
            self.mark(if color == 1 { 0 } else { 1 }, time_since::GATE_FLIP, rel_ts);
            self.gate_ts[m] = rel_ts;
        }
        self.maidens[m] = color;
    }

    #[inline]
    pub fn kill_queen(&mut self, team: usize, rel_ts: f64) {
        self.eggs[team] -= 1;
        self.mark(team, time_since::QUEEN_DEATH, rel_ts);
    }

    #[inline]
    pub fn kill_worker(&mut self, team: usize, widx: usize, rel_ts: f64) {
        let kind = if self.w[team][widx][HAS_WINGS] { time_since::WARRIOR_DEATH } else { time_since::DRONE_DEATH };
        self.mark(team, kind, rel_ts);
        let w = &mut self.w[team][widx];
        w[HAS_FOOD] = false;
        w[HAS_SPEED] = false;
        w[HAS_WINGS] = false;
    }

    /// Vectorize at `event_ts` (seconds since gamestart) into `out`, whose length
    /// is `fs.num_features()`.
    #[inline]
    pub fn vectorize(&self, event_ts: f64, fs: FeatureSet, out: &mut [f32]) {
        debug_assert_eq!(out.len(), fs.num_features());
        vectorize_parts(
            &self.w, &self.eggs, &self.food_count, &self.maidens, self.map_idx,
            self.snail_x, self.snail_vel, self.snail_last_ts, event_ts,
            self.berries_avail, self.gold_sym(), &mut out[..NUM_FEATURES],
        );
        if fs.berry_difficulty {
            let bd = berry_difficulty(&self.food_dep, self.map_idx);
            out[NUM_FEATURES] = bd[0] as f32;
            out[NUM_FEATURES + 1] = bd[1] as f32;
        }
        if fs.time_since {
            let o = fs.time_since_offset();
            for team in 0..2 {
                for k in 0..time_since::N_KINDS {
                    out[o + team * time_since::N_KINDS + k] = (event_ts - self.last_ts[team][k]) as f32;
                }
            }
        }
        if fs.gate_age {
            let o = fs.gate_age_offset();
            for m in 0..5 {
                out[o + m] = (event_ts - self.gate_ts[m]) as f32;
            }
        }
    }
}

#[inline]
fn vectorize_team(tw: &[[bool; 4]; 4], eggs: i64, fc: i64, out: &mut [f32]) {
    let power = |w: &[bool; 4]| -> f64 {
        (w[HAS_WINGS] as i64 as f64) + (w[HAS_SPEED] as i64 as f64) * 0.5 + (w[HAS_FOOD] as i64 as f64) * 0.25
    };
    // Python sorts (power, idx, list) tuples: ties broken by worker index.
    let mut order = [0usize, 1, 2, 3];
    order.sort_by(|&a, &b| power(&tw[a]).partial_cmp(&power(&tw[b])).unwrap().then(a.cmp(&b)));
    let (mut nv, mut ns) = (0i64, 0i64);
    for w in tw.iter() {
        if w[HAS_WINGS] {
            ns += w[HAS_SPEED] as i64;
            nv += (!w[HAS_SPEED]) as i64;
        }
    }
    out[0] = eggs as f32;
    out[1] = fc as f32;
    out[2] = nv as f32;
    out[3] = ns as f32;
    for (k, &i) in order.iter().enumerate() {
        for a in 0..4 {
            out[4 + k * 4 + a] = if tw[i][a] { 1.0 } else { 0.0 };
        }
    }
}

/// Free-function form so counterfactual exports can vectorize modified copies
/// without cloning a whole `State`. Arithmetic order matches `_vectorize_state`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn vectorize_parts(
    w: &[[[bool; 4]; 4]; 2],
    eggs: &[i64; 2],
    food_count: &[i64; 2],
    maidens: &[i64; 5],
    map_idx: usize,
    snail_x: f64,
    snail_vel: f64,
    snail_last_ts: f64,
    event_ts: f64,
    berries_avail: i64,
    gold_sym: f64,
    out: &mut [f32],
) {
    debug_assert_eq!(out.len(), NUM_FEATURES);
    vectorize_team(&w[0], eggs[0], food_count[0], &mut out[0..20]);
    vectorize_team(&w[1], eggs[1], food_count[1], &mut out[20..40]);
    for m in 0..5 {
        out[40 + m] = maidens[m] as f32;
    }
    for i in 0..4 {
        out[45 + i] = if i == map_idx { 1.0 } else { 0.0 };
    }
    let inferred_pos = snail_x + (event_ts - snail_last_ts) * snail_vel;
    out[49] = ((inferred_pos / SCREEN_WIDTH - 0.5) * gold_sym) as f32;
    out[50] = ((snail_vel / SPEED_SNAIL_PPS) * gold_sym) as f32;
    out[51] = (berries_avail as f64 / 70.0) as f32;
}

/// Blue/Gold perspective swap (symmetry.swap_teams) for a `fs` row, in place.
pub fn swap_teams_row(row: &mut [f32], fs: FeatureSet) {
    debug_assert_eq!(row.len(), fs.num_features());
    if fs.berry_difficulty {
        row.swap(NUM_FEATURES, NUM_FEATURES + 1);
    }
    if fs.time_since {
        let o = fs.time_since_offset();
        for k in 0..time_since::N_KINDS {
            row.swap(o + k, o + time_since::N_KINDS + k);
        }
    }
    for i in 0..20 {
        row.swap(i, i + 20);
    }
    for v in &mut row[40..45] {
        *v = -*v;
    }
    row[49] = -row[49];
    row[50] = -row[50];
}

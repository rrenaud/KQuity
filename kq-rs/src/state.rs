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

use anyhow::{anyhow, Result};
use std::sync::OnceLock;

pub const NUM_FEATURES: usize = 52;
pub const NUM_BERRY_DIFFICULTY_FEATURES: usize = 2;
pub const NUM_FEATURES_WITH_BERRY_DIFFICULTY: usize = NUM_FEATURES + NUM_BERRY_DIFFICULTY_FEATURES;
/// 54 + the 6 game-history columns of `history.rs` (the preferred CatBoost-60 model).
pub const NUM_FEATURES_WITH_HISTORY: usize = NUM_FEATURES_WITH_BERRY_DIFFICULTY + crate::history::NUM_HISTORY_FEATURES;

/// Feature width for a materialization with or without the berry difficulty (and history) columns.
pub fn num_features(berry_difficulty: bool, history: bool) -> usize {
    match (berry_difficulty, history) {
        (_, true) => NUM_FEATURES_WITH_HISTORY,
        (true, false) => NUM_FEATURES_WITH_BERRY_DIFFICULTY,
        (false, false) => NUM_FEATURES,
    }
}

static WEIGHTS_OVERRIDE: OnceLock<[[f64; 12]; 4]> = OnceLock::new();

/// Use these weights instead of the embedded generic ones (a model carries the weights its 54
/// features were trained with).  Process-wide, set once; a second, different set is an error.
pub fn set_berry_difficulty_weights(w: [[f64; 12]; 4]) {
    if let Err(w2) = WEIGHTS_OVERRIDE.set(w) {
        assert!(w2 == *WEIGHTS_OVERRIDE.get().unwrap(), "conflicting berry difficulty weights in one process");
    }
}

/// Parse {map_name: [12 weights]} (the format of berry_difficulty_weights.json).
pub fn parse_berry_weights(text: &str) -> Result<[[f64; 12]; 4]> {
    let v: serde_json::Value = serde_json::from_str(text)?;
    let mut out = [[0f64; 12]; 4];
    for (m, name) in crate::maps::MAP_NAMES.iter().enumerate() {
        let a = v[*name].as_array().ok_or_else(|| anyhow!("{name}: need 12 weights"))?;
        if a.len() != 12 {
            return Err(anyhow!("{name}: need 12 weights"));
        }
        for (s, x) in a.iter().enumerate() {
            out[m][s] = x.as_f64().ok_or_else(|| anyhow!("{name}: weight {s} is not a number"))?;
        }
    }
    Ok(out)
}

/// Per-map (MAP_NAMES order) per-hole difficulty weights: the override if one was set, else the
/// generic ones embedded at build time.
pub fn berry_difficulty_weights() -> &'static [[f64; 12]; 4] {
    if let Some(w) = WEIGHTS_OVERRIDE.get() {
        return w;
    }
    static W: OnceLock<[[f64; 12]; 4]> = OnceLock::new();
    W.get_or_init(|| parse_berry_weights(include_str!("../../berry_difficulty_weights.json")).expect("berry_difficulty_weights.json"))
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
    /// Berries on the map at game start (what a respawn resets `berries_avail` to).
    pub total_berries: i64,
    /// Game time the map ran out of berries; they respawn `famine_respawn_seconds` later.
    pub famine_t: Option<f64>,
    pub snail_x: f64,
    pub snail_vel: f64,
    pub snail_last_ts: f64,
    /// pid riding the snail, 0 if none (export only; not a feature)
    pub snail_rider: i64,
    pub map_idx: usize,
    pub gold_on_left: bool,
    /// Game version id (game_version.rs), 0 = unknown. Not a model feature (yet).
    pub version_id: u8,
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
            total_berries,
            famine_t: None,
            snail_x: SCREEN_WIDTH / 2.0,
            snail_vel: 0.0,
            snail_last_ts: 0.0,
            snail_rider: 0,
            map_idx,
            gold_on_left,
            version_id: 0,
        }
    }

    #[inline]
    pub fn gold_sym(&self) -> f64 {
        if self.gold_on_left { 1.0 } else { -1.0 }
    }

    /// Mark berry `bi` deposited for `team` (index checked like a Python list of 12).
    #[inline]
    pub fn deposit(&mut self, team: usize, bi: i64, ts: f64) -> Result<()> {
        let bi = py_index(bi, 12)?;
        if !self.food_dep[team][bi] {
            self.food_dep[team][bi] = true;
            self.food_count[team] += 1;
        }
        self.consume_berry(ts);
        Ok(())
    }

    /// A berry left the map (deposit, kick-in or gate use) at game time `ts`.
    #[inline]
    pub fn consume_berry(&mut self, ts: f64) {
        self.berries_avail -= 1;
        if self.berries_avail <= 0 && self.famine_t.is_none() {
            self.famine_t = Some(ts);
        }
    }

    /// Call before processing the event at game time `ts`: berries respawn after a famine.
    #[inline]
    pub fn respawn_berries_if_due(&mut self, ts: f64) {
        if let Some(t0) = self.famine_t {
            if ts >= t0 + crate::game_version::famine_respawn_seconds() {
                self.berries_avail = self.total_berries;
                self.famine_t = None;
            }
        }
    }

    #[inline]
    pub fn start_snail(&mut self, sx: i64, rider_pid: i64, rel_ts: f64) -> Result<()> {
        let (team, widx) = team_and_worker(rider_pid)?;
        let base = if self.w[team][widx][HAS_SPEED] { SPEED_SNAIL_PPS } else { VANILLA_SNAIL_PPS };
        self.snail_x = sx as f64;
        self.snail_last_ts = rel_ts;
        self.snail_vel = base * snail_mult(self.gold_on_left, team);
        self.snail_rider = rider_pid;
        Ok(())
    }

    #[inline]
    pub fn stop_snail(&mut self, sx: i64, rel_ts: f64) {
        self.snail_x = sx as f64;
        self.snail_last_ts = rel_ts;
        self.snail_vel = 0.0;
        self.snail_rider = 0;
    }

    #[inline]
    pub fn kill_worker(&mut self, team: usize, widx: usize) {
        let w = &mut self.w[team][widx];
        w[HAS_FOOD] = false;
        w[HAS_SPEED] = false;
        w[HAS_WINGS] = false;
    }

    /// Vectorize at `event_ts` (seconds since gamestart) into `out`: len 52, or 54
    /// with the berry difficulty columns appended (a longer `out` keeps its tail untouched).
    #[inline]
    pub fn vectorize(&self, event_ts: f64, out: &mut [f32]) {
        vectorize_parts(
            &self.w, &self.eggs, &self.food_count, &self.maidens, self.map_idx,
            self.snail_x, self.snail_vel, self.snail_last_ts, event_ts,
            self.berries_avail, self.gold_sym(), &mut out[..NUM_FEATURES],
        );
        if out.len() >= NUM_FEATURES_WITH_BERRY_DIFFICULTY {
            let bd = berry_difficulty(&self.food_dep, self.map_idx);
            out[NUM_FEATURES] = bd[0] as f32;
            out[NUM_FEATURES + 1] = bd[1] as f32;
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

/// Blue/Gold perspective swap (symmetry.swap_teams) for 52-, 54- or 60-feature rows, in place.
pub fn swap_teams_row(row: &mut [f32]) {
    if row.len() >= NUM_FEATURES_WITH_BERRY_DIFFICULTY {
        row.swap(NUM_FEATURES, NUM_FEATURES + 1);
    }
    if row.len() == NUM_FEATURES_WITH_HISTORY {
        for k in (NUM_FEATURES_WITH_BERRY_DIFFICULTY..NUM_FEATURES_WITH_HISTORY).step_by(2) {
            row.swap(k, k + 1);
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

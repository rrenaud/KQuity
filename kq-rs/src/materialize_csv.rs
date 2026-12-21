//! CSV events -> 52-feature matrix. Exact port of fast_materialize.fast_materialize.

use crate::events::{game_header, py_int, read_csv_games, split_vals, EType, RawEvent};
use crate::maps::{maps, MapInfo};
use crate::pyrand::PyRandom;
use crate::state::*;
use crate::ts::delta_seconds;
use crate::Materialized;
use anyhow::{anyhow, Result};

/// Apply one CSV event's mutation (identical across _process_game and _vectorize_game).
pub fn apply_csv_event(st: &mut State, info: &MapInfo, e: &RawEvent, rel_ts: f64) -> Result<()> {
    let need = |v: &Vec<&str>, i: usize| -> Result<i64> {
        py_int(v.get(i).ok_or_else(|| anyhow!("missing value {i}"))?)
    };
    let s = |v: &Vec<&str>, i: usize| -> Result<String> {
        Ok(v.get(i).ok_or_else(|| anyhow!("missing value {i}"))?.to_string())
    };
    match e.etype {
        EType::Spawn => {
            let v = split_vals(&e.values);
            let pid = need(&v, 0)?;
            let is_bot = s(&v, 1)? == "True";
            let (t, wi) = team_and_worker(pid)?;
            st.w[t][wi][IS_BOT] = is_bot;
        }
        EType::CarryFood => {
            let v = split_vals(&e.values);
            let (t, wi) = team_and_worker(need(&v, 0)?)?;
            st.w[t][wi][HAS_FOOD] = true;
        }
        EType::BerryDeposit => {
            let v = split_vals(&e.values);
            let (hx, hy, pid) = (need(&v, 0)?, need(&v, 1)?, need(&v, 2)?);
            let (t, wi) = team_and_worker(pid)?;
            st.w[t][wi][HAS_FOOD] = false;
            let bi = info.berry_index(hx, hy).ok_or_else(|| anyhow!("berry ({hx},{hy})"))?;
            st.deposit(t, bi as i64, rel_ts)?;
        }
        EType::BerryKickIn => {
            let v = split_vals(&e.values);
            let (hx, hy, pid) = (need(&v, 0)?, need(&v, 1)?, need(&v, 2)?);
            let own = s(&v, 3)? == "True";
            let mut t = pid.rem_euclid(2) as usize;
            if !own {
                t = 1 - t;
            }
            let bi = info.berry_index(hx, hy).ok_or_else(|| anyhow!("berry ({hx},{hy})"))?;
            st.deposit(t, bi as i64, rel_ts)?;
        }
        EType::BlessMaiden => {
            let v = split_vals(&e.values);
            let (mx, my) = (need(&v, 0)?, need(&v, 1)?);
            let color = if s(&v, 2)? == "Blue" { 1 } else { -1 };
            let (_, midx) = info.maiden(mx, my).ok_or_else(|| anyhow!("maiden ({mx},{my})"))?;
            st.maidens[midx] = color;
        }
        EType::UseMaiden => {
            let v = split_vals(&e.values);
            let mtype = s(&v, 2)?;
            let (t, wi) = team_and_worker(need(&v, 3)?)?;
            if mtype == "maiden_speed" {
                st.w[t][wi][HAS_SPEED] = true;
            } else {
                st.w[t][wi][HAS_WINGS] = true;
            }
            st.w[t][wi][HAS_FOOD] = false;
            st.consume_berry(rel_ts); // the carried berry is spent at the gate
        }
        EType::PlayerKill => {
            let v = split_vals(&e.values);
            let killed = need(&v, 3)?;
            let cat = s(&v, 4)?;
            let t = killed.rem_euclid(2) as usize;
            if cat == "Queen" {
                st.eggs[t] -= 1;
            } else {
                let wi = py_index((killed - 3).div_euclid(2), 4)?;
                st.kill_worker(t, wi);
            }
        }
        EType::GetOnSnail | EType::SnailEat => {
            let v = split_vals(&e.values);
            let (sx, rider) = (need(&v, 0)?, need(&v, 2)?);
            st.start_snail(sx, rider, rel_ts)?;
        }
        EType::GetOffSnail | EType::SnailEscape => {
            let v = split_vals(&e.values);
            st.stop_snail(need(&v, 0)?, rel_ts);
        }
        EType::GameStart | EType::MapStart | EType::Victory | EType::Other => {}
    }
    Ok(())
}

/// Sorted events + header for one game, or None when _process_game would skip it.
pub struct PreparedGame<'a> {
    pub events: Vec<&'a RawEvent>,
    pub gamestart_us: i64,
    pub info: &'static MapInfo,
    /// Game version id from mapstart (game_version.rs).
    pub version_id: u8,
}

impl PreparedGame<'_> {
    /// Fresh replay state with this game's version-dependent berry total.
    pub fn new_state(&self) -> State {
        let total = crate::game_version::total_berries(
            crate::maps::MAP_NAMES[self.info.map_idx], self.version_id, self.info.total_berries);
        let mut st = State::new(self.info.map_idx, self.info.gold_on_left, total);
        st.version_id = self.version_id;
        st
    }
}

pub fn prepare_game(raw: &[RawEvent]) -> Option<PreparedGame<'_>> {
    let mut events: Vec<&RawEvent> = raw.iter().collect();
    events.sort_by_key(|e| e.ts_us); // stable, like list.sort
    let (gs, map_name, gol, vid) = game_header(&events)?;
    let info = maps().by_name(&map_name, gol)?;
    Some(PreparedGame { events, gamestart_us: gs, info, version_id: vid })
}

/// Process one game (fast_materialize._process_game). Appends rows to `out`.
/// Returns Err if the Python version would raise (caller drops the game's rows).
fn process_game(
    raw: &[RawEvent],
    drop_prob: f64,
    rng: &mut PyRandom,
    feats: &mut Vec<f32>,
    labels: &mut Vec<i8>,
    tss: &mut Vec<f32>,
    nf: usize,
) -> Result<usize> {
    let Some(g) = prepare_game(raw) else { return Ok(0) };
    let last = g.events.last().unwrap();
    if last.etype != EType::Victory {
        return Ok(0);
    }
    let label: i8 = if split_vals(&last.values)[0] == "Blue" { 1 } else { 0 };
    let mut st = g.new_state();
    let no_drop = drop_prob == 0.0;
    let mut n = 0;
    let mut row = vec![0f32; nf];
    for e in &g.events {
        let rel_ts = delta_seconds(e.ts_us, g.gamestart_us);
        st.respawn_berries_if_due(rel_ts);
        if rel_ts > 5.0 && (no_drop || rng.random() > drop_prob) {
            st.vectorize(rel_ts, &mut row);
            feats.extend_from_slice(&row);
            labels.push(label);
            tss.push(rel_ts as f32);
            n += 1;
        }
        apply_csv_event(&mut st, g.info, e, rel_ts)?;
    }
    Ok(n)
}

/// fast_materialize(csv_glob, drop_state_probability, max_games, berry_difficulty) -> (X, y, game_ids, ts).
pub fn fast_materialize(pattern: &str, drop_prob: f64, max_games: Option<usize>, berry_difficulty: bool) -> Result<Materialized> {
    let grouped = read_csv_games(pattern, max_games)?;
    let mut m = Materialized { nf: num_features(berry_difficulty, false), ..Materialized::default() };
    let mut rng = PyRandom::new(42);
    for gid in &grouped.order {
        let raw = &grouped.games[gid];
        let (f0, l0, t0) = (m.features.len(), m.labels.len(), m.timestamps.len());
        match process_game(raw, drop_prob, &mut rng, &mut m.features, &mut m.labels, &mut m.timestamps, m.nf) {
            Ok(n) => m.game_ids.extend(std::iter::repeat_n(*gid, n)),
            Err(_) => {
                m.features.truncate(f0);
                m.labels.truncate(l0);
                m.timestamps.truncate(t0);
            }
        }
    }
    Ok(m)
}

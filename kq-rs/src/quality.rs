//! Game-quality features (69 per game). Port of
//! game_quality_classifier/game_quality_features.compute_quality_features,
//! including the slow path's event parsing rules (preprocess.parse_event):
//! malformed events are dropped individually, games are grouped by
//! *consecutive* game_id, and times are normalized to the first gamestart.

use crate::events::{for_each_row, py_int, SKIP_EVENTS};
use crate::maps::{map_index, maps, MaidenType};
use crate::ts::{delta_seconds, parse_iso_micros};
use anyhow::{anyhow, bail, Result};
use std::collections::HashMap;

pub const NUM_QUALITY_FEATURES: usize = 69;

pub fn feature_columns() -> Vec<String> {
    let mut c: Vec<String> = [
        "duration_seconds", "total_event_count", "bot_count",
        "vc_military", "vc_economic", "vc_snail",
        "map_day", "map_night", "map_dusk", "map_twilight",
        "total_kills", "queen_kills", "total_carry_food",
        "total_berry_deposits", "total_berry_kick_ins",
        "total_bless_maiden", "total_use_maiden",
        "total_get_on_snail", "total_snail_eat", "total_snail_escape", "total_get_off_snail",
        "gameplay_events",
        "gameplay_eps", "events_per_second", "kill_rate", "carry_rate",
        "bless_rate", "deposit_rate", "maiden_use_rate", "snail_rate", "snail_escape_rate",
        "get_off_snail_rate",
        "time_to_first_kill", "time_to_first_carry", "time_to_first_bless",
        "time_to_first_maiden_use", "time_to_first_snail", "time_to_first_snail_escape",
        "time_to_first_get_off_snail",
        "active_player_count", "workers_never_touched_objective",
        "max_player_event_share", "max_worker_first_objective",
        "best_gate_triple_window", "best_gate_triple_window_frac",
    ].iter().map(|s| s.to_string()).collect();
    c.extend((1..=10).map(|i| format!("first_event_cab_{i:02}")));
    c.push("first_maiden_use_team_1".into());
    c.push("first_maiden_use_team_2".into());
    c.extend((1..=8).map(|i| format!("first_maiden_use_pid_{i:02}")));
    for s in ["time_to_6_carry", "time_to_3_bless", "time_to_5_bless", "time_to_10_bless"] {
        c.push(s.into());
    }
    assert_eq!(c.len(), NUM_QUALITY_FEATURES);
    c
}

#[derive(Clone, Debug)]
enum Q {
    GameStart,
    MapStart { map: usize, gold_on_left: bool },
    Spawn { pid: i64, is_bot: bool },
    BerryDeposit { pid: i64 },
    BerryKickIn { pid: i64 },
    CarryFood { pid: i64 },
    SnailEat { rider: i64, eaten: i64 },
    SnailEscape { escaped: i64 },
    GetOnSnail { rider: i64 },
    GetOffSnail { pid: i64 },
    PlayerKill { killer: i64, killed: i64, queen: bool },
    BlessMaiden { x: i64, y: i64, blue: bool },
    UseMaiden { pid: i64 },
    Victory { cond: u8 }, // 0 military, 1 economic, 2 snail
}

/// preprocess.parse_event: Ok(None) = skipped type, Err = malformed (dropped with a warning in Python).
fn parse_event(etype: &str, values: &str) -> Result<Option<Q>> {
    if SKIP_EVENTS.contains(&etype) {
        return Ok(None);
    }
    const KNOWN: &[&str] = &[
        "berryDeposit", "berryKickIn", "carryFood", "snailEat", "snailEscape", "getOnSnail",
        "getOffSnail", "playerKill", "blessMaiden", "useMaiden", "spawn", "gamestart", "mapstart", "victory",
    ];
    if !KNOWN.contains(&etype) {
        bail!("Unknown event type: {etype}");
    }
    if !(values.starts_with('{') && values.ends_with('}')) || values.len() < 2 {
        bail!("bad payload");
    }
    let v: Vec<&str> = values[1..values.len() - 1].split(',').collect();
    let s = |i: usize| -> Result<&str> { v.get(i).copied().ok_or_else(|| anyhow!("index {i}")) };
    let n = |i: usize| -> Result<i64> { py_int(s(i)?) };
    Ok(Some(match etype {
        "gamestart" | "mapstart" => {
            let map = map_index(s(0)?).ok_or_else(|| anyhow!("bad map"))?;
            let gold_on_left = s(1)? == "True";
            s(4)?; // game_version must exist
            if etype == "gamestart" { Q::GameStart } else { Q::MapStart { map, gold_on_left } }
        }
        "spawn" => Q::Spawn { pid: n(0)?, is_bot: s(1)? == "True" },
        "berryDeposit" => {
            n(0)?;
            n(1)?;
            Q::BerryDeposit { pid: n(2)? }
        }
        "berryKickIn" => {
            n(0)?;
            n(1)?;
            let pid = n(2)?;
            s(3)?;
            Q::BerryKickIn { pid }
        }
        "carryFood" => Q::CarryFood { pid: n(0)? },
        "snailEat" => {
            n(0)?;
            Q::SnailEat { rider: n(2)?, eaten: n(3)? }
        }
        "snailEscape" => {
            n(0)?;
            Q::SnailEscape { escaped: n(2)? }
        }
        "getOnSnail" => {
            n(0)?;
            Q::GetOnSnail { rider: n(2)? }
        }
        "getOffSnail" => {
            n(0)?;
            Q::GetOffSnail { pid: n(3)? }
        }
        "playerKill" => {
            n(0)?;
            n(1)?;
            let (killer, killed) = (n(2)?, n(3)?);
            let queen = match s(4)? {
                "Queen" => true,
                "Soldier" | "Worker" => false,
                _ => bail!("bad category"),
            };
            Q::PlayerKill { killer, killed, queen }
        }
        "blessMaiden" => Q::BlessMaiden { x: n(0)?, y: n(1)?, blue: s(2)? == "Blue" },
        "useMaiden" => {
            n(0)?;
            n(1)?;
            MaidenType::parse(s(2)?).ok_or_else(|| anyhow!("bad maiden type"))?;
            Q::UseMaiden { pid: n(3)? }
        }
        "victory" => {
            s(0)?;
            let cond = match s(1)? {
                "military" => 0,
                "economic" => 1,
                "snail" => 2,
                _ => bail!("bad victory condition"),
            };
            Q::Victory { cond }
        }
        _ => unreachable!(),
    }))
}

/// Minimum time window covering blesses at 3 different maidens (one team).
/// `times` holds per-maiden timestamp lists in first-insertion order.
fn best_gate_triple_window(times: &[(usize, Vec<f64>)]) -> f64 {
    let mut best = f64::INFINITY;
    let idx: Vec<usize> = (0..times.len()).filter(|&i| !times[i].1.is_empty()).collect();
    if idx.len() < 3 {
        return best;
    }
    for a in 0..idx.len() {
        for b in a + 1..idx.len() {
            for c in b + 1..idx.len() {
                let lists = [&times[idx[a]].1, &times[idx[b]].1, &times[idx[c]].1];
                let mut p = [0usize; 3];
                loop {
                    let t = [lists[0][p[0]], lists[1][p[1]], lists[2][p[2]]];
                    let mx = t[0].max(t[1]).max(t[2]);
                    let mn = t[0].min(t[1]).min(t[2]);
                    if mx - mn < best {
                        best = mx - mn;
                    }
                    let mi = (0..3).find(|&i| t[i] == mn).unwrap(); // first index of min
                    p[mi] += 1;
                    if p[mi] >= lists[mi].len() {
                        break;
                    }
                }
            }
        }
    }
    best
}

fn push_gate(v: &mut Vec<(usize, Vec<f64>)>, m: usize, t: f64) {
    match v.iter_mut().find(|(k, _)| *k == m) {
        Some((_, l)) => l.push(t),
        None => v.push((m, vec![t])),
    }
}

/// Features for one game's (time-normalized, sorted) events, or None if the game
/// lacks gamestart/victory or has non-positive duration.
fn game_features(events: &[(f64, Q)]) -> Option<[f64; NUM_QUALITY_FEATURES]> {
    let mut has_gs = false;
    let mut map_start: Option<(usize, bool)> = None;
    let mut victory: Option<(f64, u8)> = None;
    for (t, e) in events {
        match e {
            Q::GameStart => has_gs = true,
            Q::MapStart { map, gold_on_left } if map_start.is_none() => map_start = Some((*map, *gold_on_left)),
            Q::Victory { cond } => victory = Some((*t, *cond)),
            _ => {}
        }
    }
    let (duration, vc) = victory?;
    if !has_gs || duration <= 0.0 {
        return None;
    }
    let map_info = map_start.map(|(m, g)| maps().get(m, g));

    let mut bot_pids: Vec<i64> = Vec::new();
    let (mut kills, mut qkills, mut carry, mut deposit, mut kick, mut bless, mut usem) = (0, 0, 0, 0, 0, 0, 0);
    let (mut on_snail, mut eat, mut escape, mut off_snail, mut gameplay) = (0, 0, 0, 0, 0);
    let (mut f_kill, mut f_carry, mut f_bless, mut f_use, mut f_snail, mut f_escape, mut f_off) =
        (None, None, None, None, None, None, None);
    let mut player_counts: HashMap<i64, i64> = HashMap::new();
    let mut active: Vec<i64> = Vec::new();
    let mut worker_first_obj: HashMap<i64, f64> = HashMap::new();
    let mut first_by_pid: HashMap<i64, f64> = HashMap::new();
    let mut first_use_team: [Option<f64>; 2] = [None, None];
    let mut first_use_pid: HashMap<i64, f64> = HashMap::new();
    let mut carry_ts: Vec<f64> = Vec::new();
    let mut bless_ts: Vec<f64> = Vec::new();
    let mut gates: [Vec<(usize, Vec<f64>)>; 2] = [Vec::new(), Vec::new()]; // [blue, gold]

    let add_active = |a: &mut Vec<i64>, p: i64| {
        if !a.contains(&p) {
            a.push(p)
        }
    };
    let worker = |p: i64| (3..=10).contains(&p);

    for (t, e) in events {
        let t = *t;
        let mut pids: [Option<i64>; 2] = [None, None];
        let mut is_gameplay = true;
        match *e {
            Q::Spawn { pid, is_bot } => {
                if is_bot && !bot_pids.contains(&pid) {
                    bot_pids.push(pid);
                }
                is_gameplay = false;
            }
            Q::PlayerKill { killer, killed, queen } => {
                kills += 1;
                qkills += queen as i64;
                f_kill.get_or_insert(t);
                add_active(&mut active, killer);
                add_active(&mut active, killed);
                *player_counts.entry(killer).or_default() += 1;
                pids = [Some(killer), Some(killed)];
            }
            Q::CarryFood { pid } => {
                carry += 1;
                carry_ts.push(t);
                f_carry.get_or_insert(t);
                add_active(&mut active, pid);
                *player_counts.entry(pid).or_default() += 1;
                if worker(pid) {
                    worker_first_obj.entry(pid).or_insert(t);
                }
                pids[0] = Some(pid);
            }
            Q::BerryDeposit { pid } => {
                deposit += 1;
                add_active(&mut active, pid);
                *player_counts.entry(pid).or_default() += 1;
                pids[0] = Some(pid);
            }
            Q::BerryKickIn { pid } => {
                kick += 1;
                add_active(&mut active, pid);
                *player_counts.entry(pid).or_default() += 1;
                pids[0] = Some(pid);
            }
            Q::BlessMaiden { x, y, blue } => {
                bless += 1;
                bless_ts.push(t);
                f_bless.get_or_insert(t);
                if let Some(info) = map_info {
                    if let Some((_, m)) = info.maiden(x, y) {
                        push_gate(&mut gates[if blue { 0 } else { 1 }], m, t);
                    }
                }
            }
            Q::UseMaiden { pid } => {
                usem += 1;
                f_use.get_or_insert(t);
                add_active(&mut active, pid);
                *player_counts.entry(pid).or_default() += 1;
                first_use_team[pid.rem_euclid(2) as usize].get_or_insert(t);
                first_use_pid.entry(pid).or_insert(t);
                pids[0] = Some(pid);
            }
            Q::GetOnSnail { rider } => {
                on_snail += 1;
                f_snail.get_or_insert(t);
                add_active(&mut active, rider);
                *player_counts.entry(rider).or_default() += 1;
                if worker(rider) {
                    worker_first_obj.entry(rider).or_insert(t);
                }
                pids[0] = Some(rider);
            }
            Q::SnailEat { rider, eaten } => {
                eat += 1;
                add_active(&mut active, rider);
                *player_counts.entry(rider).or_default() += 1;
                pids = [Some(rider), Some(eaten)];
            }
            Q::GetOffSnail { pid } => {
                off_snail += 1;
                f_off.get_or_insert(t);
                add_active(&mut active, pid);
                *player_counts.entry(pid).or_default() += 1;
                pids[0] = Some(pid);
            }
            Q::SnailEscape { escaped } => {
                escape += 1;
                f_escape.get_or_insert(t);
                add_active(&mut active, escaped);
                *player_counts.entry(escaped).or_default() += 1;
                pids[0] = Some(escaped);
            }
            Q::GameStart | Q::MapStart { .. } | Q::Victory { .. } => is_gameplay = false,
        }
        if is_gameplay {
            gameplay += 1;
            for p in pids.into_iter().flatten() {
                first_by_pid.entry(p).or_insert(t);
            }
        }
    }

    let d = duration;
    let total_events = events.len() as f64;
    let total_player: i64 = player_counts.values().sum();
    let max_share = if total_player > 0 {
        *player_counts.values().max().unwrap() as f64 / total_player as f64
    } else {
        1.0
    };
    let obj: Vec<Option<f64>> = (3..=10).map(|p| worker_first_obj.get(&p).copied()).collect();
    let never = obj.iter().filter(|o| o.is_none()).count() as f64;
    let max_obj = obj.iter().flatten().copied().fold(None, |a: Option<f64>, x| Some(a.map_or(x, |a| a.max(x)))).unwrap_or(d);
    let mut best = best_gate_triple_window(&gates[0]).min(best_gate_triple_window(&gates[1]));
    if best == f64::INFINITY {
        best = 9999.0;
    }
    let or_d = |o: Option<f64>| o.unwrap_or(d);
    let mut team_use = [or_d(first_use_team[0]), or_d(first_use_team[1])];
    team_use.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut pid_use: Vec<f64> = (3..=10).map(|p| first_use_pid.get(&p).copied().unwrap_or(d)).collect();
    pid_use.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut cab: Vec<f64> = (1..=10).map(|p| first_by_pid.get(&p).copied().unwrap_or(d)).collect();
    cab.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let nth = |v: &Vec<f64>, n: usize| if v.len() >= n { v[n - 1] } else { d };
    let map_oh = |i: usize| match map_start { Some((m, _)) if m == i => 1.0, _ => 0.0 };
    // FEATURE_COLUMNS order: map one-hot columns are day, night, dusk, twilight (== MAP_NAMES order)
    let g = gameplay as f64;
    let mut f: Vec<f64> = vec![
        d, total_events, bot_pids.len() as f64,
        (vc == 0) as i64 as f64, (vc == 1) as i64 as f64, (vc == 2) as i64 as f64,
        map_oh(0), map_oh(1), map_oh(2), map_oh(3),
        kills as f64, qkills as f64, carry as f64, deposit as f64, kick as f64,
        bless as f64, usem as f64, on_snail as f64, eat as f64, escape as f64, off_snail as f64, g,
        g / d, total_events / d, kills as f64 / d, carry as f64 / d, bless as f64 / d,
        deposit as f64 / d, usem as f64 / d, on_snail as f64 / d, escape as f64 / d, off_snail as f64 / d,
        or_d(f_kill), or_d(f_carry), or_d(f_bless), or_d(f_use), or_d(f_snail), or_d(f_escape), or_d(f_off),
        active.len() as f64, never, max_share, max_obj,
        best, if best < 9999.0 { best / d } else { 9999.0 },
    ];
    f.extend(cab);
    f.extend(team_use);
    f.extend(pid_use);
    f.push(nth(&carry_ts, 6));
    f.push(nth(&bless_ts, 3));
    f.push(nth(&bless_ts, 5));
    f.push(nth(&bless_ts, 10));
    Some(f.try_into().expect("69 features"))
}

pub struct QualityFeatures {
    pub game_ids: Vec<i64>,
    /// row-major [n x 69]
    pub features: Vec<f64>,
    pub games_streamed: usize,
}

/// compute_quality_features(csv_glob).
pub fn compute_quality_features(pattern: &str) -> Result<QualityFeatures> {
    let mut out = QualityFeatures { game_ids: Vec::new(), features: Vec::new(), games_streamed: 0 };
    let mut cur: Option<i64> = None;
    let mut buf: Vec<(i64, Q)> = Vec::new();
    let flush = |gid: i64, buf: &mut Vec<(i64, Q)>, out: &mut QualityFeatures| {
        out.games_streamed += 1;
        buf.sort_by_key(|(t, _)| *t); // stable, like list.sort
        let Some(start) = buf.iter().find(|(_, e)| matches!(e, Q::GameStart)).map(|(t, _)| *t) else {
            // Python raises GameValidationError here (aborting the whole run); we skip the game.
            eprintln!("warning: game {gid} has no gamestart; skipped");
            buf.clear();
            return;
        };
        let evs: Vec<(f64, Q)> = buf.drain(..).map(|(t, e)| (delta_seconds(t, start), e)).collect();
        if let Some(f) = game_features(&evs) {
            out.game_ids.push(gid);
            out.features.extend_from_slice(&f);
        }
    };
    for_each_row(pattern, |ts, et, vals, gid| {
        let ev = match parse_event(et, vals) {
            Ok(Some(e)) => e,
            Ok(None) => return Ok(true),
            Err(_) => return Ok(true),
        };
        let Ok(t) = parse_iso_micros(ts) else { return Ok(true) };
        if cur != Some(gid) && !buf.is_empty() {
            flush(cur.unwrap(), &mut buf, &mut out);
        }
        buf.push((t, ev));
        cur = Some(gid);
        Ok(true)
    })?;
    if !buf.is_empty() {
        flush(cur.unwrap(), &mut buf, &mut out);
    }
    Ok(out)
}

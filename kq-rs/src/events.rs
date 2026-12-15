//! Raw CSV event loading. Mirrors fast_materialize / event_codec._read_csv_games:
//! skip SKIP_EVENTS, group rows by game_id (first-seen order), keep the raw
//! values string so each consumer parses it with its own (Python-matching) rules.

use crate::ts::parse_iso_micros;
use anyhow::{Context, Result};
use flate2::read::MultiGzDecoder;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EType {
    GameStart,
    MapStart,
    Spawn,
    CarryFood,
    BerryDeposit,
    BerryKickIn,
    BlessMaiden,
    UseMaiden,
    GetOnSnail,
    SnailEat,
    GetOffSnail,
    SnailEscape,
    PlayerKill,
    Victory,
    /// Position-only events (normally skipped): read only for the opt-in position features,
    /// never vectorized and never applied to the game state.
    Glance,
    ReserveMaiden,
    /// Not skipped, but not understood by the materializer (still emits a row in the CSV path).
    Other,
}

pub const SKIP_EVENTS: &[&str] = &[
    "gameend", "playernames", "reserveMaiden", "unreserveMaiden", "cabinetOnline",
    "cabinetOffline", "bracket", "tstart", "tournamentValidation", "checkIfTournamentRunning",
    "glance", "enteredGameScreen", "signInPlayer", "signOutPlayer",
];

impl EType {
    pub fn parse(s: &str) -> Option<EType> {
        Some(match s {
            "gamestart" => EType::GameStart,
            "mapstart" => EType::MapStart,
            "spawn" => EType::Spawn,
            "carryFood" => EType::CarryFood,
            "berryDeposit" => EType::BerryDeposit,
            "berryKickIn" => EType::BerryKickIn,
            "blessMaiden" => EType::BlessMaiden,
            "useMaiden" => EType::UseMaiden,
            "getOnSnail" => EType::GetOnSnail,
            "snailEat" => EType::SnailEat,
            "getOffSnail" => EType::GetOffSnail,
            "snailEscape" => EType::SnailEscape,
            "playerKill" => EType::PlayerKill,
            "victory" => EType::Victory,
            _ if SKIP_EVENTS.contains(&s) => return None,
            _ => EType::Other,
        })
    }

    /// `parse`, but keeping the position-only events (glance, reserveMaiden).
    pub fn parse_with_positions(s: &str) -> Option<EType> {
        match s {
            "glance" => Some(EType::Glance),
            "reserveMaiden" => Some(EType::ReserveMaiden),
            _ => EType::parse(s),
        }
    }

    pub fn is_position_only(self) -> bool {
        matches!(self, EType::Glance | EType::ReserveMaiden)
    }
}

#[derive(Clone, Debug)]
pub struct RawEvent {
    pub ts_us: i64,
    pub etype: EType,
    /// The raw `{a,b,c}` payload string.
    pub values: Box<str>,
}

/// `values_str[1:-1].split(',')` with Python slicing semantics.
#[inline]
pub fn split_vals(v: &str) -> Vec<&str> {
    let inner = if v.len() >= 2 { &v[1..v.len() - 1] } else { "" };
    inner.split(',').collect()
}

/// Python `int(s)`.
#[inline]
pub fn py_int(s: &str) -> Result<i64> {
    let t = s.trim();
    t.parse::<i64>().with_context(|| format!("invalid int literal: {s:?}"))
}

/// Sorted file list for a glob pattern (like `sorted(glob.glob(p))`).
pub fn glob_sorted(pattern: &str) -> Result<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = glob::glob(pattern)?.filter_map(|p| p.ok()).collect();
    v.sort();
    Ok(v)
}

pub fn open_maybe_gz(path: &Path) -> Result<Box<dyn Read + Send>> {
    let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let r = BufReader::with_capacity(1 << 20, f);
    if path.extension().map(|e| e == "gz").unwrap_or(false) {
        Ok(Box::new(MultiGzDecoder::new(r)))
    } else {
        Ok(Box::new(r))
    }
}

/// One CSV row: (timestamp string, event_type, values, game_id). Calls `f` per row
/// for all files matching `pattern`, in sorted file order. `f` returns false to stop.
pub fn for_each_row(
    pattern: &str,
    mut f: impl FnMut(&str, &str, &str, i64) -> Result<bool>,
) -> Result<()> {
    for path in glob_sorted(pattern)? {
        let mut rdr = csv::ReaderBuilder::new()
            .has_headers(true)
            .flexible(true)
            .from_reader(open_maybe_gz(&path)?);
        let mut rec = csv::StringRecord::new();
        while rdr.read_record(&mut rec)? {
            let gid = py_int(&rec[4])?;
            if !f(&rec[1], &rec[2], &rec[3], gid)? {
                return Ok(());
            }
        }
    }
    Ok(())
}

pub struct GroupedGames {
    pub order: Vec<i64>,
    pub games: HashMap<i64, Vec<RawEvent>>,
}

/// Read and group games (fast_materialize phase 1 / event_codec._read_csv_games).
/// `max_games` reproduces fast_materialize's early stop. `positions` also keeps the
/// position-only events (they never start a game, so the game order is unchanged).
pub fn read_csv_games(pattern: &str, max_games: Option<usize>, positions: bool) -> Result<GroupedGames> {
    let mut games: HashMap<i64, Vec<RawEvent>> = HashMap::new();
    let mut order = Vec::new();
    for_each_row(pattern, |ts, et, vals, gid| {
        let parsed = if positions { EType::parse_with_positions(et) } else { EType::parse(et) };
        let Some(etype) = parsed else { return Ok(true) };
        if etype.is_position_only() && !games.contains_key(&gid) {
            return Ok(true);
        }
        if let std::collections::hash_map::Entry::Vacant(e) = games.entry(gid) {
            if let Some(m) = max_games {
                if order.len() >= m {
                    return Ok(false);
                }
            }
            e.insert(Vec::new());
            order.push(gid);
        }
        let ts_us = parse_iso_micros(ts)?;
        games.get_mut(&gid).unwrap().push(RawEvent { ts_us, etype, values: vals.into() });
        Ok(true)
    })?;
    Ok(GroupedGames { order, games })
}

/// Read only the listed game ids (export_predictions.load_games_from_partitions).
pub fn read_csv_games_filtered(
    pattern: &str,
    wanted: &std::collections::HashSet<i64>,
) -> Result<GroupedGames> {
    let mut games: HashMap<i64, Vec<RawEvent>> = HashMap::new();
    let mut order = Vec::new();
    for path in glob_sorted(pattern)? {
        let p = path.to_string_lossy().to_string();
        for_each_row(&p, |ts, et, vals, gid| {
            if !wanted.contains(&gid) {
                return Ok(true);
            }
            let Some(etype) = EType::parse(et) else { return Ok(true) };
            if let std::collections::hash_map::Entry::Vacant(e) = games.entry(gid) {
                e.insert(Vec::new());
                order.push(gid);
            }
            let ts_us = parse_iso_micros(ts)?;
            games.get_mut(&gid).unwrap().push(RawEvent { ts_us, etype, values: vals.into() });
            Ok(true)
        })?;
        if order.len() == wanted.len() {
            break;
        }
    }
    Ok(GroupedGames { order, games })
}

/// Gamestart timestamp and (map, gold_on_left) from the first gamestart/mapstart,
/// after sorting. Shared prelude of _process_game, encode_game, _vectorize_game.
pub fn game_header(events: &[&RawEvent]) -> Option<(i64, String, bool)> {
    let mut gs = None;
    let mut map: Option<(String, bool)> = None;
    for e in events {
        if e.etype == EType::GameStart && gs.is_none() {
            gs = Some(e.ts_us);
        }
        if e.etype == EType::MapStart && map.is_none() {
            let v = split_vals(&e.values);
            map = Some((v[0].to_string(), v.get(1).map(|s| *s == "True").unwrap_or(false)));
        }
    }
    let (m, gol) = map?;
    Some((gs?, m, gol))
}

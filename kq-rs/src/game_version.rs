//! Game version ids packed into bits 3-7 of the per-game header byte.
//! Twin of `game_version.py`; both read `game_versions.json` (append-only table).
//!
//! Header: bit 0 gold_on_left, bits 1-2 map_idx, bits 3-7 version id (0 = unknown/legacy).

use serde_json::Value;
use std::sync::OnceLock;

pub const MAX_VERSION_ID: u8 = 31;
pub const UNKNOWN_VERSION: u8 = 0;

type Key = Vec<u64>;

struct Table {
    famine_respawn_s: f64,
    versions: Vec<String>,
    /// (numeric key, id), ascending by key.
    keys: Vec<(Key, u8)>,
    /// map name -> [(min_version key, total)] in file order.
    rules: Vec<(String, Vec<(Key, i64)>)>,
}

fn table() -> &'static Table {
    static T: OnceLock<Table> = OnceLock::new();
    T.get_or_init(|| {
        let v: Value = serde_json::from_str(include_str!("../../game_versions.json")).expect("game_versions.json");
        let versions: Vec<String> =
            v["versions"].as_array().expect("versions").iter().map(|s| s.as_str().unwrap().to_string()).collect();
        assert!(versions.len() <= MAX_VERSION_ID as usize, "game_versions.json: more versions than header bits");
        let mut keys: Vec<(Key, u8)> =
            versions.iter().enumerate().map(|(i, s)| (key(s).expect("version key"), (i + 1) as u8)).collect();
        keys.sort();
        let mut rules = Vec::new();
        for (map, arr) in v["total_berries"].as_object().expect("total_berries") {
            if let Some(arr) = arr.as_array() {
                let r = arr
                    .iter()
                    .map(|r| (key(r["min_version"].as_str().unwrap()).expect("min_version"), r["total"].as_i64().unwrap()))
                    .collect();
                rules.push((map.clone(), r));
            }
        }
        let famine_respawn_s = v["famine_respawn_seconds"].as_f64().expect("famine_respawn_seconds");
        Table { famine_respawn_s, versions, keys, rules }
    })
}

/// Numeric sort key of a normalized version ("21.0.4" -> [21, 0, 4]); None if not dotted numbers.
fn key(s: &str) -> Option<Key> {
    s.split('.')
        .map(|p| if !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()) { p.parse().ok() } else { None })
        .collect()
}

/// '"17.28 (BETA)"' -> '17.28'; junk passes through (same as game_version.normalize_version).
pub fn normalize_version(raw: &str) -> &str {
    let s = raw.trim().trim_matches('"').trim();
    match s.strip_suffix("(BETA)") {
        Some(t) => t.trim(),
        None => s,
    }
}

/// Id for a raw version string: exact match, else the greatest listed version <= it, else 0.
pub fn version_id(raw: &str) -> u8 {
    let Some(k) = key(normalize_version(raw)) else { return UNKNOWN_VERSION };
    let mut vid = UNKNOWN_VERSION;
    for (kk, i) in &table().keys {
        if *kk <= k {
            vid = *i;
        } else {
            break;
        }
    }
    vid
}

pub fn version_name(vid: u8) -> Option<&'static str> {
    let t = table();
    (vid >= 1).then(|| t.versions.get(vid as usize - 1)).flatten().map(|s| s.as_str())
}

/// Berries on the map at game start for this version, else `default` (map_structure_info.json).
pub fn total_berries(map_name: &str, vid: u8, default: i64) -> i64 {
    let mut total = default;
    if let Some(name) = version_name(vid) {
        let k = key(name).expect("version key");
        if let Some((_, rules)) = table().rules.iter().find(|(m, _)| m == map_name) {
            for (min, t) in rules {
                if k >= *min {
                    total = *t;
                }
            }
        }
    }
    total
}

/// Seconds after the map runs out of berries until they all respawn.
pub fn famine_respawn_seconds() -> f64 {
    table().famine_respawn_s
}

pub fn pack_header(map_idx: usize, gold_on_left: bool, vid: u8) -> u8 {
    debug_assert!(map_idx < 4 && vid <= MAX_VERSION_ID);
    (vid << 3) | ((map_idx as u8) << 1) | gold_on_left as u8
}

/// (map_idx, gold_on_left, version id)
pub fn unpack_header(h: u8) -> (usize, bool, u8) {
    (((h >> 1) & 3) as usize, h & 1 == 1, h >> 3)
}

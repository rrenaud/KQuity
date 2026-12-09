//! Map structure tables (berry holes, maidens), built from map_structure_info.json.
//! Mirrors `fast_materialize._build_map_lookups` and `map_structure.MapStructureInfos`.

use serde::Deserialize;
use std::collections::BTreeMap;
use std::sync::OnceLock;

pub const SCREEN_WIDTH: f64 = 1920.0;
pub const SCREEN_WIDTH_I: i64 = 1920;
pub const MAP_NAMES: [&str; 4] = ["map_day", "map_night", "map_dusk", "map_twilight"];

#[derive(Deserialize)]
struct RawInfo {
    left_berries: Vec<[i64; 2]>,
    right_berries: Vec<[i64; 2]>,
    maiden_info: Vec<(String, i64, i64)>,
    snail_track_width: f64,
    total_berries: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaidenType {
    Speed,
    Wings,
}

impl MaidenType {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "maiden_speed" => Some(MaidenType::Speed),
            "maiden_wings" => Some(MaidenType::Wings),
            _ => None,
        }
    }
}

/// One (map, orientation) configuration.
pub struct MapInfo {
    pub map_idx: usize,
    pub gold_on_left: bool,
    /// (x, y) -> berry index 0..11 (both sides share indices 0..11).
    berries: Vec<((i64, i64), usize)>,
    /// (x, y) -> (type, maiden index 0..4)
    maidens: Vec<((i64, i64), (MaidenType, usize))>,
    /// maiden index -> type (orientation-independent)
    pub maiden_types: Vec<MaidenType>,
    pub total_berries: i64,
    pub snail_track_width: f64,
}

impl MapInfo {
    #[inline]
    pub fn berry_index(&self, x: i64, y: i64) -> Option<usize> {
        self.berries.iter().find(|(k, _)| *k == (x, y)).map(|(_, v)| *v)
    }
    #[inline]
    pub fn maiden(&self, x: i64, y: i64) -> Option<(MaidenType, usize)> {
        self.maidens.iter().find(|(k, _)| *k == (x, y)).map(|(_, v)| *v)
    }
}

pub struct Maps {
    /// Indexed by map_idx * 2 + gold_on_left
    infos: Vec<MapInfo>,
}

impl Maps {
    pub fn get(&self, map_idx: usize, gold_on_left: bool) -> &MapInfo {
        &self.infos[map_idx * 2 + gold_on_left as usize]
    }
    pub fn by_name(&self, name: &str, gold_on_left: bool) -> Option<&MapInfo> {
        map_index(name).map(|i| self.get(i, gold_on_left))
    }
}

pub fn map_index(name: &str) -> Option<usize> {
    MAP_NAMES.iter().position(|n| *n == name)
}

static MAP_JSON: &str = include_str!("../../map_structure_info.json");

pub fn maps() -> &'static Maps {
    static MAPS: OnceLock<Maps> = OnceLock::new();
    MAPS.get_or_init(|| {
        let raw: BTreeMap<String, RawInfo> =
            serde_json::from_str(MAP_JSON).expect("map_structure_info.json parses");
        let mut infos: Vec<Option<MapInfo>> = (0..8).map(|_| None).collect();
        for (name, info) in raw.iter() {
            let map_idx = map_index(name).expect("known map name");
            let maiden_types: Vec<MaidenType> = info
                .maiden_info
                .iter()
                .map(|(t, _, _)| MaidenType::parse(t).expect("maiden type"))
                .collect();
            for gold_on_left in [false, true] {
                // gold_on_left=True: left=gold, right=blue; False: swapped. Indices are
                // per-side 0..11 either way, and coordinates are disjoint, so a single
                // table works for both orientations (exactly as in fast_materialize).
                let mut berries = Vec::new();
                let (first, second) = if gold_on_left {
                    (&info.left_berries, &info.right_berries)
                } else {
                    (&info.right_berries, &info.left_berries)
                };
                for (i, c) in first.iter().enumerate() {
                    berries.push(((c[0], c[1]), i));
                }
                for (i, c) in second.iter().enumerate() {
                    // later insert wins in a Python dict; coords are disjoint in practice
                    if let Some(e) = berries.iter_mut().find(|(k, _)| *k == (c[0], c[1])) {
                        e.1 = i;
                    } else {
                        berries.push(((c[0], c[1]), i));
                    }
                }
                let maidens = info
                    .maiden_info
                    .iter()
                    .enumerate()
                    .map(|(idx, (t, x, y))| {
                        let x = if gold_on_left { *x } else { SCREEN_WIDTH_I - *x };
                        ((x, *y), (MaidenType::parse(t).unwrap(), idx))
                    })
                    .collect();
                infos[map_idx * 2 + gold_on_left as usize] = Some(MapInfo {
                    map_idx,
                    gold_on_left,
                    berries,
                    maidens,
                    maiden_types: maiden_types.clone(),
                    total_berries: info.total_berries,
                    snail_track_width: info.snail_track_width,
                });
            }
        }
        Maps { infos: infos.into_iter().map(|i| i.expect("all 4 maps present")).collect() }
    })
}

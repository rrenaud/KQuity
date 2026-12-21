//! Prediction export with counterfactuals. Port of export_predictions.py
//! (_vectorize_game, _compute_counterfactuals, egg/berry/snail grids, _predict_and_assemble).

use crate::events::{py_int, split_vals, EType, RawEvent};
use crate::history::History;
use crate::winmodel::WinModel;
use crate::materialize_csv::{apply_csv_event, prepare_game};
use crate::state::*;
use crate::ts::delta_seconds;
use anyhow::Result;
use serde_json::{json, Map, Value};

const SNAIL_CHUNKS: usize = 12;
const SNAIL_LEFT_PX: f64 = 60.0;
const SNAIL_RIGHT_PX: f64 = 1860.0;
const SNAIL_TRACK_PX: f64 = SNAIL_RIGHT_PX - SNAIL_LEFT_PX;

/// The 35 canonical worker formations [n_drone, n_speed_drone, n_warrior, n_speed_warrior], sorted by
/// empirical win rate ascending (worker_state_values.json; same stable order as export_predictions).
fn formations() -> &'static Vec<[i64; 4]> {
    static F: std::sync::OnceLock<Vec<[i64; 4]>> = std::sync::OnceLock::new();
    F.get_or_init(|| {
        let v: Value = serde_json::from_str(include_str!("../../worker_state_values.json")).expect("worker_state_values.json");
        let states = v["states"].as_array().expect("states");
        let key = ["win_prob", "empirical_win_prob", "avg_win_prob"].into_iter().find(|k| v.get(*k).is_some()).expect("win_prob");
        let probs: Vec<f64> = v[key].as_array().expect("win_prob").iter().map(|x| x.as_f64().unwrap()).collect();
        let mut idx: Vec<usize> = (0..states.len()).collect();
        idx.sort_by(|&a, &b| probs[a].partial_cmp(&probs[b]).unwrap());
        assert_eq!(idx.len(), FORMATION_COUNT);
        idx.into_iter()
            .map(|i| ["n_drone", "n_speed_drone", "n_warrior", "n_speed_warrior"].map(|k| states[i][k].as_i64().unwrap()))
            .collect()
    })
}

/// Per-piece forms (has_food, has_speed, has_wings), as export_predictions.PIECE_FORMS.
const PIECE_FORMS: [(bool, bool, bool); 6] = [
    (false, false, false),
    (true, false, false),
    (false, true, false),
    (false, false, true),
    (false, true, true),
    (true, true, false),
];
const FORMATION_COUNT: usize = 35;

/// Python round(x, n) for display values.
fn pyround(x: f64, n: usize) -> f64 {
    format!("{x:.n$}").parse().unwrap()
}

fn snail_px_to_index(px: f64) -> i64 {
    let frac = (px - SNAIL_LEFT_PX) / SNAIL_TRACK_PX;
    let idx = (frac * SNAIL_CHUNKS as f64) as i64; // int() truncates toward zero
    idx.clamp(0, SNAIL_CHUNKS as i64 - 1)
}

#[derive(Clone, Copy)]
struct Snap<'a> {
    st: &'a State,
    rel_ts: f64,
    /// appended to every vector: nothing (52 features), the two difficulty-adjusted berry counts of
    /// the *current* state (54), then the 6 game-history columns (60; what-ifs keep the actual history)
    extra: &'a [f32],
}

impl Snap<'_> {
    #[allow(clippy::too_many_arguments)]
    fn vec(&self, w: &[[[bool; 4]; 4]; 2], eggs: &[i64; 2], fc: &[i64; 2], ms: &[i64; 5], sx: f64, vel: f64, last: f64, ba: i64, out: &mut Vec<f32>) {
        let mut row = [0f32; NUM_FEATURES];
        vectorize_parts(w, eggs, fc, ms, self.st.map_idx, sx, vel, last, self.rel_ts, ba, self.st.gold_sym(), &mut row);
        out.extend_from_slice(&row);
        out.extend_from_slice(self.extra);
    }
    /// Counterfactual with the common snail/berries arguments.
    fn vz(&self, w: &[[[bool; 4]; 4]; 2], eggs: &[i64; 2], fc: &[i64; 2], ms: &[i64; 5], sx: f64, out: &mut Vec<f32>) {
        let s = self.st;
        self.vec(w, eggs, fc, ms, sx, s.snail_vel, s.snail_last_ts, s.berries_avail, out);
    }
}

/// _compute_counterfactuals: names in Python order; vectors appended to `out`.
fn counterfactuals(sn: Snap, out: &mut Vec<f32>) -> Vec<String> {
    let s = sn.st;
    let mut names = Vec::new();
    for (team, name) in [(0usize, "bqk"), (1, "gqk")] {
        if s.eggs[team] > 0 {
            let mut ce = s.eggs;
            ce[team] -= 1;
            sn.vz(&s.w, &ce, &s.food_count, &s.maidens, s.snail_x, out);
            names.push(name.to_string());
        }
    }
    for (team, p) in [(0usize, "b"), (1, "g")] {
        for (speed, suf) in [(true, "swd"), (false, "vwd")] {
            if let Some(wi) = (0..4).find(|&wi| s.w[team][wi][HAS_WINGS] && s.w[team][wi][HAS_SPEED] == speed) {
                let mut cw = s.w;
                cw[team][wi][HAS_FOOD] = false;
                cw[team][wi][HAS_SPEED] = false;
                cw[team][wi][HAS_WINGS] = false;
                sn.vz(&cw, &s.eggs, &s.food_count, &s.maidens, s.snail_x, out);
                names.push(format!("{p}{suf}"));
            }
        }
    }
    for (team, p) in [(0usize, "b"), (1, "g")] {
        type Formation = (&'static str, fn(&[bool; 4]) -> bool, usize);
        let forms: [Formation; 3] = [
            ("sdw", |w| w[HAS_SPEED] && !w[HAS_WINGS], HAS_WINGS),
            ("dw", |w| !w[HAS_SPEED] && !w[HAS_WINGS], HAS_WINGS),
            ("ws", |w| w[HAS_WINGS] && !w[HAS_SPEED], HAS_SPEED),
        ];
        for (suf, pred, gain) in forms {
            if let Some(wi) = (0..4).find(|&wi| pred(&s.w[team][wi])) {
                let mut cw = s.w;
                cw[team][wi][gain] = true;
                cw[team][wi][HAS_FOOD] = false;
                // the berry is spent at the gate
                sn.vec(&cw, &s.eggs, &s.food_count, &s.maidens, s.snail_x, s.snail_vel, s.snail_last_ts, (s.berries_avail - 1).max(0), out);
                names.push(format!("{p}{suf}"));
            }
        }
    }
    let gs = s.gold_sym();
    let sb = (s.snail_x + 50.0 * gs).clamp(0.0, SCREEN_WIDTH);
    sn.vz(&s.w, &s.eggs, &s.food_count, &s.maidens, sb, out);
    names.push("sb".into());
    let sg = (s.snail_x - 50.0 * gs).clamp(0.0, SCREEN_WIDTH);
    sn.vz(&s.w, &s.eggs, &s.food_count, &s.maidens, sg, out);
    names.push("sg".into());
    for (target, p) in [(1i64, "mb"), (-1, "mg")] {
        for m in 0..5 {
            if s.maidens[m] != target {
                let mut cms = s.maidens;
                cms[m] = target;
                sn.vz(&s.w, &s.eggs, &s.food_count, &cms, s.snail_x, out);
                names.push(format!("{p}{m}"));
            }
        }
    }
    names
}

#[derive(Clone, Copy)]
enum Cr {
    Terminal(f64),
    Rows(usize, usize),
}

struct Point {
    t: f64,
    base: usize,
    norm_snail_pos: f64,
    eggs: [i64; 2],
    cf: Vec<(String, usize)>,
    eg: usize,
    /// berry what-if per team ("bb"/"gb"): exact terminal P(blue wins), or the range of rows [start, start+n)
    cr: Vec<(&'static str, Cr)>,
    sp: usize,
    st: Option<usize>,
    /// (snail pixel x now, velocity, rider pid)
    snail: (f64, f64, i64),
    fp: usize,
    fi: [usize; 2],
    pw: [[i64; 4]; 2],
    pf: usize,
}

/// Replays one game and returns its prediction entries, or None (no states / invalid game).
pub fn export_game(raw: &[RawEvent], model: &WinModel, with_cf: bool) -> Result<Option<(Vec<Value>, bool)>> {
    let Some(g) = prepare_game(raw) else { return Ok(None) };
    let mut st = g.new_state();
    let nf = model.num_features()?;
    let berry = model.berry_difficulty()?;
    let with_hist = model.history()?;
    let mut hist = History::default();
    let mut x: Vec<f32> = Vec::new();
    let mut pts: Vec<Point> = Vec::new();
    for e in &g.events {
        let rel_ts = delta_seconds(e.ts_us, g.gamestart_us);
        st.respawn_berries_if_due(rel_ts);
        if rel_ts > 5.0 {
            let base = x.len() / nf;
            let mut row = vec![0f32; nf];
            st.vectorize(rel_ts, &mut row);
            let h = hist.row();
            if with_hist {
                row[NUM_FEATURES_WITH_BERRY_DIFFICULTY..].copy_from_slice(&h);
            }
            x.extend_from_slice(&row);
            let inferred = st.snail_x + (rel_ts - st.snail_last_ts) * st.snail_vel;
            let mut p = Point {
                t: rel_ts, base, norm_snail_pos: (inferred / SCREEN_WIDTH - 0.5) * st.gold_sym(),
                eggs: st.eggs, cf: vec![], eg: 0, cr: vec![], sp: 0, st: None,
                snail: (inferred, st.snail_vel, st.snail_rider), fp: 0, fi: [0, 0], pw: [[0; 4]; 2], pf: 0,
            };
            if with_cf {
                let adjusted = berry_difficulty(&st.food_dep, st.map_idx);
                let tail = |b: [f64; 2]| -> Vec<f32> {
                    let mut v = if berry { vec![b[0] as f32, b[1] as f32] } else { vec![] };
                    if with_hist {
                        v.extend_from_slice(&h);
                    }
                    v
                };
                let ex = tail(adjusted);
                let sn = Snap { st: &st, rel_ts, extra: &ex };
                let start = x.len() / nf;
                let names = counterfactuals(sn, &mut x);
                p.cf = names.into_iter().enumerate().map(|(i, n)| (n, start + i)).collect();
                p.eg = x.len() / nf;
                for be in 0..3 {
                    for ge in 0..3 {
                        sn.vz(&st.w, &[be, ge], &st.food_count, &st.maidens, st.snail_x, &mut x);
                    }
                }
                // A next berry can fill any currently empty hole; with 11 filled, victory is exact.
                // The 52-feature models cannot tell holes apart, so one successor is enough.
                for (team, name) in [(0usize, "bb"), (1, "gb")] {
                    let open: Vec<usize> = (0..12).filter(|&i| !st.food_dep[team][i]).collect();
                    match open.len() {
                        0 => {}
                        1 => p.cr.push((name, Cr::Terminal(if team == 0 { 1.0 } else { 0.0 }))),
                        _ => {
                            let start = x.len() / nf;
                            let mut cfc = st.food_count;
                            cfc[team] += 1;
                            let slots = if berry { &open[..] } else { &open[..1] };
                            for &slot in slots {
                                let mut hyp = st.food_dep;
                                hyp[team][slot] = true;
                                let hb = berry_difficulty(&hyp, st.map_idx);
                                let hex = tail(hb);
                                let hs = Snap { extra: &hex, ..sn };
                                hs.vec(&st.w, &st.eggs, &cfc, &st.maidens, st.snail_x, st.snail_vel, st.snail_last_ts, (st.berries_avail - 1).max(0), &mut x);
                            }
                            p.cr.push((name, Cr::Rows(start, slots.len())));
                        }
                    }
                }
                p.sp = x.len() / nf;
                for i in 0..SNAIL_CHUNKS {
                    let px = SNAIL_LEFT_PX + (i as f64 + 0.5) / SNAIL_CHUNKS as f64 * SNAIL_TRACK_PX;
                    let actual = if st.gold_sym() > 0.0 { px } else { SCREEN_WIDTH - px };
                    sn.vec(&st.w, &st.eggs, &st.food_count, &st.maidens, actual, st.snail_vel, rel_ts, st.berries_avail, &mut x);
                }
                if st.snail_vel != 0.0 {
                    p.st = Some(x.len() / nf);
                    sn.vec(&st.w, &st.eggs, &st.food_count, &st.maidens, st.snail_x, -st.snail_vel, st.snail_last_ts, st.berries_avail, &mut x);
                }
                // formation grid: 35 formations x 2 teams, current index per team
                let (mut fi, forms) = ([0usize; 2], formations());
                for team in 0..2 {
                    let cnt = |wing: bool, speed: bool| (0..4).filter(|&i| st.w[team][i][HAS_WINGS] == wing && st.w[team][i][HAS_SPEED] == speed).count() as i64;
                    let cur = [cnt(false, false), cnt(false, true), cnt(true, false), cnt(true, true)];
                    if let Some(k) = forms.iter().position(|f| *f == cur) {
                        fi[team] = k;
                    }
                }
                p.fi = fi;
                p.fp = x.len() / nf;
                for team in 0..2 {
                    for f in forms.iter() {
                        let mut cw = st.w;
                        let mut wi = 0;
                        // speed warriors, then warriors, then speed drones, then drones
                        for (n, speed, wings) in [(f[3], true, true), (f[2], false, true), (f[1], true, false), (f[0], false, false)] {
                            for _ in 0..n {
                                cw[team][wi][HAS_SPEED] = speed;
                                cw[team][wi][HAS_WINGS] = wings;
                                wi += 1;
                            }
                        }
                        sn.vz(&cw, &st.eggs, &st.food_count, &st.maidens, st.snail_x, &mut x);
                    }
                }
                // piece grid: one worker at a time set to each form
                p.pf = x.len() / nf;
                for team in 0..2 {
                    for widx in 0..4 {
                        let [_, food, speed, wings] = st.w[team][widx];
                        p.pw[team][widx] = speed as i64 + 2 * wings as i64 + 4 * food as i64;
                        for (f_food, f_speed, f_wings) in PIECE_FORMS {
                            let mut cw = st.w;
                            cw[team][widx][HAS_FOOD] = f_food;
                            cw[team][widx][HAS_SPEED] = f_speed;
                            cw[team][widx][HAS_WINGS] = f_wings;
                            sn.vz(&cw, &st.eggs, &st.food_count, &st.maidens, st.snail_x, &mut x);
                        }
                    }
                }
            }
            pts.push(p);
            if with_hist {
                if e.etype == EType::PlayerKill {
                    let v = split_vals(&e.values);
                    let field = |i: usize| -> Result<i64> { py_int(v.get(i).copied().unwrap_or("")) };
                    let (killer, killed) = (field(2)?.rem_euclid(2) as usize, field(3)?);
                    if v.get(4).copied() == Some("Queen") {
                        hist.kill(rel_ts, killer, true, false, false);
                    } else {
                        let w = st.w[killed.rem_euclid(2) as usize][((killed - 3).div_euclid(2)).clamp(0, 3) as usize];
                        hist.kill(rel_ts, killer, false, w[HAS_WINGS], w[HAS_SPEED]);
                    }
                }
                hist.advance(rel_ts);
            }
        }
        apply_csv_event(&mut st, g.info, e, rel_ts)?;
    }
    if pts.is_empty() {
        return Ok(None);
    }
    let preds = model.predict(&x, nf)?;
    let r4 = |v: f64| json!(pyround(v, 4));
    let mut out = Vec::with_capacity(pts.len());
    for p in &pts {
        let base = preds[p.base];
        let mut m = Map::new();
        m.insert("t".into(), json!(pyround(p.t, 2)));
        m.insert("p".into(), r4(base));
        m.insert("sx".into(), json!(pyround(p.snail.0, 1)));
        if p.snail.1 != 0.0 {
            m.insert("sv".into(), json!(pyround(p.snail.1, 2)));
        }
        if p.snail.2 != 0 {
            m.insert("sr".into(), json!(p.snail.2));
        }
        if with_cf {
            let mut c = Map::new();
            for (name, idx) in &p.cf {
                let d = preds[*idx] - base;
                if d.abs() >= 0.001 {
                    c.insert(name.clone(), r4(d));
                }
            }
            if !c.is_empty() {
                m.insert("c".into(), Value::Object(c));
            }
            m.insert("eg".into(), Value::Array((0..9).map(|i| r4(preds[p.eg + i])).collect()));
            m.insert("ee".into(), json!(p.eggs));
            if !p.cr.is_empty() {
                let mut cr = Map::new();
                for (name, kind) in &p.cr {
                    let vals: Vec<f64> = match *kind {
                        Cr::Terminal(v) => vec![v],
                        Cr::Rows(start, n) => preds[start..start + n].to_vec(),
                    };
                    let deltas: Vec<f64> = vals.iter().map(|v| v - base).collect();
                    let lo = deltas.iter().cloned().fold(f64::INFINITY, f64::min);
                    let hi = deltas.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    cr.insert((*name).into(), json!([pyround(lo, 4), pyround(hi, 4)]));
                }
                m.insert("cr".into(), Value::Object(cr));
            }
            m.insert("sp".into(), Value::Array((0..SNAIL_CHUNKS).map(|i| r4(preds[p.sp + i])).collect()));
            let gs = st.gold_sym();
            let mut px = (p.norm_snail_pos / gs + 0.5) * SCREEN_WIDTH;
            if gs < 0.0 {
                px = SCREEN_WIDTH - px;
            }
            m.insert("sc".into(), json!(snail_px_to_index(px)));
            if let Some(i) = p.st {
                m.insert("st".into(), r4(preds[i]));
            }
            m.insert("fp".into(), Value::Array((0..FORMATION_COUNT * 2).map(|i| r4(preds[p.fp + i])).collect()));
            m.insert("fi".into(), json!(p.fi));
            m.insert("pw".into(), json!(p.pw));
            let pf: Vec<Vec<Vec<Value>>> = (0..2)
                .map(|t| (0..4).map(|wk| (0..PIECE_FORMS.len()).map(|f| r4(preds[p.pf + (t * 4 + wk) * PIECE_FORMS.len() + f])).collect()).collect())
                .collect();
            m.insert("pf".into(), json!(pf));
        }
        out.push(Value::Object(m));
    }
    Ok(Some((out, st.gold_on_left)))
}

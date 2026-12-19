//! Prediction export with counterfactuals. Port of export_predictions.py
//! (_vectorize_game, _compute_counterfactuals, egg/berry/snail grids, _predict_and_assemble).

use crate::events::RawEvent;
use crate::lgb::Booster;
use crate::materialize_csv::{apply_csv_event, prepare_game};
use crate::state::*;
use crate::ts::delta_seconds;
use anyhow::Result;
use serde_json::{json, Map, Value};

const SNAIL_CHUNKS: usize = 12;
const SNAIL_LEFT_PX: f64 = 60.0;
const SNAIL_RIGHT_PX: f64 = 1860.0;
const SNAIL_TRACK_PX: f64 = SNAIL_RIGHT_PX - SNAIL_LEFT_PX;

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
}

impl Snap<'_> {
    #[allow(clippy::too_many_arguments)]
    fn vec(&self, w: &[[[bool; 4]; 4]; 2], eggs: &[i64; 2], fc: &[i64; 2], ms: &[i64; 5], sx: f64, vel: f64, last: f64, ba: i64, out: &mut Vec<f32>) {
        let mut row = [0f32; NUM_FEATURES];
        vectorize_parts(w, eggs, fc, ms, self.st.map_idx, sx, vel, last, self.rel_ts, ba, self.st.gold_sym(), &mut row);
        out.extend_from_slice(&row);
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
    for (team, name) in [(0usize, "bb"), (1, "gb")] {
        let mut cfc = s.food_count;
        cfc[team] += 1;
        sn.vec(&s.w, &s.eggs, &cfc, &s.maidens, s.snail_x, s.snail_vel, s.snail_last_ts, s.berries_avail - 1, out);
        names.push(name.to_string());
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

struct Point {
    t: f64,
    base: usize,
    norm_snail_pos: f64,
    eggs: [i64; 2],
    food: [i64; 2],
    cf: Vec<(String, usize)>,
    eg: usize,
    bg: Vec<Option<usize>>,
    sp: usize,
    st: Option<usize>,
}

/// Replays one game and returns its prediction entries, or None (no states / invalid game).
pub fn export_game(raw: &[RawEvent], model: &Booster, with_cf: bool) -> Result<Option<(Vec<Value>, bool)>> {
    let Some(g) = prepare_game(raw) else { return Ok(None) };
    let mut st = g.new_state();
    let mut x: Vec<f32> = Vec::new();
    let mut pts: Vec<Point> = Vec::new();
    for e in &g.events {
        let rel_ts = delta_seconds(e.ts_us, g.gamestart_us);
        st.respawn_berries_if_due(rel_ts);
        if rel_ts > 5.0 {
            let base = x.len() / NUM_FEATURES;
            let mut row = [0f32; NUM_FEATURES];
            st.vectorize(rel_ts, &mut row);
            x.extend_from_slice(&row);
            let inferred = st.snail_x + (rel_ts - st.snail_last_ts) * st.snail_vel;
            let mut p = Point {
                t: rel_ts, base, norm_snail_pos: (inferred / SCREEN_WIDTH - 0.5) * st.gold_sym(),
                eggs: st.eggs, food: st.food_count, cf: vec![], eg: 0, bg: vec![], sp: 0, st: None,
            };
            if with_cf {
                let sn = Snap { st: &st, rel_ts };
                let start = x.len() / NUM_FEATURES;
                let names = counterfactuals(sn, &mut x);
                p.cf = names.into_iter().enumerate().map(|(i, n)| (n, start + i)).collect();
                p.eg = x.len() / NUM_FEATURES;
                for be in 0..3 {
                    for ge in 0..3 {
                        sn.vz(&st.w, &[be, ge], &st.food_count, &st.maidens, st.snail_x, &mut x);
                    }
                }
                for bd in 0..5i64 {
                    for gd in 0..5i64 {
                        let cfc = [(st.food_count[0] + bd).min(12), (st.food_count[1] + gd).min(12)];
                        if cfc[0] >= 12 || cfc[1] >= 12 {
                            p.bg.push(None);
                            continue;
                        }
                        let delta = (cfc[0] - st.food_count[0]) + (cfc[1] - st.food_count[1]);
                        let cba = (st.berries_avail - delta).max(0);
                        p.bg.push(Some(x.len() / NUM_FEATURES));
                        sn.vec(&st.w, &st.eggs, &cfc, &st.maidens, st.snail_x, st.snail_vel, st.snail_last_ts, cba, &mut x);
                    }
                }
                p.sp = x.len() / NUM_FEATURES;
                for i in 0..SNAIL_CHUNKS {
                    let px = SNAIL_LEFT_PX + (i as f64 + 0.5) / SNAIL_CHUNKS as f64 * SNAIL_TRACK_PX;
                    let actual = if st.gold_sym() > 0.0 { px } else { SCREEN_WIDTH - px };
                    sn.vec(&st.w, &st.eggs, &st.food_count, &st.maidens, actual, st.snail_vel, rel_ts, st.berries_avail, &mut x);
                }
                if st.snail_vel != 0.0 {
                    p.st = Some(x.len() / NUM_FEATURES);
                    sn.vec(&st.w, &st.eggs, &st.food_count, &st.maidens, st.snail_x, -st.snail_vel, st.snail_last_ts, st.berries_avail, &mut x);
                }
            }
            pts.push(p);
        }
        apply_csv_event(&mut st, g.info, e, rel_ts)?;
    }
    if pts.is_empty() {
        return Ok(None);
    }
    let preds = model.predict(&x, NUM_FEATURES)?;
    let r4 = |v: f64| json!(pyround(v, 4));
    let mut out = Vec::with_capacity(pts.len());
    for p in &pts {
        let base = preds[p.base];
        let mut m = Map::new();
        m.insert("t".into(), json!(pyround(p.t, 2)));
        m.insert("p".into(), r4(base));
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
            m.insert("bg".into(), Value::Array(p.bg.iter().map(|o| o.map_or(Value::Null, |i| r4(preds[i]))).collect()));
            m.insert("bc".into(), json!(p.food));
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
        }
        out.push(Value::Object(m));
    }
    Ok(Some((out, st.gold_on_left)))
}

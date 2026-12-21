//! CatBoost oblivious-tree evaluator (no CatBoost library needed).
//!
//! Reads the compact `*.kq.json` written by `catboost_to_kq.py` (trees, scale/bias, and the berry
//! difficulty weights the 54 features need).  A tree of depth d tests `x[f_k] > border_k` at level
//! k; the leaf index has bit k set when the test passes.  Prediction is
//! `sigmoid(scale * sum(leaf) + bias)`, summed in tree order in f64 like CatBoost's own evaluator
//! (results agree to ~1e-16; the Python reference is `catboost_to_kq.evaluate_kq_json`).

use anyhow::{bail, Context, Result};
use rayon::prelude::*;

pub struct CatBoost {
    pub num_features: usize,
    scale: f64,
    bias: f64,
    /// per tree: offset into `splits` / `leaves`, and depth
    tree_split_off: Vec<usize>,
    tree_leaf_off: Vec<usize>,
    split_feat: Vec<u16>,
    split_border: Vec<f32>,
    leaves: Vec<f64>,
    /// per-map (MAP_NAMES order) berry difficulty weights, present for 54-feature models
    pub berry_weights: Option<[[f64; 12]; 4]>,
    pub source_sha256: String,
}

impl CatBoost {
    pub fn from_file(path: &str) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
        let v: serde_json::Value = serde_json::from_str(&text).with_context(|| format!("parsing {path}"))?;
        if v["format"] != "kq-catboost-1" {
            bail!("{path}: not a kq-catboost-1 model (convert a .cbm with catboost_to_kq.py)");
        }
        let nf = v["num_features"].as_u64().context("num_features")? as usize;
        let mut m = CatBoost {
            num_features: nf,
            scale: v["scale"].as_f64().context("scale")?,
            bias: v["bias"].as_f64().context("bias")?,
            tree_split_off: vec![0],
            tree_leaf_off: vec![0],
            split_feat: vec![],
            split_border: vec![],
            leaves: vec![],
            berry_weights: None,
            source_sha256: v["source_sha256"].as_str().unwrap_or("").to_string(),
        };
        for t in v["trees"].as_array().context("trees")? {
            let f = t["f"].as_array().context("f")?;
            let b = t["b"].as_array().context("b")?;
            let lv = t["v"].as_array().context("v")?;
            if f.len() != b.len() || lv.len() != 1usize << f.len() {
                bail!("{path}: malformed tree");
            }
            for (fi, bi) in f.iter().zip(b) {
                let fi = fi.as_u64().context("feature")? as usize;
                if fi >= nf {
                    bail!("{path}: split feature {fi} >= {nf}");
                }
                m.split_feat.push(fi as u16);
                m.split_border.push(bi.as_f64().context("border")? as f32);
            }
            for x in lv {
                m.leaves.push(x.as_f64().context("leaf")?);
            }
            m.tree_split_off.push(m.split_feat.len());
            m.tree_leaf_off.push(m.leaves.len());
        }
        if let Some(bw) = v.get("berry_weights") {
            let mut out = [[0f64; 12]; 4];
            for (mi, name) in crate::maps::MAP_NAMES.iter().enumerate() {
                let a = bw[*name].as_array().with_context(|| format!("berry_weights.{name}"))?;
                if a.len() != 12 {
                    bail!("{path}: berry_weights.{name} needs 12 entries");
                }
                for (s, x) in a.iter().enumerate() {
                    out[mi][s] = x.as_f64().context("weight")?;
                }
            }
            m.berry_weights = Some(out);
        }
        if nf >= crate::state::NUM_FEATURES_WITH_BERRY_DIFFICULTY && m.berry_weights.is_none() {
            bail!("{path}: {nf}-feature model without berry_weights");
        }
        Ok(m)
    }

    pub fn num_trees(&self) -> usize {
        self.tree_split_off.len() - 1
    }

    fn predict_row(&self, x: &[f32]) -> f64 {
        let mut total = 0.0f64;
        for t in 0..self.num_trees() {
            let (s0, s1) = (self.tree_split_off[t], self.tree_split_off[t + 1]);
            let mut idx = 0usize;
            for (k, s) in (s0..s1).enumerate() {
                idx |= ((x[self.split_feat[s] as usize] > self.split_border[s]) as usize) << k;
            }
            total += self.leaves[self.tree_leaf_off[t] + idx];
        }
        let raw = self.scale * total + self.bias;
        1.0 / (1.0 + (-raw).exp())
    }

    /// P(class 1) for each row of a row-major [n x ncol] matrix.
    pub fn predict(&self, x: &[f32], ncol: usize) -> Result<Vec<f64>> {
        if ncol != self.num_features {
            bail!("model needs {} features, got {ncol}", self.num_features);
        }
        if x.len() % ncol != 0 {
            bail!("matrix length {} is not a multiple of {ncol}", x.len());
        }
        Ok(x.par_chunks(ncol).map(|row| self.predict_row(row)).collect())
    }
}

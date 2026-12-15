//! KQuity core in Rust: event loading, binary codec, 52-feature materialization,
//! game-quality features, and LightGBM training/inference.

pub mod codec;
pub mod events;
pub mod export;
pub mod lgb;
pub mod maps;
pub mod metrics;
pub mod materialize_csv;
pub mod npy;
pub mod pyrand;
pub mod quality;
pub mod state;
pub mod ts;

/// (features [N x nf] row-major, labels (1 = blue won), game_ids, seconds since gamestart).
/// nf is 52 plus any opt-in columns (`state::FeatureSet::from_width` recovers which).
#[derive(Debug, Clone)]
pub struct Materialized {
    pub features: Vec<f32>,
    pub labels: Vec<i8>,
    pub game_ids: Vec<i64>,
    pub timestamps: Vec<f32>,
    pub nf: usize,
}

impl Default for Materialized {
    fn default() -> Self {
        Materialized { features: vec![], labels: vec![], game_ids: vec![], timestamps: vec![], nf: state::NUM_FEATURES }
    }
}

impl Materialized {
    pub fn len(&self) -> usize {
        self.labels.len()
    }
    pub fn is_empty(&self) -> bool {
        self.labels.is_empty()
    }
    /// Append the Blue/Gold-swapped copy of every row (symmetry augmentation).
    pub fn symmetry_augment(&mut self) {
        let n = self.len();
        let nf = self.nf;
        let fs = state::FeatureSet::from_width(nf).expect("known feature width");
        self.features.reserve(n * nf);
        let mut row = vec![0f32; nf];
        for i in 0..n {
            row.copy_from_slice(&self.features[i * nf..(i + 1) * nf]);
            state::swap_teams_row(&mut row, fs);
            self.features.extend_from_slice(&row);
        }
        for i in 0..n {
            self.labels.push(1 - self.labels[i]);
        }
        self.game_ids.extend_from_within(..n);
        self.timestamps.extend_from_within(..n);
    }
}

/// data_pool.interleave_dedup: round-robin across sources, first occurrence of a game id wins.
pub fn interleave_dedup(sources: &[Vec<codec::Entry>]) -> Vec<codec::Entry> {
    let mut seen = std::collections::HashSet::new();
    let mut pool = Vec::new();
    let longest = sources.iter().map(|s| s.len()).max().unwrap_or(0);
    for i in 0..longest {
        for s in sources {
            if let Some(e) = s.get(i) {
                if seen.insert(e.0) {
                    pool.push(e.clone());
                }
            }
        }
    }
    pool
}

/// np.percentile(x, q) with linear interpolation.
pub fn percentile(x: &[f64], q: f64) -> f64 {
    let mut v = x.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pos = q / 100.0 * (v.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    v[lo] + (v[hi] - v[lo]) * (pos - lo as f64)
}

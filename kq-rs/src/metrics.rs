//! Port of eval_metrics.py: standard, calibration, temporal and KQ-specific metrics.

use crate::pyrand::PyRandom;
use crate::state::{swap_teams_row, FeatureSet};
use serde::Serialize;

#[derive(Serialize, Debug)]
pub struct Standard {
    pub log_loss: f64,
    pub brier_score: f64,
    pub auc_roc: f64,
    pub accuracy: f64,
}

/// sklearn.metrics.log_loss (clips to [eps, 1-eps], eps = float64 machine epsilon).
pub fn log_loss(p: &[f64], y: &[f64]) -> f64 {
    if p.is_empty() || y.iter().all(|&v| v == y[0]) {
        return f64::NAN; // sklearn raises ValueError with a single class -> NaN in eval_metrics
    }
    let eps = f64::EPSILON;
    let s: f64 = p.iter().zip(y).map(|(&p, &y)| {
        let p = p.clamp(eps, 1.0 - eps);
        -(y * p.ln() + (1.0 - y) * (1.0 - p).ln())
    }).sum();
    s / p.len() as f64
}

/// ROC AUC with tie handling (equivalent to sklearn's trapezoidal ROC AUC).
pub fn auc(p: &[f64], y: &[f64]) -> f64 {
    let n = p.len();
    let npos = y.iter().filter(|&&v| v > 0.5).count();
    let nneg = n - npos;
    if npos == 0 || nneg == 0 {
        return f64::NAN;
    }
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| p[a].partial_cmp(&p[b]).unwrap());
    let mut rank_sum_pos = 0.0;
    let mut i = 0;
    while i < n {
        let mut j = i;
        while j + 1 < n && p[idx[j + 1]] == p[idx[i]] {
            j += 1;
        }
        let avg_rank = (i + j) as f64 / 2.0 + 1.0;
        for k in i..=j {
            if y[idx[k]] > 0.5 {
                rank_sum_pos += avg_rank;
            }
        }
        i = j + 1;
    }
    (rank_sum_pos - (npos * (npos + 1)) as f64 / 2.0) / (npos as f64 * nneg as f64)
}

pub fn standard(p: &[f64], y: &[f64]) -> Standard {
    let n = p.len() as f64;
    Standard {
        log_loss: log_loss(p, y),
        brier_score: p.iter().zip(y).map(|(p, y)| (p - y) * (p - y)).sum::<f64>() / n,
        auc_roc: auc(p, y),
        accuracy: p.iter().zip(y).filter(|(p, y)| ((**p > 0.5) as i64 as f64) == **y).count() as f64 / n,
    }
}

#[derive(Serialize, Debug)]
pub struct Calibration {
    pub ece: f64,
    pub bin_edges: Vec<f64>,
    pub bin_mean_predicted: Vec<Option<f64>>,
    pub bin_mean_observed: Vec<Option<f64>>,
    pub bin_counts: Vec<usize>,
}

pub fn calibration(p: &[f64], y: &[f64], n_bins: usize) -> Calibration {
    // np.linspace(0, 1, n+1): i * step, with the last edge set exactly to 1.0
    let step = 1.0 / n_bins as f64;
    let edges: Vec<f64> = (0..=n_bins).map(|i| if i == n_bins { 1.0 } else { i as f64 * step }).collect();
    let mut cnt = vec![0usize; n_bins];
    let mut sp = vec![0f64; n_bins];
    let mut sy = vec![0f64; n_bins];
    for (&pi, &yi) in p.iter().zip(y) {
        for b in 0..n_bins {
            let inside = if b < n_bins - 1 { pi >= edges[b] && pi < edges[b + 1] } else { pi >= edges[b] && pi <= edges[b + 1] };
            if inside {
                cnt[b] += 1;
                sp[b] += pi;
                sy[b] += yi;
                break;
            }
        }
    }
    let mp: Vec<Option<f64>> = (0..n_bins).map(|b| (cnt[b] > 0).then(|| sp[b] / cnt[b] as f64)).collect();
    let mo: Vec<Option<f64>> = (0..n_bins).map(|b| (cnt[b] > 0).then(|| sy[b] / cnt[b] as f64)).collect();
    let total: usize = cnt.iter().sum();
    let ece = if total > 0 {
        (0..n_bins).filter(|&b| cnt[b] > 0).map(|b| cnt[b] as f64 * (mp[b].unwrap() - mo[b].unwrap()).abs()).sum::<f64>() / total as f64
    } else {
        f64::NAN
    };
    Calibration { ece, bin_edges: edges, bin_mean_predicted: mp, bin_mean_observed: mo, bin_counts: cnt }
}

#[derive(Serialize, Debug)]
pub struct Temporal {
    pub time_bins: Vec<f64>,
    pub bin_log_loss: Vec<Option<f64>>,
    pub bin_accuracy: Vec<Option<f64>>,
    pub bin_brier_score: Vec<Option<f64>>,
    pub bin_counts: Vec<usize>,
}

pub const DEFAULT_TIME_BINS: [f64; 8] = [5.0, 30.0, 60.0, 90.0, 120.0, 180.0, 300.0, f64::INFINITY];

pub fn temporal(p: &[f64], y: &[f64], ts: &[f32]) -> Temporal {
    let bins = DEFAULT_TIME_BINS.to_vec();
    let mut out = Temporal { time_bins: bins.clone(), bin_log_loss: vec![], bin_accuracy: vec![], bin_brier_score: vec![], bin_counts: vec![] };
    let mut lower = 0f64;
    for &upper in &bins {
        let sel: Vec<usize> = (0..p.len()).filter(|&i| {
            let t = ts[i] as f64;
            if upper.is_infinite() { t >= lower } else { t >= lower && t < upper }
        }).collect();
        out.bin_counts.push(sel.len());
        if sel.is_empty() {
            out.bin_log_loss.push(None);
            out.bin_accuracy.push(None);
            out.bin_brier_score.push(None);
        } else {
            let pp: Vec<f64> = sel.iter().map(|&i| p[i]).collect();
            let yy: Vec<f64> = sel.iter().map(|&i| y[i]).collect();
            let s = standard(&pp, &yy);
            out.bin_log_loss.push(Some(s.log_loss).filter(|v| !v.is_nan()));
            out.bin_accuracy.push(Some(s.accuracy));
            out.bin_brier_score.push(Some(s.brier_score));
        }
        lower = upper;
    }
    out
}

#[derive(Serialize, Debug)]
pub struct Kq {
    pub egg_inversion_rate: f64,
    pub egg_inversion_n: usize,
    pub symmetry_deviation: f64,
}

/// compute_kq_metrics: egg inversions on a RandomState(42) sample, and symmetry deviation.
pub fn kq(predict: &dyn Fn(&[f32]) -> Vec<f64>, x: &[f32], nf: usize, sample_size: usize) -> Kq {
    let n = x.len() / nf;
    let eligible: Vec<usize> = (0..n).filter(|&i| x[i * nf] != 2.0).collect();
    let k = sample_size.min(eligible.len());
    let egg_inversion_rate = if k > 0 {
        let perm = PyRandom::numpy_legacy(42).numpy_permutation(eligible.len());
        let mut sample = Vec::with_capacity(k * nf);
        for &j in &perm[..k] {
            let r = eligible[j];
            sample.extend_from_slice(&x[r * nf..(r + 1) * nf]);
        }
        let orig = predict(&sample);
        for i in 0..k {
            sample[i * nf] += 1.0;
        }
        let modi = predict(&sample);
        orig.iter().zip(&modi).filter(|(o, m)| m < o).count() as f64 / k as f64
    } else {
        0.0
    };
    let mut swapped = x.to_vec();
    let fs = FeatureSet::from_width(nf).expect("known feature width");
    for row in swapped.chunks_exact_mut(nf) {
        swap_teams_row(row, fs);
    }
    let po = predict(x);
    let ps = predict(&swapped);
    let symmetry_deviation = po.iter().zip(&ps).map(|(a, b)| (a + b - 1.0).abs()).sum::<f64>() / n.max(1) as f64;
    Kq { egg_inversion_rate, egg_inversion_n: k, symmetry_deviation }
}

#[derive(Serialize, Debug)]
pub struct AllMetrics {
    pub standard: Standard,
    pub calibration: Calibration,
    pub temporal: Temporal,
    pub kq: Kq,
    pub n_samples: usize,
    pub n_games: usize,
}

/// `x` is row-major with `labels.len()` rows (52 or 54 features each).
pub fn evaluate(predict: &dyn Fn(&[f32]) -> Vec<f64>, x: &[f32], labels: &[i8], ts: &[f32], game_ids: &[i64]) -> AllMetrics {
    let nf = if labels.is_empty() { crate::state::NUM_FEATURES } else { x.len() / labels.len() };
    let y: Vec<f64> = labels.iter().map(|&l| l as f64).collect();
    let p = predict(x);
    let mut g = game_ids.to_vec();
    g.sort_unstable();
    g.dedup();
    AllMetrics {
        standard: standard(&p, &y),
        calibration: calibration(&p, &y, 10),
        temporal: temporal(&p, &y, ts),
        kq: kq(predict, x, nf, 5000),
        n_samples: labels.len(),
        n_games: g.len(),
    }
}

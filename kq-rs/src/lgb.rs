//! Thin, safe wrapper over the LightGBM C API (bundled LightGBM 4.7.0 via
//! lightgbm3-sys, the same version as the `lightgbm` Python wheel). Mirrors what
//! `lgb.train(params, lgb.Dataset(X, y))` and `Booster.predict` do in Python,
//! so models are interchangeable in both directions (same .mdl text format).

use anyhow::{anyhow, bail, Result};
use lightgbm3_sys as sys;
use std::collections::BTreeMap;
use std::ffi::{c_void, CStr, CString};

fn check(rc: i32) -> Result<()> {
    if rc == 0 {
        return Ok(());
    }
    let msg = unsafe { CStr::from_ptr(sys::LGBM_GetLastError()) }.to_string_lossy().into_owned();
    Err(anyhow!("LightGBM: {msg}"))
}

/// Ordered `key=value` LightGBM parameters.
#[derive(Clone, Debug, Default)]
pub struct Params(pub BTreeMap<String, String>);

impl Params {
    pub fn new() -> Self {
        Params(BTreeMap::new())
    }
    pub fn set(mut self, k: &str, v: impl ToString) -> Self {
        self.0.insert(k.to_string(), v.to_string());
        self
    }
    pub fn get(&self, k: &str) -> Option<&str> {
        self.0.get(k).map(|s| s.as_str())
    }
    fn cstring(&self) -> CString {
        let s = self.0.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(" ");
        CString::new(s).unwrap()
    }
}

pub trait Dtype: Copy {
    const C: i32;
}
impl Dtype for f32 {
    const C: i32 = sys::C_API_DTYPE_FLOAT32 as i32;
}
impl Dtype for f64 {
    const C: i32 = sys::C_API_DTYPE_FLOAT64 as i32;
}

pub struct Dataset {
    h: sys::DatasetHandle,
}
unsafe impl Send for Dataset {}

impl Dataset {
    /// Row-major matrix + 0/1 labels. `params` should be the training params, as
    /// Python passes them to Dataset construction (affects binning/pre-filtering).
    pub fn from_mat<T: Dtype>(x: &[T], ncol: usize, labels: &[f32], params: &Params, reference: Option<&Dataset>) -> Result<Self> {
        let nrow = x.len() / ncol;
        if nrow * ncol != x.len() || nrow != labels.len() {
            bail!("shape mismatch: {} values, {ncol} cols, {} labels", x.len(), labels.len());
        }
        if nrow > i32::MAX as usize {
            bail!("too many rows for LightGBM C API: {nrow}");
        }
        let p = params.cstring();
        let mut h = std::ptr::null_mut();
        check(unsafe {
            sys::LGBM_DatasetCreateFromMat(
                x.as_ptr() as *const c_void, T::C, nrow as i32, ncol as i32, 1, p.as_ptr(),
                reference.map_or(std::ptr::null_mut(), |r| r.h), &mut h,
            )
        })?;
        let ds = Dataset { h };
        let field = CString::new("label").unwrap();
        check(unsafe {
            sys::LGBM_DatasetSetField(ds.h, field.as_ptr(), labels.as_ptr() as *const c_void, nrow as i32, sys::C_API_DTYPE_FLOAT32 as i32)
        })?;
        Ok(ds)
    }
}

impl Drop for Dataset {
    fn drop(&mut self) {
        unsafe { sys::LGBM_DatasetFree(self.h) };
    }
}

pub struct Booster {
    h: sys::BoosterHandle,
    /// Iterations to use for predict/save (Python's best_iteration after early stopping); <= 0 = all.
    pub best_iteration: i32,
}
unsafe impl Send for Booster {}
unsafe impl Sync for Booster {}

impl Drop for Booster {
    fn drop(&mut self) {
        unsafe { sys::LGBM_BoosterFree(self.h) };
    }
}

/// Metrics where larger is better (lightgbm.callback._EarlyStoppingCallback._is_higher_better).
fn higher_is_better(metric: &str) -> bool {
    metric.starts_with("auc") || metric.starts_with("ndcg") || metric.starts_with("map") || metric.starts_with("average_precision")
}

impl Booster {
    /// `lgb.train(params, train, num_boost_round, valid_sets=[valid], callbacks=[early_stopping(n)])`.
    pub fn train(params: &Params, train: &Dataset, num_boost_round: usize, valid: Option<&Dataset>, early_stopping_rounds: Option<usize>) -> Result<Self> {
        let p = params.cstring();
        let mut h = std::ptr::null_mut();
        check(unsafe { sys::LGBM_BoosterCreate(train.h, p.as_ptr(), &mut h) })?;
        let mut b = Booster { h, best_iteration: 0 };
        if let Some(v) = valid {
            check(unsafe { sys::LGBM_BoosterAddValidData(b.h, v.h) })?;
        }
        let es = valid.is_some() && early_stopping_rounds.is_some();
        let metric = params.get("metric").unwrap_or("");
        let hib = higher_is_better(metric);
        let mut best: Option<f64> = None;
        let mut best_iter = 0usize;
        for it in 1..=num_boost_round {
            let mut finished = 0;
            check(unsafe { sys::LGBM_BoosterUpdateOneIter(b.h, &mut finished) })?;
            if es {
                let mut n = 0;
                check(unsafe { sys::LGBM_BoosterGetEvalCounts(b.h, &mut n) })?;
                let mut res = vec![0f64; n.max(1) as usize];
                let mut len = 0;
                check(unsafe { sys::LGBM_BoosterGetEval(b.h, 1, &mut len, res.as_mut_ptr()) })?;
                let s = res[0];
                let improved = match best {
                    None => true,
                    Some(bs) => if hib { s > bs } else { s < bs },
                };
                if improved {
                    best = Some(s);
                    best_iter = it;
                } else if it - best_iter >= early_stopping_rounds.unwrap() {
                    b.best_iteration = best_iter as i32;
                    break;
                }
            }
            if finished != 0 {
                break;
            }
        }
        if es && b.best_iteration == 0 {
            b.best_iteration = best_iter as i32;
        }
        Ok(b)
    }

    pub fn from_file(path: &str) -> Result<Self> {
        let c = CString::new(path)?;
        let mut h = std::ptr::null_mut();
        let mut iters = 0;
        check(unsafe { sys::LGBM_BoosterCreateFromModelfile(c.as_ptr(), &mut iters, &mut h) })?;
        Ok(Booster { h, best_iteration: 0 })
    }

    pub fn num_features(&self) -> Result<usize> {
        let mut n = 0;
        check(unsafe { sys::LGBM_BoosterGetNumFeature(self.h, &mut n) })?;
        Ok(n as usize)
    }

    pub fn current_iteration(&self) -> Result<i32> {
        let mut n = 0;
        check(unsafe { sys::LGBM_BoosterGetCurrentIteration(self.h, &mut n) })?;
        Ok(n)
    }

    /// Saves `best_iteration` iterations (all if 0), like Python's save_model().
    pub fn save(&self, path: &str) -> Result<()> {
        let c = CString::new(path)?;
        check(unsafe { sys::LGBM_BoosterSaveModel(self.h, 0, self.best_iteration, 0, c.as_ptr()) })
    }

    /// Probabilities for a row-major matrix (binary objective: one value per row).
    pub fn predict<T: Dtype>(&self, x: &[T], ncol: usize) -> Result<Vec<f64>> {
        self.predict_with(x, ncol, false, "")
    }

    /// `raw`: raw scores (sum of leaf values) instead of probabilities.
    /// `params`: LightGBM predict parameters, e.g. "num_threads=1".
    pub fn predict_with<T: Dtype>(&self, x: &[T], ncol: usize, raw: bool, params: &str) -> Result<Vec<f64>> {
        let nrow = x.len() / ncol;
        if nrow == 0 {
            return Ok(Vec::new());
        }
        let mut out = vec![0f64; nrow];
        let mut len: i64 = 0;
        let p = CString::new(params)?;
        let kind = if raw { sys::C_API_PREDICT_RAW_SCORE } else { sys::C_API_PREDICT_NORMAL };
        check(unsafe {
            sys::LGBM_BoosterPredictForMat(
                self.h, x.as_ptr() as *const c_void, T::C, nrow as i32, ncol as i32, 1,
                kind as i32, 0, self.best_iteration, p.as_ptr(), &mut len, out.as_mut_ptr(),
            )
        })?;
        if len as usize != nrow {
            bail!("unexpected prediction length {len} (multiclass model?)");
        }
        Ok(out)
    }

    /// Leaf index of every tree for every row (`[nrow x num_trees]`, row-major).
    pub fn predict_leaf<T: Dtype>(&self, x: &[T], ncol: usize, params: &str) -> Result<Vec<f64>> {
        let nrow = x.len() / ncol;
        let nt = self.current_iteration()? as usize;
        let mut out = vec![0f64; nrow * nt];
        let mut len: i64 = 0;
        let p = CString::new(params)?;
        check(unsafe {
            sys::LGBM_BoosterPredictForMat(
                self.h, x.as_ptr() as *const c_void, T::C, nrow as i32, ncol as i32, 1,
                sys::C_API_PREDICT_LEAF_INDEX as i32, 0, self.best_iteration, p.as_ptr(), &mut len, out.as_mut_ptr(),
            )
        })?;
        out.truncate(len as usize);
        Ok(out)
    }

    /// Gain or split importance per feature.
    pub fn feature_importance(&self, gain: bool) -> Result<Vec<f64>> {
        let n = self.num_features()?;
        let mut out = vec![0f64; n];
        check(unsafe { sys::LGBM_BoosterFeatureImportance(self.h, self.best_iteration, gain as i32, out.as_mut_ptr()) })?;
        Ok(out)
    }
}

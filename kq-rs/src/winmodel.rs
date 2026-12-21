//! A win-probability model: LightGBM (.mdl, 52 features) or CatBoost (.cbm via its `.kq.json`
//! sibling, 54 features).  Loading a CatBoost model installs the berry weights it was trained with.

use crate::catboost::CatBoost;
use crate::lgb::Booster;
use anyhow::{bail, Context, Result};

pub enum WinModel {
    Lgb(Booster),
    Cb(CatBoost),
}

impl WinModel {
    /// `.cbm` -> sibling `<stem>.kq.json` (made by catboost_to_kq.py); `.json` -> loaded directly;
    /// anything else is a LightGBM text model.  Symlinks are resolved first.
    pub fn from_file(path: &str) -> Result<Self> {
        let real = std::fs::canonicalize(path).with_context(|| format!("model {path}"))?;
        let ext = real.extension().and_then(|e| e.to_str()).unwrap_or("");
        let cb_path = match ext {
            "cbm" => {
                let j = real.with_extension("kq.json");
                if !j.is_file() {
                    bail!("{}: the Rust binary reads CatBoost models through {} (run `python catboost_to_kq.py {}`)",
                          real.display(), j.display(), real.display());
                }
                Some(j)
            }
            "json" => Some(real.clone()),
            _ => None,
        };
        match cb_path {
            Some(p) => {
                let m = CatBoost::from_file(p.to_str().unwrap())?;
                if let Some(w) = m.berry_weights {
                    crate::state::set_berry_difficulty_weights(w);
                }
                Ok(WinModel::Cb(m))
            }
            None => Ok(WinModel::Lgb(Booster::from_file(real.to_str().unwrap())?)),
        }
    }

    pub fn num_features(&self) -> Result<usize> {
        match self {
            WinModel::Lgb(b) => b.num_features(),
            WinModel::Cb(c) => Ok(c.num_features),
        }
    }

    /// Does this model take the two berry-difficulty columns?
    pub fn berry_difficulty(&self) -> Result<bool> {
        Ok(self.num_features()? >= crate::state::NUM_FEATURES_WITH_BERRY_DIFFICULTY)
    }

    /// Does this model take the 6 game-history columns (60 features)?
    pub fn history(&self) -> Result<bool> {
        Ok(self.num_features()? == crate::state::NUM_FEATURES_WITH_HISTORY)
    }

    pub fn predict(&self, x: &[f32], ncol: usize) -> Result<Vec<f64>> {
        match self {
            WinModel::Lgb(b) => b.predict(x, ncol),
            WinModel::Cb(c) => c.predict(x, ncol),
        }
    }
}


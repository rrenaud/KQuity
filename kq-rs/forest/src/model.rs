//! LightGBM text model (`.mdl`, `version=v4`) parser.

use std::fmt;

#[derive(Debug)]
pub struct Error(pub String);
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;

fn err<T>(s: impl Into<String>) -> Result<T> {
    Err(Error(s.into()))
}

/// LightGBM's kZeroThreshold, declared `const double kZeroThreshold = 1e-35f;`:
/// a *float* literal, so it is 1.0000000180025095e-35, not 1e-35. Dense rows
/// drop |x| <= this (they read as 0.0).
pub const K_ZERO_THRESHOLD: f64 = 1e-35f32 as f64;

/// Missing-value handling of a split (bits 2-3 of decision_type).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MissingType {
    None,
    Zero,
    NaN,
}

/// One tree. Child refs follow LightGBM: >= 0 is an internal node, < 0 is leaf `!c`.
#[derive(Clone, Debug)]
pub struct Tree {
    pub split_feature: Vec<u32>,
    pub threshold: Vec<f64>,
    pub decision_type: Vec<u8>,
    pub left: Vec<i32>,
    pub right: Vec<i32>,
    pub leaf_value: Vec<f64>,
    /// Training rows reaching each internal node / leaf (a free branch profile).
    pub internal_count: Vec<u64>,
    pub leaf_count: Vec<u64>,
}

impl Tree {
    pub fn num_internal(&self) -> usize {
        self.split_feature.len()
    }
    pub fn num_leaves(&self) -> usize {
        self.leaf_value.len()
    }
    pub fn missing_type(&self, n: usize) -> MissingType {
        match (self.decision_type[n] >> 2) & 3 {
            0 => MissingType::None,
            1 => MissingType::Zero,
            _ => MissingType::NaN,
        }
    }
    pub fn default_left(&self, n: usize) -> bool {
        self.decision_type[n] & 2 != 0
    }
    /// Training count of a child ref (internal or leaf).
    pub fn count(&self, c: i32) -> u64 {
        if c >= 0 {
            self.internal_count[c as usize]
        } else {
            self.leaf_count[!c as usize]
        }
    }
    /// Max depth (root = 0, a leaf under the root = 1).
    pub fn max_depth(&self) -> usize {
        if self.num_internal() == 0 {
            return 0;
        }
        fn go(t: &Tree, c: i32) -> usize {
            if c < 0 {
                0
            } else {
                1 + go(t, t.left[c as usize]).max(go(t, t.right[c as usize]))
            }
        }
        go(self, 0)
    }
}

/// A binary-objective (or regression) ensemble with numerical splits only.
#[derive(Clone, Debug)]
pub struct Forest {
    pub num_features: usize,
    pub trees: Vec<Tree>,
    /// `Some(s)` for `objective=binary sigmoid:s` (output = 1/(1+exp(-s*raw))).
    pub sigmoid: Option<f64>,
    /// FNV-1a of the model text, so compiled code can check it matches a file.
    pub hash: u64,
}

pub fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn nums<T: std::str::FromStr>(v: &str, key: &str) -> Result<Vec<T>> {
    v.split_whitespace()
        .map(|s| s.parse::<T>().map_err(|_| Error(format!("bad value {s:?} in {key}"))))
        .collect()
}

impl Forest {
    pub fn from_file(path: &str) -> Result<Self> {
        let s = std::fs::read_to_string(path).map_err(|e| Error(format!("{path}: {e}")))?;
        Self::parse(&s)
    }

    pub fn parse(text: &str) -> Result<Self> {
        let hash = fnv1a(text.as_bytes());
        let mut num_features = None;
        let mut sigmoid = None;
        let mut num_class = 1;
        let mut trees = Vec::new();
        let mut cur: Option<Vec<(String, String)>> = None;
        let finish = |kv: Vec<(String, String)>, trees: &mut Vec<Tree>| -> Result<()> {
            let get = |k: &str| kv.iter().find(|(a, _)| a == k).map(|(_, v)| v.as_str());
            if get("num_cat").map_or(false, |v| v.trim() != "0") {
                return err("categorical splits are not supported");
            }
            if get("is_linear").map_or(false, |v| v.trim() != "0") {
                return err("linear trees are not supported");
            }
            let leaf_value: Vec<f64> = nums(get("leaf_value").unwrap_or(""), "leaf_value")?;
            let nl = leaf_value.len();
            let ni = nl.saturating_sub(1);
            let req = |k: &str| get(k).ok_or_else(|| Error(format!("tree missing {k}")));
            let t = if ni == 0 {
                Tree {
                    split_feature: vec![], threshold: vec![], decision_type: vec![], left: vec![], right: vec![],
                    leaf_value, internal_count: vec![], leaf_count: vec![1],
                }
            } else {
                Tree {
                    split_feature: nums(req("split_feature")?, "split_feature")?,
                    threshold: nums(req("threshold")?, "threshold")?,
                    decision_type: nums(req("decision_type")?, "decision_type")?,
                    left: nums(req("left_child")?, "left_child")?,
                    right: nums(req("right_child")?, "right_child")?,
                    internal_count: nums(req("internal_count")?, "internal_count")?,
                    leaf_count: nums(req("leaf_count")?, "leaf_count")?,
                    leaf_value,
                }
            };
            for (k, n) in [
                ("split_feature", t.split_feature.len()), ("threshold", t.threshold.len()),
                ("decision_type", t.decision_type.len()), ("left_child", t.left.len()),
                ("right_child", t.right.len()), ("internal_count", t.internal_count.len()),
            ] {
                if n != ni {
                    return err(format!("tree field {k} has {n} entries, expected {ni}"));
                }
            }
            if t.decision_type.iter().any(|d| d & 1 != 0) {
                return err("categorical split in a tree with num_cat=0");
            }
            trees.push(t);
            Ok(())
        };
        for line in text.lines() {
            let line = line.trim_end();
            if line == "end of trees" {
                break;
            }
            if let Some(_idx) = line.strip_prefix("Tree=") {
                if let Some(kv) = cur.take() {
                    finish(kv, &mut trees)?;
                }
                cur = Some(Vec::new());
                continue;
            }
            let Some((k, v)) = line.split_once('=') else { continue };
            match &mut cur {
                Some(kv) => kv.push((k.to_string(), v.to_string())),
                None => match k {
                    "max_feature_idx" => num_features = Some(v.trim().parse::<usize>().map_err(|_| Error("max_feature_idx".into()))? + 1),
                    "num_class" => num_class = v.trim().parse().map_err(|_| Error("num_class".into()))?,
                    "objective" => {
                        let mut it = v.split_whitespace();
                        match it.next() {
                            Some("binary") => {
                                let s = it.find_map(|p| p.strip_prefix("sigmoid:")).unwrap_or("1");
                                sigmoid = Some(s.parse().map_err(|_| Error("sigmoid".into()))?);
                            }
                            Some("regression") | Some("regression_l2") | Some("regression_l1") | Some("huber") => {}
                            Some(o) => return err(format!("unsupported objective {o}")),
                            None => {}
                        }
                    }
                    _ => {}
                },
            }
        }
        if let Some(kv) = cur.take() {
            finish(kv, &mut trees)?;
        }
        if num_class != 1 {
            return err("multiclass models are not supported");
        }
        let num_features = num_features.ok_or_else(|| Error("missing max_feature_idx".into()))?;
        for t in &trees {
            if t.split_feature.iter().any(|&f| f as usize >= num_features) {
                return err("split feature out of range");
            }
        }
        Ok(Forest { num_features, trees, sigmoid, hash })
    }

    /// Raw score -> model output (LightGBM's ConvertOutput).
    #[inline]
    pub fn transform(&self, raw: f64) -> f64 {
        match self.sigmoid {
            Some(s) => 1.0 / (1.0 + (-s * raw).exp()),
            None => raw,
        }
    }

    /// True if every split is numerical with missing_type None, which the fast
    /// engines and the code generator assume (NaN and |x| <= 1e-35 act as 0.0).
    pub fn all_missing_none(&self) -> bool {
        self.trees.iter().all(|t| (0..t.num_internal()).all(|n| t.missing_type(n) == MissingType::None))
    }

    pub fn num_nodes(&self) -> usize {
        self.trees.iter().map(|t| t.num_internal()).sum()
    }
}

/// How LightGBM's dense-row predict path sees an f32 feature: |x| <= 1e-35 is
/// dropped from the sparse row (so it reads as 0.0), and with missing_type None
/// a NaN is also replaced by 0.0.
#[inline(always)]
pub fn normalize(x: f32) -> f32 {
    if x.is_nan() || (x as f64).abs() <= K_ZERO_THRESHOLD {
        0.0
    } else {
        x
    }
}

/// Largest f32 `y` with `(y as f64) <= t`, so that for every non-NaN f32 `x`,
/// `(x as f64) <= t` iff `x <= f32_floor(t)`.
pub fn f32_floor(t: f64) -> f32 {
    let mut c = t as f32;
    if (c as f64) > t {
        c = next_down(c);
    }
    c
}

fn next_down(x: f32) -> f32 {
    if x.is_nan() || x == f32::NEG_INFINITY {
        return x;
    }
    if x == 0.0 {
        return -f32::from_bits(1);
    }
    let b = x.to_bits();
    f32::from_bits(if x > 0.0 { b - 1 } else { b + 1 })
}

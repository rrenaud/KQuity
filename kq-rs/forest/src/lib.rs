//! Fast, bit-exact inference for LightGBM tree ensembles.
//!
//! * [`model`] parses LightGBM's text `.mdl` format (numerical splits only).
//! * [`engines`] holds runtime-loaded inference engines with different memory
//!   layouts: a reference interpreter that mirrors LightGBM's `Tree::Predict`,
//!   a "wide" f32-threshold layout, and a quantized 4-byte-node layout whose
//!   whole forest fits in L1d, traversed row-major or tree-major.
//! * [`codegen`] turns a model into Rust source (nested `if`/`else`, one
//!   function per tree, hot child first, `cold_path` on rare branches) so every
//!   split gets its own branch instruction and its own predictor state.
//!
//! All engines sum leaf values in f64, in tree order, exactly as LightGBM does,
//! so raw scores and probabilities are bit-identical to `Booster.predict`.

pub mod codegen;
pub mod engines;
pub mod model;
pub mod simd;

pub use model::Forest;

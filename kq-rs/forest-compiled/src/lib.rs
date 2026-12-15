//! The model at build time ($KQ_FOREST_MODEL, default the preferred model),
//! compiled to Rust by `forest::codegen`. Check [`matches`] before trusting it
//! with a model loaded at runtime.

/// Hot child first, `cold_path()` on children with < 20% of the parent's rows.
pub mod hot {
    include!(concat!(env!("OUT_DIR"), "/hot.rs"));
}

/// LightGBM's own child order, no hints.
pub mod plain {
    include!(concat!(env!("OUT_DIR"), "/plain.rs"));
}

/// Path of the .mdl this crate was compiled from.
pub const MODEL_PATH: &str = env!("KQ_FOREST_MODEL_PATH");

/// True if `f` is the model compiled into this crate.
pub fn matches(f: &forest::Forest) -> bool {
    f.hash == hot::MODEL_HASH
}

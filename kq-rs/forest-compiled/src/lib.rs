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

/// Hybrid: top D levels of each tree compiled to branches, below that a
/// data-driven walk over static node tables (D = 0: fully table-driven).
pub mod hybrid0 {
    include!(concat!(env!("OUT_DIR"), "/hybrid0.rs"));
}
pub mod hybrid2 {
    include!(concat!(env!("OUT_DIR"), "/hybrid2.rs"));
}
pub mod hybrid4 {
    include!(concat!(env!("OUT_DIR"), "/hybrid4.rs"));
}
pub mod hybrid6 {
    include!(concat!(env!("OUT_DIR"), "/hybrid6.rs"));
}
pub mod hybrid8 {
    include!(concat!(env!("OUT_DIR"), "/hybrid8.rs"));
}

/// Path of the .mdl this crate was compiled from.
pub const MODEL_PATH: &str = env!("KQ_FOREST_MODEL_PATH");

/// True if `f` is the model compiled into this crate.
pub fn matches(f: &forest::Forest) -> bool {
    f.hash == hot::MODEL_HASH
}

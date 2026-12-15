//! Generates Rust code for the model in $KQ_FOREST_MODEL (default:
//! ../../current_preferred_model.mdl): `hot` (profile-guided branch order and
//! cold hints from the .mdl's training counts) and `plain` (LightGBM's order).
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=KQ_FOREST_MODEL");
    let dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let model = std::env::var("KQ_FOREST_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| dir.join("../../current_preferred_model.mdl"));
    let model = std::fs::canonicalize(&model).unwrap_or_else(|e| panic!("{}: {e}", model.display()));
    println!("cargo:rerun-if-changed={}", model.display());
    let f = forest::Forest::from_file(model.to_str().unwrap()).expect("parse model");
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let hot = forest::codegen::Opts { hot_first: true, cold_below: 0.2 };
    let plain = forest::codegen::Opts { hot_first: false, cold_below: 0.0 };
    std::fs::write(out.join("hot.rs"), forest::codegen::generate(&f, &hot).unwrap()).unwrap();
    std::fs::write(out.join("plain.rs"), forest::codegen::generate(&f, &plain).unwrap()).unwrap();
    println!("cargo:rustc-env=KQ_FOREST_MODEL_PATH={}", model.display());
}

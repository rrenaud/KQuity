//! Generates Rust code for the model in $KQ_FOREST_MODEL (default:
//! ../../current_preferred_model.mdl): `hot` (profile-guided branch order and
//! cold hints from the .mdl's training counts) and `plain` (LightGBM's order).
use std::path::PathBuf;

/// Hybrid variants: top D levels compiled, the rest walked from a static table.
const HYBRID_DEPTHS: [usize; 5] = [0, 2, 4, 6, 8];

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
    let hot = forest::codegen::Opts { hot_first: true, cold_below: 0.2, compile_depth: None };
    let plain = forest::codegen::Opts { hot_first: false, cold_below: 0.0, compile_depth: None };
    for d in HYBRID_DEPTHS {
        let o = forest::codegen::Opts { compile_depth: Some(d), ..hot };
        std::fs::write(out.join(format!("hybrid{d}.rs")), forest::codegen::generate(&f, &o).unwrap()).unwrap();
    }
    std::fs::write(out.join("hot.rs"), forest::codegen::generate(&f, &hot).unwrap()).unwrap();
    std::fs::write(out.join("plain.rs"), forest::codegen::generate(&f, &plain).unwrap()).unwrap();
    println!("cargo:rustc-env=KQ_FOREST_MODEL_PATH={}", model.display());
}

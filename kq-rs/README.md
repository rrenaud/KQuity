# kq-rs

Rust implementation of the KQuity pipeline (codec, features, quality classifier, LightGBM train/predict).
Bit-identical to the Python code; see [`../docs/rust_port.md`](../docs/rust_port.md).

```bash
cargo build --release --workspace   # kq + kqg (libkqg.so, the .kqg decoder packed_games.py loads); first build compiles LightGBM 4.7.0 with OpenMP (~2 min; needs cmake + a C++ compiler)
./target/release/kq --help
pytest parity_test.py          # from anywhere; compares against the Python implementation
```

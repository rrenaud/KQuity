# Fast tree inference: compiled and re-laid-out LightGBM trees

[Summary](#summary) · [What was built](#what-was-built) · [Results](#results) · [What the numbers say](#what-the-numbers-say) · [Hybrid: compile the top, walk the rest](#hybrid-compile-the-top-walk-the-rest) · [Correctness](#correctness) · [Where it matters here](#where-it-matters-here) · [Next steps](#next-steps) · [Reproduce](#reproduce)

## Summary

The preferred model (100 trees × 100 leaves, 52 features) was moved off the LightGBM C API onto custom inference engines in Rust, in two crates: `kq-rs/forest` and `kq-rs/forest-compiled`. Every engine is **bit-identical** to `Booster.predict`, for both raw scores and probabilities.

- **Compiled trees** are the fastest. Each tree becomes nested `if`/`else` code, and the code runs tree-major over blocks of 128 rows. Single-thread throughput is **5.3x LightGBM's** (772 vs 4,076 ns/row). On 4 threads it is 5.4x (197 vs 1,071 ns/row). Per-game calls are 1.8x faster, and that compares single-threaded Rust against LightGBM on 4 threads. Single-row calls are 5x faster (2.2 vs 10.9 µs).
- **The best model-agnostic engine** loads any `.mdl` at runtime: a branchless 8-row lockstep walk over 4-byte quantized nodes. It runs at **3.5x**.
- **Branch mispredictions are the bottleneck, not memory.** Moving the nodes into L1 and changing their order (native, hot-first DFS, BFS) changes throughput by at most ~5%. What helps is giving the branch predictor a separate branch per split (codegen) or removing the branches (lockstep).

## What was built

`kq-rs/forest` has no dependencies and also builds for `wasm32-unknown-unknown`. It contains:

- `model.rs`: a parser for LightGBM v4 text models (numerical splits; binary and regression objectives). It keeps `internal_count`/`leaf_count`, the per-node training-row counts. Those are a free branch profile.
- `engines.rs`:
  - `Reference`: a line-by-line port of LightGBM's `NumericalDecision` (f64 compares, all missing types). It is the correctness baseline.
  - `Wide`: 16-byte nodes holding f32 thresholds, pre-rounded so that `x <= t32` is exactly LightGBM's `(double)x <= t`.
  - `Quant4`: 4-byte nodes `{feature u8, threshold-bin u8, left u8, right u8}`. A child ref ≥ 128 is a leaf. Each input row is first quantized per feature against that feature's sorted cut list (at most 253 cuts here, so the bin fits a u8). Then `x <= t_k` holds exactly when `bin(x) <= k`. The forest's 9,900 internal nodes take **39 KB**, which fits the 48 KB L1d. The leaves take 78 KB (they must stay f64 for exactness). Variants:
    - row-major
    - tree-major blocked
    - **lockstep**: K rows walk the tree together for its max depth, with a select instead of a branch, so there are zero data-dependent branches
    - lockstep with early exit
- `simd.rs`: a 16-lane AVX-512 version of lockstep. A `Node4` is exactly one 32-bit gather lane. It falls back to scalar lockstep when AVX-512 is absent.
- `codegen.rs`: generates Rust source with one function per tree. The child with more training rows is emitted first, and `std::hint::cold_path()` marks children that got under 20% of their parent's rows. Leaf values and thresholds are emitted as exact bit patterns. It exposes `predict_raw_row` (row-major) and `predict_raw_block` (tree-major, B=128).

`kq-rs/forest-compiled` compiles one model at build time. `build.rs` reads `$KQ_FOREST_MODEL`, defaulting to `current_preferred_model.mdl`, and generates a `hot` variant (hot child first, cold hints) and a `plain` variant (LightGBM's order). The generated source is 2.5 MB and takes about 70s to compile. `forest_compiled::matches(&forest)` checks the model hash, so a stale build cannot silently serve a different model. The crate also contains the `forest-bench` benchmark and the parity tests.

## Results

Setup: 4-core Xeon VM (AVX-512, 48 KB L1d, 2 MB L2), 467,076 states (the 3k-game benchmark set, symmetry-augmented). Each figure is the best of 3 runs. "Shuffled" uses the same rows in random order, which destroys the similarity between consecutive states of a game.

### Single thread, whole batch, ns/row

| engine | game order | shuffled | vs LightGBM |
|---|---:|---:|---:|
| LightGBM C API (1 thread) | 4,076 | 7,361 | 1.0x |
| wide f32 nodes, native order | 3,647 | 5,850 | 1.1x |
| wide f32 nodes, hot-DFS order | 3,568 | 5,644 | 1.1x |
| quant4, native order, row-major | 3,214 | 4,922 | 1.3x |
| quant4, hot-DFS, row-major | 3,173 | 4,872 | 1.3x |
| quant4, BFS, row-major | 3,334 | 5,005 | 1.2x |
| quant4, hot-DFS, tree-major B=256 | 2,402 | 4,757 | 1.7x |
| quant4, lockstep B=64 K=4 | 1,572 | 2,125 | 2.6x |
| quant4, lockstep B=64 K=8 | 1,168 | 1,824 | 3.5x |
| quant4, lockstep B=64 K=16 | 2,291 | 5,547 | 1.8x |
| quant4, lockstep + early exit B=64 K=8 | 1,139 | 1,848 | 3.6x |
| quant4, AVX-512 16 lanes B=256 | 1,639 | 1,891 | 2.5x |
| codegen plain, row-major | 947 | 2,174 | 4.3x |
| codegen hot+cold, row-major | 820 | 2,202 | 5.0x |
| **codegen plain, tree-major B=128** | **772** | **1,562** | **5.3x** |
| codegen hot+cold, tree-major B=128 | 802 | 1,595 | 5.1x |

The reference interpreter ran at 4,882 / 8,296 ns/row (0.9x) in an earlier run.

### 4 threads, whole batch, ns/row

| engine | ns/row | vs LightGBM |
|---|---:|---:|
| LightGBM C API (OpenMP) | 1,071 | 1.0x |
| quant4 lockstep + early exit (rayon) | 296 | 3.6x |
| quant4 AVX-512 (rayon) | 423 | 2.5x |
| **codegen plain, tree-major (rayon)** | **197** | **5.4x** |

### One call per game (6,000 calls, 78 rows each), µs/call

This is the shape of `export`. LightGBM uses its default 4 OpenMP threads; the Rust engines use one thread.

| engine | µs/call | vs LightGBM |
|---|---:|---:|
| LightGBM C API (4 threads) | 108.1 | 1.0x |
| LightGBM C API (1 thread) | 327.3 | 0.3x |
| quant4 lockstep + early exit | 90.9 | 1.2x |
| codegen hot+cold, row-major | 64.6 | 1.7x |
| **codegen plain, tree-major** | **61.4** | **1.8x** |

### Single-row calls, ns/row

| engine | ns/row |
|---|---:|
| LightGBM `PredictForMat` with 1 row | 10,897 |
| quant4 hot-DFS row-major | 4,925 |
| codegen, row-major | 2,171 |

## What the numbers say

- **Mispredictions dominate, so memory layout barely matters.** All 9,900 nodes fit in L1 (quant4) or L2 (wide). Native, hot-DFS and BFS orders land within 5% of each other. A cache-aware layout (Eytzinger or van Emde Boas style) solves a problem this model doesn't have at 100×100. It would start to matter for forests of several MB.
- **Evidence:** the same rows in shuffled order cost 1.8–2x more for every branchy engine. Consecutive states of a game take nearly the same paths, and the predictor learns those paths. The branchless lockstep engine is the least order-sensitive.
- **Separate branch history per split works.** In an interpreter, every split goes through the same one or two branch instructions, and the predictor has to tell them apart using global history alone. In compiled code each of the 9,900 splits is its own branch with its own predictor state. That gives 4.3x row-major. Running tree-major (one tree over 128 rows, then the next tree) brings it to 5.3x: only one tree's ~100 branches and ~1.5 KB of code are live at a time, instead of 9,900 branches and ~150 KB of code per row.
- **Profile-guided hot/cold ordering is a small win, and only row-major.** It gives +13% row-major (947 → 820 ns/row) and nothing tree-major, where the predictor is already warm.
- **Branchless beats branchy for interpreters.** Lockstep walks every row to the tree's *max* depth: 13.9 levels, against a traffic-weighted mean of 9. That is about 50% wasted node visits, and it still runs 2.7x faster than the branchy row-major walk. K=8 rows in flight is the sweet spot; K=16 spills registers. An early exit (stop when all 8 rows have reached leaves) adds 3%.
- **AVX-512 gathers don't pay on this CPU.** Two gathers per level are slower than 8 scalar load chains (2.5x vs 3.5x).
- **LightGBM's per-call overhead is large for small batches.** It costs ~6 µs fixed per call for a single row, and its OpenMP fan-out over 78-row batches recovers only 3x on 4 cores.

## Hybrid: compile the top, walk the rest

The fully compiled model isn't large: about **250 KB of machine code per entry point**, while the 10 MB binary is mostly LightGBM. It is still bigger than L1i (32–64 KB). The hybrid option (`codegen::Opts::compile_depth = Some(D)`) compiles only the top D levels of each tree as branches. Below that it calls a LightGBM-style walk over a static per-tree node table: `{f32 thr, u16 feat, [i16; 2] children}`, a branch-free select per node plus the loop exit. All variants are bit-identical to LightGBM (checked in `tests/parity.rs`).

The numbers below come from a separate run, so the baselines differ slightly from the tables above (LightGBM 4,155 ns/row here).

| variant | code per entry point | 1 thread, tree-major, ns/row | vs LightGBM | 4 threads | per-game call |
|---|---:|---:|---:|---:|---:|
| D=0 (all table-driven) | 12 KB | 2,934 | 1.4x | 1.5x | 0.5x |
| D=2 | 30 KB | 2,302 | 1.8x | 1.9x | 0.6x |
| D=4 | 77 KB | 1,696 | 2.5x | 2.6x | 0.8x |
| D=6 | 155 KB | 1,314 | 3.2x | 3.3x | 1.0x |
| D=8 | 218 KB | 1,049 | 4.0x | 4.0x | 1.3x |
| full compile | 246 KB | 766 | 5.4x | 5.6x | 1.8x |
| lockstep + early exit (no codegen, any `.mdl`) | 0 (39 KB of data) | 1,061 | 3.9x | 3.9x | 1.2x |

The hybrid is **dominated at every depth**: the code-size savings come out of the speed.

- **Code size doesn't fall until D is small.** The trees average a traffic-weighted depth of 9, and most of their 99 nodes sit within the first 6–8 levels. So D=8 still emits 218 KB, and only D ≤ 4 is really small.
- **The table-driven tail is the slow part.** Its loop exit mispredicts once per tree, the same problem the branchy interpreters have. With D=4, most of each walk happens in the tail, giving 2.5x.
- **The tail can't easily be made branchless.** The obvious fix would be the lockstep walk, but after the compiled top, each row of a block sits in a different subtree. A tree-major block then no longer walks one shared table in lockstep.
- **Lockstep already does what the hybrid aims for.** It is 3.9x with no generated code at all, it loads any model at runtime, and its 39 KB of nodes fit in L1d.

Recommendation: **compile the whole tree when the model is fixed** (250 KB of code is fine), and **use the lockstep engine when it isn't**. Partial compilation doesn't earn its complexity for this model. It would only start to pay for a forest so big that full compilation blows up build time or binary size (thousands of trees), where D≈6 with a lockstep tail would be the thing to try.

## Correctness

`cargo test --release -p forest-compiled` (`tests/parity.rs`) compares every engine, all three node orders, and both generated variants against the LightGBM C API, raw scores bit for bit, on two inputs:

1. Real states (4 benchmark CSVs, symmetry-augmented). Probabilities are also checked after the sigmoid.
2. 50,000 adversarial rows. Each feature value is drawn from that feature's split thresholds and their f32 neighbours, the round-to-nearest f32 of each threshold, ±0, NaN, ±inf, ±kZeroThreshold, 1e-36, 1e-34 and `f32::MIN_POSITIVE`.

The adversarial set found one real difference, which is now fixed. LightGBM declares `const double kZeroThreshold = 1e-35f;`. Because of the `f` suffix it equals 1.0000000180025095e-35, not 1e-35, and a dense input with |x| ≤ that value reads as 0. The same number appears in the model file as a split threshold.

The fast engines and codegen assume every split has `missing_type=None`, which is true for every model trained here. With that setting NaN reads as 0. The constructors refuse other models, and the reference engine handles all missing types. Categorical and linear trees and multiclass models are rejected by the parser.

## Where it matters here

Prediction is not the bottleneck in the training loop: LightGBM *training* is (see `docs/rust_port.md`). It matters for:

- `kq export --counterfactuals`, which makes one predict call per game over its states plus counterfactual rows.
- `eval`, including the kq metric's repeated predicts on swapped and perturbed samples.
- Scoring large datasets, e.g. predictions for every state of the unfiltered set.
- Any interactive or in-browser use. `forest` builds for wasm; the generated code should too.

Nothing in `kq` uses these engines yet. The existing commands still go through the C API.

## Next steps

- **Wire it in.** Add `kq predict/eval/export --engine {lightgbm,lockstep,compiled}`. Lockstep works for any `.mdl`. The compiled engine applies only when `forest_compiled::matches`, otherwise it falls back.
- **Selective branchless codegen.** Emit branches for well-predicted splits (skewed counts) and branchless selects or small lockstep kernels for near-50/50 splits. That should help the shuffled case most, where compiled code drops to 1.56 µs/row and lockstep is already at 1.8 µs/row.
- **Oblivious (CatBoost-style) trees.** Every row in a level tests the same (feature, threshold), so lockstep is exact with no wasted steps. The leaf index is the d comparison bits, and the walk vectorizes without node gathers. Given how well even the wasteful lockstep does here, inference could be very fast, but accuracy against the 100×100 LightGBM model needs a retraining experiment on the real QF/LI data, which isn't in this checkout.
- **Wasm package.** Package `forest` with `wasm-bindgen` for the viewers. Raw scores stay exact in wasm (IEEE f64 adds). The sigmoid's `exp` comes from a different math library, so probabilities may differ in the last bit.

## Reproduce

```bash
cd kq-rs
cargo test --release -p forest-compiled            # bit-exact parity vs LightGBM
cargo run --release -p forest-compiled --bin forest-bench -- \
    --csv '../tests/benchmark_events_*.csv.gz' --symmetry-augment [--reference]
KQ_FOREST_MODEL=/path/to/other.mdl cargo build --release -p forest-compiled   # compile another model
```

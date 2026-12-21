# Rust port of the KQuity pipeline

[Summary](#summary) · [What matters: the paths](#what-matters-the-paths) · [The shared core](#the-shared-core) · [What was left in Python](#what-was-left-in-python) · [Python quirks the port preserves](#python-quirks-the-port-preserves) · [Layout and CLI](#layout-and-cli) · [Verification](#verification) · [Performance](#performance) · [Next steps](#next-steps)

## Summary

`kq-rs/` is a Rust rewrite of everything on the training and inference paths of both classifiers: CSV loading, the binary codec, game-state replay, the 52 win-probability features, the 69 game-quality features, symmetry augmentation, evaluation metrics, prediction export with counterfactuals, and LightGBM training and prediction.

LightGBM stays the real C++ library, linked through its C API (`lightgbm3-sys`, which bundles LightGBM **4.7.0**, the same version as the `lightgbm` Python wheel). Model files are interchangeable in both directions. Given the same data and parameters, Rust and Python train **identical trees**.

Every output is checked against the Python implementation by `kq-rs/parity_test.py`, and all of them are bit-identical: features, labels, codec bytes, predictions, trained models and export JSON. Only the floating-point metric sums differ, by ≤1e-14.

## What matters: the paths

There are three pipelines. The arrows show which code each step runs.

**1. Win-probability training** (`train_model.py`, `model_experiments/combined_li_qf/combined_scaling_experiment.py`)

```
CSV.gz ──encode_datasets.py / event_codec.encode_game──▶ .kqg (QF, LI, holdout)
.kqg ──interleave_dedup──▶ pool ──top-N minus holdout──▶ materialize_entries (drop_prob, seed)
     ──swap_teams (sym-aug)──▶ lgb.train(binary, num_leaves, num_trees) ──▶ .mdl
holdout .kqg ──materialize + sym-aug──▶ eval_metrics (standard, calibration, temporal, kq)
```

**2. Win-probability inference** (`export_predictions.py`)

```
CSV partitions ──replay (fast_materialize logic, copied)──▶ 52-feature rows
              + counterfactual rows (event deltas, egg / berry / snail grids)
              ──Booster.predict──▶ JSON timelines for the viewer
```

**3. Game-quality classifier** (`game_quality_classifier/`)

```
CSV.gz ──preprocess.parse_event (slow OO path)──▶ compute_quality_features (69/game)
       ──lgb.train(auc, early stopping)──▶ quality_model.mdl + tournament-anchored threshold.json
all shards ──score──▶ game_scores ──threshold──▶ quality_filtered/ (feeds path 1)
```

## The shared core

Both paths depend on one piece of logic: **replay a game's events into a game state, then vectorize that state into 52 features**. The Python code had four separate copies of it:

| Python copy | Used by | Notes |
|---|---|---|
| `preprocess.GameState` + `GameEvent.modify_game_state` | slow path, `--slow-and-verify` | OO, deep copies; also validates games |
| `fast_materialize._process_game` | CSV training path, `eval_metrics.evaluate` | flat lists, writes into buffers |
| `event_codec.walk_game_events` | codec path (the main training path) | decodes fast, but mutates the **slow** `GameState` objects, which is why it was no faster than the CSV path |
| `export_predictions._vectorize_game` | inference / export | copy of `_process_game` plus counterfactual hooks |

Rust has a single `State` struct with one `vectorize` function (`kq-rs/src/state.rs`), driven by two decoders: CSV events (`materialize_csv.rs`) and codec bytes (`codec.rs`). The export and both materializers share it.

The other shared pieces:

- **Map tables** (`map_structure_info.json` → berry-hole and maiden lookups for 4 maps × 2 orientations). These are compiled into the binary.
- **The codec format.** Per-game payloads are byte-identical. Packed files are read/written by the shared `kqg` crate (`.kqg` v2, legacy `.bin` v1 still read), the twin of `packed_games.py`.
- **Symmetry swap** (`swap_teams`) for augmentation and the symmetry-deviation metric.
- **LightGBM.** Training parameters and predict calls only, no custom objectives.
- **CatBoost (inference only).** The preferred model is CatBoost, which the Rust binary evaluates itself (`catboost.rs`, no CatBoost library): oblivious trees, `sigmoid(scale * sum(leaves) + bias)` in f64. It reads `<model>.kq.json`, written next to the `.cbm` by `python catboost_to_kq.py model.cbm`; that file also carries the berry-difficulty weights the model's 54 (or 60) features need, so `--model current_preferred_model.mdl` just works (the feature layout and weights are selected automatically). The preferred model takes 60 features: the 6 game-history columns (`history.rs`, port of `history_features.py`) are computed on the codec (`--bin`) path and in `export`; `--csv` refuses a history model. Training stays LightGBM-only. After retraining the CatBoost model re-run the converter; `tests/test_catboost_kq.py` fails if the JSON is stale. Predictions agree with CatBoost to ~1e-16 (not bit-identical, the sigmoid's last bit can differ); the export JSON is identical after 4-decimal rounding.

## What was left in Python

These are not on either path, or are one-off analysis:

- `preprocess.py`'s OO model, `--slow-and-verify`, and `train_model.validate_and_partition_data`. That is the slow validation path; the Rust parity test plays its role now.
- The ratings work (`compute_ratings.py`, openskill, the 62-feature layout with player `mu`s). It is an experimental variant and not in the preferred model.
- The re-sharding step of `apply_quality_filter.py`, which rewrites CSV partitions. It is pure I/O; `kq quality-score` produces the scores it consumes.
- The `--self-distill`, `--sweep` and `--param-sweep` modes of the quality trainer. The single run and bagged ensembles are ported, but self-distillation needs login counts that only the Python side loads.
- Notebooks, plots, `combat_value/`, `death_heatmap_analysis/`, `worker_state_values/`, `lockout_analysis/`, `ratings_viewer/`.

All outputs are standard `.npy`, `.mdl`, CSV and JSON files, so the notebooks keep working on Rust-produced data.

## Python quirks the port preserves

Bit-parity required reproducing some behaviour that looks accidental. It is kept deliberately, so existing models and experiments still compare like for like.

- **Negative worker indices wrap.** For queen PIDs 1 and 2, `(pid - 3) // 2 == -1`, so in Python a queen's `spawn` event sets `is_bot` on **worker 3** of that team. `state::py_index` reproduces Python's list indexing.
- **RNG consumption order.** `drop_state_probability` makes one `random.Random` draw per eligible state (rel_ts > 5s), from a single RNG shared across games. That includes games that are later discarded (an exception mid-game, or no victory). `pyrand.rs` is a bit-exact port of CPython's MT19937 seeding and `random()`. `codec::materialize_entries` keeps that sequential order: it runs in parallel by scanning games, making the RNG draws in order, then filling a preallocated buffer.
- **Rows for unknown event types.** The CSV path vectorizes a state before *every* non-skipped event, including event types it doesn't understand. The codec path drops those events when encoding. As a result the two paths produce slightly different row counts, and each port matches its own Python counterpart.
- **Codec timestamps** are rounded to centiseconds with Python's `round()`, which rounds half to even (`round_ties_even`).
- **Quality-feature parsing** follows `preprocess.parse_event`: a malformed event is dropped individually, games are grouped by *consecutive* `game_id`, and times are normalized to the first `gamestart` after a stable sort. Python crashes on a game with no `gamestart`; Rust skips that game with a warning.
- **Egg-inversion sampling** uses `np.random.RandomState(42).choice(n, k, replace=False)`. Numpy's legacy seeding and permutation are ported, so the same 5000 states get sampled.

## Layout and CLI

```
kq-rs/
  Cargo.toml          # lightgbm3-sys with OpenMP (without it LightGBM runs ~3x slower)
  parity_test.py      # pytest: Rust vs Python, bit-for-bit
  src/
    state.rs          # game state + 52-feature vectorizer + symmetry swap (the shared core)
    events.rs         # CSV(.gz) reading, SKIP_EVENTS, grouping
    materialize_csv.rs# fast_materialize
    codec.rs          # encoder, decoder/walker, parallel materialize_entries (packed file I/O via kqg/)
    kqg/              # .kqg/.bin packed games reader/writer; also libkqg.so (C ABI) for packed_games.py
    quality.rs        # 69 quality features
    export.rs         # export_predictions + counterfactuals
    catboost.rs       # CatBoost oblivious-tree evaluator (reads model.kq.json)
    winmodel.rs       # LightGBM-or-CatBoost model loader used by predict/eval/export
    lgb.rs            # LightGBM C API wrapper (Dataset, train w/ early stopping, predict, save)
    metrics.rs        # eval_metrics
    pyrand.rs         # CPython random.Random + numpy RandomState permutation
    ts.rs, maps.rs, npy.rs
```

```bash
cd kq-rs && cargo build --release --workspace   # kq + libkqg.so; first build compiles LightGBM (~2 min)
K=kq-rs/target/release/kq

# encode CSV -> .kqg (replaces encode_datasets.py per dataset)
$K encode --csv 'quality_filtered/gameevents_*.csv.gz' --out quality_filtered/encoded/all_games.kqg

# train the preferred-model recipe: QF+LI union, top 200k games, sym-aug, 100 leaves/100 trees,
# evaluated on the tournament holdout
$K train --bin quality_filtered/encoded/all_games.kqg logged_in_games/encoded/all_games.kqg \
   --holdout late_tournament_games/encoded/all_games.kqg --max-games 200000 \
   --symmetry-augment --leaves 100 --trees 100 --out model.mdl --metrics-json metrics.json

$K eval --model current_preferred_model.mdl --bin late_tournament_games/encoded/all_games.kqg --symmetry-augment
$K predict --model current_preferred_model.mdl --bin some.kqg --out preds          # preds_pred.npy, ...
$K materialize --bin some.kqg --drop 0.9 --seed 0 --out feats                       # feats_states.npy, ...
$K export --model current_preferred_model.mdl --chapters chapters.json --counterfactuals -o predictions/x.json

# quality classifier
$K train-quality --unfiltered 'unfiltered_partitioned/gameevents_[0-9]0[01].csv.gz' \
   --unfiltered-eval 'unfiltered_partitioned/gameevents_[0-9]0[23].csv.gz' \
   --logged-in 'logged_in_games/gameevents_0[0-3][0-9].csv.gz' \
   --tournament 'late_tournament_games/late_tournament_game_events.csv.gz' --bags 5
$K quality-score --model quality_cache/quality_model_bag*.mdl \
   --csv 'unfiltered_partitioned/gameevents_*.csv.gz' --out game_scores.csv --thresholds quality_cache/threshold.json
```

## Verification

`pytest kq-rs/parity_test.py` (11 tests, ~35s) runs on the benchmark set in `tests/` (3,000 games, 233k states):

| Check | Result |
|---|---|
| `tests/benchmark_expected.npz` (golden) | identical (golden is float64; Rust's float32 equals its rounding) |
| `fast_materialize`, drop 0 and 0.9 | bit-identical states, labels, game_ids, timestamps |
| `encode_csv_to_packed` | identical decoded games (zstd frames may differ by libzstd build) |
| `fast_materialize_from_codec`, drop 0 and 0.9/seed 7 | bit-identical |
| symmetry augmentation | bit-identical |
| `compute_quality_features` (69 cols) | bit-identical float64 |
| `Booster.predict` with a LightGBM model | bit-identical |
| CatBoost predict / eval / export with the preferred model | within 1e-12 (export JSON identical) |
| `lgb.train` on identical data | identical tree text, identical predictions |
| `eval_metrics` suites | equal to ≤1e-14; same egg-inversion sample |
| `export_predictions --counterfactuals` | identical JSON (290k lines over 40 games) |

The `train-quality` split is a seeded stratified shuffle, not sklearn's exact permutation, so quality *training* is equivalent but not bit-identical. Scoring with a given quality model is bit-identical.

## Performance

4-core container; Python numbers use the existing code paths.

| Task | Python | Rust |
|---|---|---|
| CSV → features, 3k games (`fast_materialize`) | 2.44s | 0.32s |
| CSV → `.bin`, 3k games | 0.98s | 0.17s |
| `.bin` → features, 3k games | 2.51s | 0.10s |
| quality features, 3k games | 6.0s | 0.20s |
| export with counterfactuals, 40 games | 4.0s | 0.49s |
| predict 233k states | 0.36s | 0.36s |
| **train run, 60k games** (materialize + sym-aug + 100×100 LightGBM) | **98s**, 4.5 GB peak | **36s**, 3.4 GB peak |
| ↳ materialize + sym-aug | 57s | 1.1s |
| ↳ LightGBM training | 41s | 35s |

The 60k-game set is the benchmark games replicated 20× under new IDs, because the real datasets aren't in the repo. Feature work is now ~1s even at that scale; LightGBM training is essentially the entire cost, and it runs the same code in both languages. The ~15% gap probably comes from Rust passing the contiguous float32 buffer straight to the C API without an intermediate copy.

## Next steps

- If notebooks need to drive Rust directly instead of going through `.npy` files, a PyO3 module (`kq.materialize_entries(...) -> np.ndarray`) is a small layer on top of the existing library.
- Port the quality-filter re-sharding (`apply_quality_filter.phase_reshard`) and `encode_datasets.py` orchestration, if the end-to-end refresh should run without Python.
- Multi-seed scaling sweeps would benefit from running several `kq train` processes at once. With materialization at ~1s, the old process-pool workaround for slow featurization is no longer needed.

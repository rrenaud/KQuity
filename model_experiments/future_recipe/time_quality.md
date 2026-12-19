# Training, prediction time and quality

[Comparison](#comparison) · [Methods](#methods) · [Limits](#limits)

## Comparison

All prediction timings below use pre-materialized features on an AMD Ryzen 9 9950X3D. Loss is mean per-game log loss in nats; lower is better. Quality numbers are the earlier held-out 2026 results, not the training benchmark's validation scores.

| Saved model | Tournament loss | Competitive loss | Casual loss | One state, 1 thread | 20k states, 1 thread | 20k states, 8 threads |
|---|---:|---:|---:|---:|---:|---:|
| Preferred LightGBM, 52 features | 0.511107 | 0.539065 | 0.538244 | 12.5 µs | 68.7 ms | 11.2 ms |
| Berry LightGBM, 100 trees | 0.509727 | 0.537349 | 0.536376 | 11.9 µs | 85.3 ms | 8.5 ms |
| XGBoost, 599 trees | 0.508215 | 0.536301 | 0.536518 | 87.0 µs | 107.1 ms | 10.2 ms |
| CatBoost, 599 trees | 0.508112 | 0.536228 | 0.533253 | 59.2 µs | 14.9 ms | 2.8 ms |
| CatBoost, 1,190 trees | 0.507352 | 0.535829 | 0.533947 | 62.1 µs | 17.2 ms | 3.0 ms |

Prediction figures are median of 100 calls for one state and five calls for 20,000 states, after a warm-up call. They include the normal Python prediction API overhead but exclude feature extraction and model loading. For batch throughput, CatBoost benefits from its symmetric-tree implementation; this is an observed result on these models, not a general guarantee.

Training on the matched 90% historical split took:

| Recipe | Fit time, 8 threads | Relative to berry LightGBM |
|---|---:|---:|
| Berry LightGBM, 100 trees | 11.2 s | 1× |
| XGBoost, up to 600 rounds | 64.6 s | 5.7× |
| CatBoost, 600-round point | 110.9 s | 9.9× |
| CatBoost, up to 1,200 rounds | 217.5 s | 19.4× |

The CatBoost timing run selected 1,172 trees by validation; the quality table uses the earlier saved 1,190-tree, 12-thread model. Minor differences in training configuration and model randomness mean these are representative times, not timings of the exact saved fit.

## Methods

Training times are measured on the same seed-0 symmetry-augmented 54-feature arrays, on 90% of the pre-cutoff games using eight CPU threads. XGBoost and CatBoost also score the same 10% validation subset at every round and use 40-round early stopping; the fixed 100-tree LightGBM does not run validation. The input-array preparation is outside the timed fit; each library's own dataset setup inside `fit`/`train` is included. The CatBoost 600-round point is elapsed time inside the 1,200-round run. The timing benchmark is a single run, so treat small differences as noise.

Source and data: `benchmark_tradeoffs.py`, `benchmark_inference.json`, and `benchmark_training.json`. Reproduce after the berry experiment builds its temporary training bin:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 ~/envs/kquity/bin/python model_experiments/future_recipe/benchmark_tradeoffs.py
```

## Limits

Only one model seed and one machine are timed. The LightGBM quality figures come from a fit using all historical training games, whereas CatBoost and XGBoost held 10% back; the timing run uses a common 90% fit for all three packages. These are not controlled architecture-only comparisons. The 2026 holdouts have been inspected repeatedly; estimates do not account for model selection and need confirmation on later games. Saved models with berry features need the same 54-feature inference path and weights. Single-state results measure the Python API; production integration and end-to-end event processing could change the practical tradeoff.

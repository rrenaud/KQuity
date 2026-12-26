# GRU speed options (train_rnn.py `--fast-data`, `--rnn-mode`, `--amp`, `--bucket`)

**Summary.** The phase-2 GRU (`train_rnn.py`, arm 2b: a GRU that learns a residual on the LightGBM teacher's logit)
spends its time in the GRU's forward and backward passes, which run one time step after another, so a training step
costs in proportion to the longest game in its batch. Four opt-in options (`gru_fast.py`, `train_rnn.fast_cfg`; all
off by default, which is the original path, bit-identical to main) make it 4.6x faster on the AMD W7900 and up to 13x
on the RTX 4090. The fastest settings differ by card:

- **RTX 4090 (CUDA):** `--rnn-mode padded --amp fp16` is 4x faster with the same random batches as now (120 -> 30 ms
  per step), so batch composition and early stopping are unchanged.
- **W7900 (ROCm):** the padded GRU only pays off with length bucketing (`--bucket 64`, 303 -> 65 ms per step), and
  bucketing hurt validation loss in a 3-seed check (below). Without bucketing nothing tested here was a clear win on
  the W7900.

[Options](#options) · [Speed](#speed) · [Quality check](#quality-check) · [Files](#files)

## Options

| flag | what it does |
|---|---|
| `--fast-data 1` | keeps the split's arrays on the GPU (`gru_fast.GpuGames`), so a batch is a few gathers instead of numpy indexing and a host-to-device copy. Saves ~3 ms per step. Refuses runs with intent, rates or heat sidecars. |
| `--rnn-mode packed` | the original packed GRU, with the batch padded by one scatter instead of 256 `torch.split` pieces |
| `--rnn-mode padded` | runs the GRU over the zero-padded batch without packing. A GRU is causal, so outputs at real states are the same (padding only follows them). |
| `--amp fp16` / `bf16` | autocast for training and prediction (fp16 with a GradScaler). Logits move by ~2e-4 (fp16) or ~1e-3 (bf16). |
| `--bucket k` | cuts batches from length-sorted chunks of k batches and shuffles the batch order, so a batch holds games of similar length |

## Speed

`bench_gru.py`, arm 2b, hidden 256, 2 layers, 256 games per batch; ms per training step (forward, backward,
optimizer). "Fill" is the share of padded GRU steps that are real states.

| config | W7900, n25000 | RTX 4090, n10000 | fill |
|---|---|---|---|
| original path | 303 | 124 | 0.27 |
| padded | 814 (noisy first sweep) | 45 | 0.27 |
| packed + fp16 | 391 (noisy first sweep) | 71 | 0.27 |
| padded + fp16 | 674 (noisy first sweep) | 30 | 0.27 |
| padded + fp16, bucket 4 | 160 | 16 | 0.51-0.56 |
| padded + fp16, bucket 16 | 86 | 10 | 0.84-0.85 |
| padded + fp16, bucket 64 | 65 | 9 | 0.96-0.97 |

W7900 rows marked "noisy first sweep" come from `sweep1_n25000.json`. Another process was using the GPU then (the
original path measured 311-495 ms), so treat them as rough; the other W7900 rows are from `sweep2_n25000.json`.

## Quality check

Arm 2b on the n25000 cache with the tuned hyperparameters of `runs/scale_n25000_std_gru` (lr 8.37e-4, wd 7.99e-3,
dropout 0.047, 11 epochs, patience 5), seeds 0-2. Validation log loss in milli-nats, lower is better. Run on the
W7900, 2026-12-26 03:00-03:20 PST (`scripts/gruopt_quality_n25000.sh`, before the branch was rebased on main; the
same option code).

| path | s0 | s1 | s2 | mean |
|---|---|---|---|---|
| original (`scale_n25000_std_gru`) | 562.80 | 565.64 | 563.39 | 563.94 |
| original, rerun (`gruopt_base_n25000`) | 562.80 | | | |
| padded + fp16 + bucket 64 (`gruopt_fast_n25000`) | 565.32 | 563.49 | 565.29 | 564.70 |
| padded + fp32 + bucket 64 (`gruopt_b64fp32_n25000`) | 565.32 | 565.54 | 565.40 | 565.42 |

fp16 matched fp32 (seed 0: 565.318 vs 565.317). Bucketing made validation loss noisier between checks, and early
stopping ended most bucketed runs after 300-600 steps instead of ~2000. Padded + fp16 with random batches (the 4090
setting) was checked later on the 200K pool: same loss as the original path on all 3 seeds, while bucket 64 cost about
2.4 mn there (`cuda_quality_cv_n200000_f0.json`). Picks per card: [GPU_CONFIGS.md](../GPU_CONFIGS.md).

## Files

- `sweep1_n25000.json`, `sweep2_n25000.json`: W7900 timings; `cuda_n10000.json`: RTX 4090 timings
- `cuda_quality_cv_n200000_f0.json`: RTX 4090 loss and time per fold, 3 seeds
- `gpuq/`: gpuq manifests (command, git commit, times) and stdout of the W7900 sweeps and quality run, and the 4090
  test + benchmark run
- `../run_evals/gruopt_*`: per-seed configs and validation curves of the quality check
- tests: `../tests/test_gru_fast.py` (CPU; on a GPU also fp16/bf16 training, and on NVIDIA a TF32-off exact check)

# GRU training: which settings for which GPU

[Quick picks](#quick-picks) · [RTX 4090](#rtx-4090-prune-cuda) · [W7900](#w7900-beast-rocm) · [Settings that behave differently](#settings-that-behave-differently) · [Not tested](#not-tested)

Measured 2026-12-26. Log loss is in milli-nats per state (mn), lower is better. Timings on the two cards come from
different models and data unless a table says otherwise, so compare rows within a table, not across tables.

There are two trainers:

- `train_rnn.py` is the original, with opt-in speed flags (`gru_fast.py`). It supports every arm and auxiliary, on both cards.
- `train_gru_fast.py` is a separate, faster trainer for arm 2a only (with the next-event, intent and game-end
  auxiliaries and the cross-game memory of [SESSION_MEMORY.md](SESSION_MEMORY.md)). It has only been run on NVIDIA.

## Quick picks

| GPU | goal | use |
|---|---|---|
| RTX 4090 | sweeps, 5-fold runs, session memory | `train_gru_fast.py` (default `--micro 2`) |
| RTX 4090 | same loss as the original trainer | `train_rnn.py --rnn-mode padded --amp fp16` |
| W7900 | same loss as the original trainer | `train_rnn.py` with no speed flags |
| W7900 | speed, if some loss is acceptable | `train_rnn.py --fast-data 1 --rnn-mode padded --amp fp16 --bucket 64` |

## RTX 4090 (prune, CUDA)

One fold of the 200K-game pool (`cv_n200000`, fold 0, arm 2a, hidden 512, 3 layers, 2 epochs), seeds 0-2:

| trainer | test loss, mean of 3 seeds | seconds per fold |
|---|---|---|
| `train_rnn.py`, no flags | 568.23 | 650-680 |
| `train_rnn.py --rnn-mode padded --amp fp16` | 568.23 | 240-265 (busy machine) |
| `train_rnn.py --rnn-mode padded --amp fp16 --bucket 64` | 570.67 | 117-149 (busy machine) |
| `train_gru_fast.py` (`--micro 2`) | 568.48 | 53; 105 on the busy machine |
| `train_gru_fast.py --micro 8` | 568.33 | 139 |

"Busy machine" rows ran while other jobs kept the load near 28; compare them only with each other. Data:
`bench/cuda_quality_cv_n200000_f0.json`.

- **Padded + fp16 loses nothing.** Each seed is within 0.01 mn of the original trainer, because the batches are the same.
- **Do not use `--bucket 64` here.** It costs about 2.4 mn, and `train_gru_fast.py` is at least as fast.
- `train_gru_fast.py` also buckets by length, but mixes `--micro` length groups in every step and sizes batches by
  states, not games. With one group per step (`--micro 1`) it costs about 0.9 mn; with two, about 0.25 mn.
- **`--fast-data 1` does not work on the 200K pool.** It refuses caches that have intent labels, even when no
  auxiliary uses them. With that check bypassed it ran out of memory: each of the train, early-stopping and test views
  puts its own copy of the whole pool (7.4 GB of features) on the card. It saves only about 3 ms a step.

## W7900 (beast, ROCm)

Arm 2b on 25K games, hidden 256, 2 layers (`bench/README.md`). Validation loss is the mean of seeds 0-2:

| `train_rnn.py` flags | ms per step | validation loss |
|---|---|---|
| none | 303 | 563.94 |
| `--fast-data 1 --rnn-mode padded --amp fp16 --bucket 4` | 160 | not run |
| `--fast-data 1 --rnn-mode padded --amp fp16 --bucket 16` | 86 | not run |
| `--fast-data 1 --rnn-mode padded --amp fp16 --bucket 64` | 65 | 564.70 |

- **Padding needs bucketing on this card.** On random batches the padded GRU was slower than the packed one (814 vs 497
  ms in a noisy sweep), the opposite of the 4090.
- **Bucketing is the only clear speedup found.** Its cost here, 0.8 mn on average, is within the spread between seeds.
  Validation loss was noisier between checks, and early stopping ended most bucketed runs early.

## Settings that behave differently

| setting | RTX 4090 | W7900 |
|---|---|---|
| padded GRU, random batches | about 2.7x faster than packed | slower than packed |
| length bucketing | optional | needed for any clear speedup |
| fp16 | faster, same loss | faster with bucketing (104 to 65 ms), same loss on the one seed compared |
| bf16 | as fast as fp16 in `train_rnn.py`; slower than fp32 in `train_gru_fast.py` (one 3-layer cuDNN call, PyTorch 2.10) | as fast as fp16 |

## Not tested

- `train_gru_fast.py` on the W7900. Its batching keeps nearly all states real at a much smaller loss than `--bucket 64`
  had on the 4090, so it is the first thing to try there. The code calls only standard PyTorch, but the fused optimizer and
  3-layer GRU call are unchecked on ROCm.
- `--bucket 4` or `16` for loss, on either card.

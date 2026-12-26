# state_seq: leaf-distilled state-sequence win-probability models

[Status](#status) · [Files](#files) · [Running it](#running-it) · [Phase 0 numbers](#phase-0-numbers) · [Implementation notes](#implementation-notes)

Implements [PLAN.md](PLAN.md): per-state MLPs distilled from the LightGBM teacher (Phase 1), then GRUs over each game's state sequence, including a model that is residual on the frozen teacher (Phase 2).

## Status

- **Phase 0 (data, teacher, eval harness): done at full scale** (200K train, 10K val, OOF teacher) on Beast; numbers below. The teacher matches the expected range, so the stop rule does not trigger.
- **Phase 1 and Phase 2 code: done, smoke-tested only.** All arms (1a–1f, 1g, 2a–2d) ran on the 2K-game cache on CPU. Those numbers are not results: the student models saw 1% of the planned data. The real runs need the full 200K-game build and the RTX 4090 box. Per the stop rules, post the Phase 1 table for review before running Phase 2 at scale.
- Phases 3 and 4 are not implemented. Both are conditional on Phase 2's gate.

## Files

| file | what |
|---|---|
| `build_data.py` | Splits, per-state memmapped `.npy` arrays, teacher targets (Phase 0 steps 1–2) |
| `teacher.py` | Teacher loading and asserts, `teacher_logit` / `leaves` / `contrib`, sum-identity check, split thresholds for PLE, cross-fitted (OOF) teacher |
| `evaluate.py` | Log loss (milli-nats), accuracy, ECE, game-time buckets, paired game bootstrap vs reference arms; writes `results_<tag>.{txt,json}` |
| `train_mlp.py` | Phase 1: arms 1a–1g, inputs `std` / `ple-q` / `ple-t`, lambda sweep on val |
| `train_rnn.py` | Phase 2: arms 2a–2d, packed GRU over whole games, Phase 2 gate check |
| `gru_fast.py` | Opt-in speed flags of `train_rnn.py` (padded GRU, autocast, length bucketing); benchmarks in `bench/` |
| `train_gru_fast.py` | Separate fast NVIDIA trainer for arm 2a |
| [GPU_CONFIGS.md](GPU_CONFIGS.md) | Which trainer and flags to use on the RTX 4090 and the W7900 |
| [SESSION_MEMORY.md](SESSION_MEMORY.md) | Cross-game memory: `session_memory.py`, `build_session_stats.py`, `session_history_curve.py` |
| `test_state_seq.py` | Teacher sum identity, holdout exclusion, symmetry round-trip, virtual swap, pack/unpack, GRU causality, residual-at-init, PLE |

Caches go to `state_seq/cache/` and per-run predictions and checkpoints to `state_seq/runs/<tag>/`. Both are gitignored.

## Running it

```
cd kq-rs && cargo build --release --workspace && cd ..   # fast .kqg decoding
python state_seq/build_data.py --max-games 5000          # quick end-to-end build (train 5K, val 250)
python state_seq/build_data.py --oof                     # full: train 200K, val 10K, + cross-fitted teacher
python state_seq/teacher.py check                        # sum identity on 10K random train states
python state_seq/evaluate.py                             # Phase 0 table -> results_phase0.txt
pytest state_seq/test_state_seq.py

# Phase 1 (one tag per input encoding)
python state_seq/train_mlp.py --arms 1a,1b,1c,1d,1e,1f --input std   --seeds 0,1,2 --sweep
python state_seq/train_mlp.py --arms 1a,1b,1c,1d,1e,1f --input ple-t --seeds 0,1,2 --sweep
python state_seq/train_mlp.py --arms 1g:1c --input ple-t --seeds 0,1,2 --lambdas <best 1c lambda>
#   -> results_phase1_<input>.txt; confirm any winner on tourn_old and with --seeds 3,4

# Phase 2 (after Phase 1 review)
python state_seq/train_rnn.py --arms 2a,2b,2d --input ple-t --aux 1c --aux-lambda <lambda> --seeds 0,1,2
python state_seq/train_rnn.py --arms 2c --input ple-t --trunk 'state_seq/runs/phase1_ple-t/1c_lam<lambda>_s{seed}.pt'
python state_seq/train_rnn.py --arms 2b --hidden 512 --tag phase2_ple-t_h512   # capacity check for the Phase 3 gate
```

Data is found under the repo (symlinked data dirs, as in `CLAUDE.md`) or in a sibling `../KQ_hivemind_data` clone. LightGBM always gets `num_threads = min(cpus, 16)`.

## Phase 0 numbers

From `results_phase0.txt`, full-scale build on Beast (2026-12-17, ~4 min with the native decoder and the OOF teacher).

| split | games | states | states/game mean | p99 | max | teacher log loss (mn) | acc | ECE |
|---|---|---|---|---|---|---|---|---|
| tourn2026 | 1,231 | 244,726 | 198.8 | 609 | 929 | **560.14** | 69.45% | 1.51% |
| tourn_old | 693 | 161,203 | 232.6 | 700 | 1,374 | **566.85** | 69.03% | 3.62% |
| train (top 200K QF games) | 200,000 | 33,915,162 | 169.6 | 489 | 1,362 | | | |
| val (next 10K) | 10,000 | 1,304,097 | 130.4 | 331 | 743 | 562.68 | 69.88% | 1.02% |

- **Acceptance:** `leaf_game_rep/results_downstream.txt` has 560.9–561.4 (tourn2026) and 565.6–567.5 (tourn_old) for retrained preferred-recipe models, so the teacher's numbers are in range. Those were fresh models, not `current_preferred_model.mdl`, which explains the ~1 mn difference.
- **Full-scale sizes:** the top QF games are shorter than the first 2K suggested (169.6 vs 311 states/game), so train is 33.9M states (67.8M with swaps) and the whole cache is 41 GB.
- **Cross-fitted teacher** (mean of 5 fold models on eval): 560.65 on tourn2026 (+0.51 [-0.25, +1.28] vs teacher), 566.21 on tourn_old (-0.64 [-1.70, +0.36]). Indistinguishable from the teacher.
- **Throughput (W7900, ROCm):** one Phase 1 epoch over 67.8M states at batch 8,192 is ~51 s, so a 10-epoch MLP run is under 10 minutes.
- **Holdouts:** 1,893 holdout games are in `quality_filtered/` itself. They are dropped before the top-200K cut, and their absence from train and val is asserted.
- **Sum identity:** exact leaf-value lookup matches `predict(raw_score=True)` to 4e-15. LightGBM folds the initial score into tree 0, so `INIT_SCORE = 0`. The stored float16 `contrib` sums to within 3.3e-4 (max) of the logit.

## Status 2026-12-17 (handoff)

Superseded by [HANDOFF.md](HANDOFF.md) (2026-12-18). The notes below are kept for the cache-rebuild steps.


- **Full-scale sanity** (`results_sanity_{std,ple-t}.txt`): every Phase 1 arm runs at 200K games; 1 epoch, 1 seed, all within about ±1.7 mn of the teacher. Not a result.
- **Scaling, untuned students** (`results_scaling_std.txt`, `scaling_std.png`, 2K/5K/10K games, 3 seeds, vs a val-tuned size-matched LGB): at 2K, labels-only 1a is +13.6 mn on tourn2026 and the distilled arms close it to parity; from 5K, 1a is about at parity. tourn_old does not confirm the small tourn2026 wins.
- **Protocol flaw in those runs, now fixed in code** (`curves.py` flags it): at small N the MLPs overfit within 1-2 epochs, but val was checked once per epoch and the cosine schedule ran over 72-360 epochs, so lr never decayed and the "best" was an epoch-1 snapshot. Now evals are 4x per epoch, the default schedule is 4-16 epochs (`scaling.epochs_for`), and `tune.py` searches `max_epochs`. **Rerun the scaling and tuning jobs before drawing conclusions.**
- **In flight on Beast** when this was written: an in-process Bayesian HP search (`hpsearch.py`, uncommitted) and an agent-driven Optuna-MCP search (`optuna/`, skill `.claude/skills/state-seq-trial`), both at N=2K. Their results land in `results_hpsearch_n2000_std.*` and `optuna/REPORT.md`.
- **On a new machine:** run `cargo build --release --workspace` in `kq-rs`, `python state_seq/build_data.py --oof` (~4 min) and `python state_seq/scaling.py build --n 2000,5000,10000,25000 --oof` (~7 min). Caches and runs are gitignored. LightGBM must be 4.7.0. Outside Beast/Prune there is no gpuq, so drop the `gpuq submit` wrapper.

## Hyperparameter tuning

`tune.py` (and `scaling.py tune`) tunes the students on val only, because the LightGBM baseline is tuned per data size. Stage A is a trunk random search on 1a (lr, weight decay, dropout, width, depth). Stage B sweeps lambda (alpha for 1s) × lr multiplier per arm. Stage C reruns each best config with 3 seeds.

**To do:** fact-check this hand-rolled sweep later against a dedicated hyperparameter sweeper, such as Optuna/TPE with pruning or a W&B sweep, using the same val objective. Does a proper search find materially better configs, and do the arm rankings hold? Until then, treat arm gaps of about 1 mn as possibly tuning-dependent.

## Implementation notes

Choices the plan left open, or places where it was adjusted:

- **tourn2026 source.** Per the plan, this uses `leaf_game_rep/cache/fresh/tourn2026.csv.gz` through `fast_materialize` after `drop_unknown_map_games`, which is 1,231 games. The CSV is rebuilt from `unfiltered_partitioned/` if missing. The codec file `late_tournament_games_2026/encoded/wide_gt7teams_last10.kqg` is **not** equivalent: the CSV parser fails 8 games the codec keeps, 1 game is CSV-only, and 28 states differ on the 1,230 shared games. Codec log loss on its 1,238 games is 559.64 vs 560.14. It is used only as a fallback, and `cache/meta.json` records which source was used.
- **Symmetry is virtual.** Train features are stored once. Index `i >= n` is `swap_teams` of state `i - n`, computed on the fly. The teacher outputs for swapped states are recomputed (`*_swap` arrays), not negated, because the teacher is only approximately antisymmetric.
- **Auxiliary targets are z-scored** per dimension with train statistics, so one lambda grid {0.1, 0.3, 1.0} fits every regression arm.
- **1g** supports the 1b and 1c targets only. OOF leaf indices (1d–1f) are not comparable across the 5 fold models, which have different trees.
- **OOF teacher.** Each fold model uses the preferred recipe (90% state drop, symmetry augmentation, 100 leaves × 100 trees, default LightGBM params) on the other 4 folds (game-level split). Val and the eval splits get the mean of the 5 fold models. This is also 2d's base at eval time.
- **PLE.** For `ple-t`, the bins are the teacher's split thresholds, capped at `--ple-bins` (32) per feature and evenly spaced in the sorted threshold list. Features that are never split on pass through standardized.
- **Early stopping** checks val log loss every `--eval-steps` steps (or every epoch, if that is shorter) with patience 5, under a cosine schedule over `--max-epochs`.
- **GRU training** uses gradient clipping at 1.0 and the same AdamW settings as Phase 1. The plan does not specify these.

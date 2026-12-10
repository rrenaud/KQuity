# Migration: packed games v1 `.bin` → v2 `.kqg` (2026-12-09)

## What changed

- **New default format.** Every encoded game dataset is now a `.kqg` file (packed games v2): columnar, zstd level 19, chunks of 4096 games. The full spec is in the `packed_games.py` docstring; the Rust twin is `kq-rs/kqg`.
- **One loader.** All reads and writes go through `packed_games.py` (`read_packed_games`, `load_games`, `read_game_ids`, `write_packed_games`). `event_codec` re-exports these. Don't parse the bytes yourself.
- **Lossless.** A `.kqg` decodes to exactly the same `(game_id, payload bytes)` pairs as the old `.bin`. The per-game payload encoding (`event_codec.py`) is unchanged; only the container changed.
- **Writers emit `.kqg`:** `encode_datasets.py`, `kq encode` (`kq-rs`), `build_fresh_holdout.py` and `temporal_quality/`. Readers' default paths point at `.kqg`.

## The old `.bin` files are gone from KQ_hivemind_data

- The `all_games.bin` files were deleted and **purged from the data repo's git history** with `git filter-repo`, then force-pushed. `main` is now at `4c0ba46`.
- **Every commit hash in KQ_hivemind_data changed.** Other clones must re-clone or run `git fetch && git reset --hard origin/main`.
- The `.bin` → `.kqg` fallback in `packed_games` still works for old local caches, but the data repo no longer ships any `.bin`.
- A local copy of the history from before the purge is at `/home/rrenaud/projects/KQ_hivemind_data-backup-pre-bin-purge-20261209.git`.
- GitHub's LFS storage still holds the old `.bin` objects. Freeing it means recreating the repo or asking GitHub Support.

| Dataset (`<dir>/encoded/`) | `.bin` | `.kqg` |
|---|---|---|
| `logged_in_games/all_games` | 110.8 MB | 70.0 MB |
| `quality_filtered/all_games` | 144.0 MB | 90.8 MB |
| `late_tournament_games/all_games` | 526 KB | 331 KB |
| `late_tournament_games_2026/all_games` | 96 KB | 63 KB |
| `late_tournament_games_2026/wide_gt7teams_last10` | 799 KB | 508 KB |

The `.kqg` files are 37% smaller and are stored as plain git files, not LFS: each is under GitHub's 100 MB limit.

## Performance

- **Build the Rust decoder** with `cd kq-rs && cargo build --release --workspace`, which produces `libkqg.so`. Without it `packed_games` falls back to numpy, which takes 0.4–0.6 s per large file instead of about 0.03 s.
- **List of games** (`read_packed_games`): about the same speed as `.bin`. Building the Python objects dominates.
- **Flat arrays** (`load_games`): 3–4× faster than `.bin`.
- **Game ids only** (`read_game_ids`): decompresses only the id column.
- **Writing:** about 6 s for the 110 MB dataset at zstd level 19, where `.bin` was near disk speed. The file can't be appended to; adding games means rewriting it.
- **Random access to one game:** decompresses its whole 4096-game chunk.
- `benchmark_packed_games.py` reproduces these numbers.

## Verification

- **Real files:** `tests/test_packed_games_real.py` checks all five files, 502k games, for identical ids, order and payload bytes against a verbatim copy of the v1 reader. It runs under the Rust decoder, the numpy decoder and the streaming reader.
- **Downstream outputs:** identical from `.bin` and `.kqg` input on samples, for feature building, combat_value, the death-heatmap loader and `kq materialize`.
- **Not run end to end:** the temporal_quality, player_ratings, scene_ablation, model_experiments and berry scripts. Only their default paths changed.
- **No checksums:** zstd frames have none, so a flipped bit inside a frame isn't guaranteed to be caught; v1 had no checksum either. Truncation, bad counts and unknown versions are rejected.

## To-do / known breakage

- **Branch `openevolve`:** `model_experiments/td_targets/td_experiment.py` and other `openevolve`-only code still point at `all_games.bin` paths, which no longer exist. Rebase or merge onto `game-encoding-v2`, then switch those paths to `.kqg`.
- **Notebooks** still reference `.bin` paths.
- **`KQuity-tq` checkout:** its uncommitted `refresh_derived_datasets.sh` and `merge_hivemind_export.py` may still write `.bin`. Update them before the next export merge.
- **Converting a stray old file:** `python packed_games.py convert X.bin`.

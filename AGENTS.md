# KQuity

Win-probability model for Killer Queen (arcade), trained on game event streams.

Two classifiers:
- **Win-probability model**: Partial game state → P(gold wins). Uses 52 in-game features (berry counts, snail position, kills, etc.) extracted at each event during a game.
- **Game quality classifier**: Full game event stream → is this a competitive game? Uses 69 hand-crafted heuristic features over the entire game. Trained on logged-in games as positives, unfiltered games as negatives. Tournament games anchor the threshold. Used to filter training data for the win-probability model.

## Preferred model

`current_preferred_model.mdl` points to the CatBoost-60 model at `models/catboost_nl90/model.cbm` (2026-12-20; see its README, recipe `model_experiments/history_nl90/build_nl90.py`). It needs 60 features: the standard 52, the two berry-difficulty counts using the exact weights in `models/catboost_nl90/berry_weights.json` (identical to `models/catboost_599/berry_weights.json`, not refit), and 6 game-history columns from `history_features.py` (per team: a 90 s EMA of upgrades destroyed, seconds since the team last killed a warrior and the queen; selected by 5-fold CV in `state_seq/history_cv.py`). Use `win_model.load_win_model`, and pass its `berry_difficulty`, `berry_weights` and `history` to the packed-game materializer (`materialize_entries(..., history=True)`); the CSV `fast_materialize` path cannot compute the history columns. The generic `berry_difficulty_weights.json` was fitted separately and is not interchangeable. For prediction exports use `ebm_model.load_win_model`, which supports CatBoost, LightGBM, and EBM. Berry what-if ranges enumerate open holes; `cr` contains Blue-perspective min/max changes. For held-out predictions with prod-like behavior use `models/catboost_nl90_cv/` (5 copies of the same recipe, `fold{k}` trained without `game_id % 5 == k`; `win_model.load_cv_win_models` + `predict_held_out`). Older models are kept: `models/catboost_berryfix` (CatBoost-54 on the fixed `berries_avail` feature, preferred 2026-12-19 to 2026-12-20, with its folds in `models/catboost_berryfix_cv/`), `models/catboost_599` (pre-fix feature) and the LightGBM `combined_li_qf/qf_200k_symaug_100l_100t.mdl` (pre-fix; `state_seq` is pinned to it because its caches were built from it) and `..._berryfix.mdl` (fixed-feature LightGBM-52).

## Data

Prefer the packed games files (`.kqg`) over raw `.csv.gz`. Read and write them only through `packed_games.py` (`read_packed_games`, `load_games`, `write_packed_games`; also re-exported by `event_codec`). `.kqg` (v2) is columnar and zstd-compressed, ~37% smaller than the legacy `.bin` (v1). The legacy `.bin` files are still readable: the format is detected by magic, and a `.kqg` path falls back to its `.bin` sibling when only that exists. For fast decoding, build the Rust decoder (`cd kq-rs && cargo build --release --workspace`, which produces `libkqg.so`). Without it, `packed_games` falls back to numpy, which is ~10x slower to load. `python packed_games.py convert X.bin` re-encodes a legacy file. KQ_hivemind_data no longer ships any `.bin` (purged from its history on 2026-12-09); see `docs/kqg_migration.md`.

- `quality_filtered/encoded/all_games.kqg` — Best dataset for experiments. Games passing the quality classifier (score >= 0.4557, 5-bag ensemble, rebuilt 2026-12-09), sorted by quality score descending.
- `logged_in_games/encoded/all_games.kqg` — Games with at least one logged-in player, sorted by login count.
- `late_tournament_games/encoded/all_games.kqg` — Holdout tournament games for evaluation.
- `unfiltered_partitioned/` — Full unfiltered CSV dataset (all games, including anonymous). Use only when you specifically need the complete population or raw CSV access. Its `game.csv` `player_count` is **not** the number of people playing: about 55% of games with `player_count` 0–6 have 10 active players. For lobby size, use `active_player_count` from the quality features (see `mixture_quality/README.md`).
- `tests/` — Benchmark game events for unit tests.

To re-encode from CSV: `python encode_datasets.py`

## Key modules

- `packed_games.py` — Packed games files (.kqg v2 / legacy .bin v1): the one shared reader/writer; format spec in its docstring. Rust twin: `kq-rs/kqg`.
- `game_version.py` + `game_versions.json` — Game version ids stored in bits 3-7 of every encoded game's header byte (0 = unknown/legacy). Never mask the header yourself; use `unpack_header`. The table is append-only (ids are baked into datasets). The version sets per-version constants: Dusk has 60 berries from 20.11 on, 66 before (`total_berries`); Day/Night/Twilight did not change. The version is on `GameState.version_id` / Rust `State.version_id` but is not a model feature. Rust twin: `kq-rs/src/game_version.rs`. `retag_game_versions.py` adds versions to datasets encoded before this existed (done for all datasets in KQ_hivemind_data, 2026-12-18); new encodes get them automatically.
- `event_codec.py` — Compact binary codec for game events. Use `materialize_entries()` or `fast_materialize_from_codec()` to go from binary → numpy features.
- `fast_materialize.py` — CSV events → numpy feature matrix (52 features). Use for raw CSV files only.
- `preprocess.py` — Slow OO path with GameEvent classes. Used for verification and event-level operations.
- `train_model.py` — Training pipeline: partition data, materialize features, train LightGBM.
- `symmetry.py` — Blue/Gold team swap for data augmentation.
- `seat_roles.py` — Worker seat roles (own / opponent hive side × outside / inside on the cabinet) from pid and `gold_on_left`, and the correct per-seat team swap. Use it for anything per seat; seat names alone mix up the snail seat and the early-warrior seat. Evidence: `state_seq/SEAT_ROLES.md`.
- **Berry difficulty (opt-in, 54 features)** — `berry_difficulty=True` in `fast_materialize` / `materialize_entries` / `fast_materialize_from_codec` (Rust: `--berry-difficulty`) appends `[52]` blue and `[53]` gold difficulty-adjusted berry counts: 12 minus the summed weights of the team's empty holes, per-hole weights in `berry_difficulty_weights.json` (last-hole wait, mean 1 per map; see `berry_slot_analysis/difficulty_feature.py`). Off by default, so 52-feature models are unaffected.
- **Game history (opt-in, 60 features)** — `history_features.py`; `history=True` in `materialize_entries` / `fast_materialize_from_codec` (needs `berry_difficulty=True`) appends `[54:60]`: `uplost_ema90_{b,g}`, `since_kill_soldier_{b,g}`, `since_kill_queen_{b,g}`, from events before the state only, anchored at the previous event's time. `export_predictions.py` and the Rust codec/export paths (`kq-rs/src/history.rs`) compute them too; `symmetry.swap_teams` swaps the pairs.

## Quality classifier lessons (from `model_experiments/rating_based_quality_experiments.md`)

- **Login count is the dominant positive signal.** >=9 logins is the sweet spot. Player skill ratings add nothing beyond what login count already captures.
- **Self-distillation works.** Use the existing classifier to prune bottom 10% of positives and cherry-pick high-scoring 8-login games. Both improve training signal.
- **More data only helps if it's clean.** Adding 2K cherry-picked 8-login games helps; adding 4K (dipping into lower quality) hurts. Adding quality-filtered games (circular) doesn't help.
- **Bagged ensembles are free.** Train multiple models with 80% bootstrap bagging + different seeds, average predictions. Strictly better than any single model at no extra cost.
- **Always validate with multiple seeds.** Seed variance on unf@95% is +/- 0.4-0.6%. Any claimed improvement under ~1pp needs multi-seed confirmation.

## Writeup conventions

Writeups (`.md` analysis documents) should include a linkable table of contents near the top. Use GitHub-flavored markdown anchor links: `[Section Name](#section-name)` with `·` separators.

## Times

Always give times in US Pacific time (`America/Los_Angeles`, PST/PDT), in messages, writeups and logs meant for people: job starts, ETAs, file timestamps. Convert UTC sources (e.g. `gpuq show`'s `started_at`, `date -u`) before reporting them, e.g. `TZ=America/Los_Angeles date -d 2026-12-21T22:05:16Z`.

## Keep data from GPU runs

GPU time is expensive and disk is cheap. Save about 1 MB of metadata, logs and evaluation data for each hour of GPU time, so later analyses (intervals, splits by map or player, new metrics) can run without a rerun. Go up to tens of MB when that's what makes the analysis possible. Keep it at a reasonably coarse level: per game, per replicate or per player sums, not every state. Save:

- the exact command, config, seeds, git commit and Pacific start and end times;
- the training and evaluation curves, not only the best value;
- per-unit evaluation sums (per game, fold, map or player) as well as the totals, so results can be resampled and re-split;
- learned artifacts that are cheap to keep, such as embeddings for each bootstrap replicate.

Write results incrementally (after each replicate or epoch), so a cancelled or partial run is still usable. Name smoke-test outputs differently from full runs (for example `_limit<N>`), so a smoke test never overwrites real results.

## Plot preferences

Use `fill_between` for variance shading (mean +/- std band) on scaling plots, not just error bars. The translucent background bands make it easier to see overlap and separation between curves.

## VS Code

When opening notebook files in VS Code, pass the repo root as the workspace directory so that relative imports and data paths resolve correctly: `code <repo-root>/ <file>`.

## Git worktrees

When creating a new git worktree, symlink the large data directories that are not tracked in git:

```
ln -s /home/rrenaud/KQuity/unfiltered_partitioned worktree_path/unfiltered_partitioned
ln -s /home/rrenaud/KQuity/quality_filtered worktree_path/quality_filtered
ln -s /home/rrenaud/KQuity/logged_in_games worktree_path/logged_in_games
ln -s /home/rrenaud/KQuity/late_tournament_games worktree_path/late_tournament_games
ln -s /home/rrenaud/KQuity/model_experiments worktree_path/model_experiments
```

## Rust port (`kq-rs/`)

`kq-rs/` is a Rust rewrite of both paths (codec, 52-feature materialization, 69 quality features, symmetry, eval metrics, export with counterfactuals) with LightGBM linked through its C API (same 4.7.0 engine as the Python wheel, interchangeable `.mdl` files) and a built-in CatBoost evaluator for the preferred model (it reads `model.kq.json`, produced by `python catboost_to_kq.py models/catboost_nl90/model.cbm`; re-run after retraining; the 60-feature model's history columns are computed on the `--bin` codec path and in `export`, not on `--csv`). Outputs are bit-identical to the Python pipeline; see `docs/rust_port.md`. Build with `cd kq-rs && cargo build --release`, then run `kq-rs/target/release/kq --help`. If you change feature logic on either side, run `pytest kq-rs/parity_test.py`; it fails on any drift.

## Running tests

```
pytest tests/
pytest symmetry_test.py
pytest kq-rs/parity_test.py   # Rust vs Python parity (builds kq-rs first)
```

## Training

```
python train_model.py                    # standard training
python train_model.py --symmetry-augment # with 2x symmetry augmentation
python train_model.py --slow-and-verify  # cross-check fast vs slow path
```

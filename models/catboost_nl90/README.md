# Preferred CatBoost win model with game-history features (CatBoost-60, "Nl90")

The model `current_preferred_model.mdl` points to since 2026-12-20. It is `models/catboost_berryfix` plus 6 game-history columns, with the iteration cap raised from 600 to 4000 (early stopping picks 1241 trees).

## Features (60)

- `[0:54]`: the CatBoost-54 inputs (52 standard features and the two berry-difficulty counts, with the frozen weights in `berry_weights.json`, byte-identical to `models/catboost_berryfix/berry_weights.json`).
- `[54:60]`: game history, defined in `history_features.py` (Rust: `kq-rs/src/history.rs`). Per team (`_b` blue, `_g` gold), using only events before the state, with "now" taken as the previous event's time:
  - `uplost_ema90`: upgrades the team destroyed, as an EMA with a 90 s half-life. A speed warrior counts 2, a warrior 1 and a speed drone 1 (the victim's has_speed + has_wings before the kill).
  - `since_kill_soldier`: seconds since the team last killed a warrior.
  - `since_kill_queen`: seconds since the team last killed the queen.
  - The `since_*` values are capped at 400 s, and are the clock plus 30 s if it never happened.

Materialize with `materialize_entries(..., berry_difficulty=True, berry_weights=model.berry_weights, history=model.history)`. `win_model.load_win_model` returns `history=True` and `n_features=60` for this model. `export_predictions.py`, `combat_value/*` and the Rust `kq` binary (codec `--bin` path and `export`) compute the columns themselves. The CSV `fast_materialize` path does not, and `kq --csv` refuses this model. In what-if rows (counterfactuals, egg/snail/formation/berry grids) the history columns keep their actual values.

## Recipe

`model_experiments/history_nl90/build_nl90.py`, which uses the same recipe as `models/catboost_berryfix` (seed 0):
- the top 200k current quality-filtered games with every tournament holdout excluded (199,822 games)
- drop_prob 0.9 with materialization seed 42 (the same 3.39M states)
- symmetry augmentation (the history pairs swap blue and gold)
- depth 7, lr 0.05, early stopping 40 on 10% of the games (`default_rng(42)`), random_seed 0

The only differences are the 6 columns and `iterations=4000`. Model SHA-256: `7f408a374f9cd42bbf568f4dac5b6636dcccaedb004adad23219b9d0a78cf1df`. `model.kq.json` is what the Rust binary reads (`python catboost_to_kq.py models/catboost_nl90/model.cbm`).

Feature selection is in `state_seq/history_cv.py` (5-fold CV over 200K quality-filtered games, arm `Nl90`). It was the best compact arm: −1.40 mn/state vs the 54 + clock baseline out-of-fold, as good as the 112-feature set.

## Evaluation

The table shows mean per-game log loss deltas in milli-nats, ± game SE, on the tournament holdouts (unseen by every model). `evaluation.json` and `model_experiments/history_nl90/compare_control.json` have the full numbers. `cb54_4k` is a 54-feature control trained with the same 4000-iteration cap (1038 trees), which separates the effect of the cap from that of the features.

| holdout | games | vs released catboost_berryfix | vs cb54_4k control (history effect) | cb54_4k vs released (cap effect) |
|---|---|---|---|---|
| wide2026 | 1238 | −2.10 ± 0.87 | −1.56 ± 0.86 | −0.53 ± 0.24 |
| tourn2026 | 141 | −3.75 ± 2.73 | −3.80 ± 2.76 | +0.06 ± 0.86 |
| tourn_old | 693 | −0.09 ± 1.23 | +0.96 ± 1.19 | −1.05 ± 0.32 |

- On the newest and largest holdout (wide2026) the history features help by about 1.6 mn per game, about 1.8 SE.
- On tourn_old they are slightly worse, but not significantly. This matches the CV study, where every upgrades-lost arm was worse there. That holdout has many long games (38% of states are in games over 240 s, vs about 3% in training).
- Out-of-fold on the pool, the 5 held-out variants (`models/catboost_nl90_cv`) beat the matching `catboost_berryfix_cv` folds by 1.1–1.9 mn per game (SE 0.17).

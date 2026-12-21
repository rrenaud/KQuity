# Game-history features in the preferred win model (Nl90)

[Summary](#summary) · [Features](#features) · [How they were chosen](#how-they-were-chosen) · [Release build](#release-build) · [Results](#results) · [Files](#files)

## Summary

On 2026-12-20 the preferred model moved from CatBoost-54 (`models/catboost_berryfix`) to CatBoost-60 (`models/catboost_nl90`). The new model adds 6 game-history columns to the 54 inputs. On the newest tournament holdout (wide2026, 1238 games) it improves per-game log loss by 2.1 ± 0.9 mn over the released model. 1.6 ± 0.9 of that comes from the history features; the rest comes from raising the iteration cap from 600 to 4000. On the older tournament holdout (tourn_old) it is neutral.

## Features

Per team, using only events before the state and anchored at the previous event's time (`history_features.py`; Rust `kq-rs/src/history.rs`):

| column | meaning |
|---|---|
| 54, 55 `uplost_ema90_{b,g}` | upgrades destroyed by the team, as an EMA with a 90 s half-life. A speed warrior counts 2, a warrior 1 and a speed drone 1 (the victim's has_speed + has_wings before the kill). |
| 56, 57 `since_kill_soldier_{b,g}` | seconds since the team last killed a warrior (cap 400; clock + 30 if never) |
| 58, 59 `since_kill_queen_{b,g}` | seconds since the team last killed the queen (same encoding) |

The production features match the research cache (`state_seq/history_gbm.py`) to float32 rounding on 400 val games. The CSV export path agrees with the codec path to within its 0.01 s timestamp rounding (`tests/test_history_features.py`). The Rust binary is bit-identical to Python (`kq-rs/parity_test.py`, `catboost_history` cases).

## How they were chosen

`state_seq/history_cv.py` ran 5-fold CV by `game_id % 5` over the 200K quality-filtered training games, about 34M states out-of-fold. It compared many history sets added to the 54 CatBoost-54 inputs. Deltas are vs L1 (54 + clock), in mn per state:

- L3K, the full 112-feature set (event counts, lagged state, combat windows): −1.33.
- Nl90 (these 6): **−1.40** [−1.59, −1.20]. Best of all arms, tied with cumulative upgrades lost (−1.35) and per-minute upgrades lost (−1.34).
- Gate-use counts G4n (8 features): −1.05.

Kill recency alone (C1, 6 features) gave only −0.33. Most of the gain is the upgrades-lost total. The 90 s EMA was chosen over the cumulative count because it is bounded, which helps in the long games that are rare in training.

## Release build

`build_nl90.py` uses the release recipe of `models/catboost_berryfix` (`model_experiments/berry_fix/rebuild_catboost.py`, seed 0):
- the same 199,822 pool games and 3.39M states (drop 0.9, seed 42)
- symmetry augmentation
- depth 7, lr 0.05, early stopping 40

It has two changes: `history=True`, and `iterations=4000`. The 54-feature model stopped at the 600 cap; the history model early-stops at 1241 trees, and its folds at 794–1168.

The same run trains:
- the 5 held-out folds (`models/catboost_nl90_cv`)
- a 54-feature control with the same cap (`cb54_4k/`, 1038 trees), to separate the cap's effect from the features'


## Results

The table shows per-game log loss deltas in milli-nats, ± game SE (`compare_control.json`, `models/catboost_nl90/evaluation.json`):

| holdout | games | nl90 − released | nl90 − cb54_4k (features) | cb54_4k − released (cap) |
|---|---|---|---|---|
| wide2026 | 1238 | −2.10 ± 0.87 | −1.56 ± 0.86 | −0.53 ± 0.24 |
| tourn2026 | 141 | −3.75 ± 2.73 | −3.80 ± 2.76 | +0.06 ± 0.86 |
| tourn_old | 693 | −0.09 ± 1.23 | +0.96 ± 1.19 | −1.05 ± 0.32 |

- **Pool, out of sample:** each new fold beats the `catboost_berryfix_cv` fold that held out the same games, by 1.1–1.9 mn per game (SE 0.17). See `models/catboost_nl90_cv/README.md`.
- **tourn_old:** the history features are slightly worse there, though not significantly. Every upgrades-lost variant in the CV study showed this, and the bounded EMA did not fix it. That holdout has far more long games than training (38% of its states are in games over 240 s, vs about 3%).

## Files

- `build_nl90.py`: builds the full model, the control and the 5 folds. It writes `models/catboost_nl90/evaluation.json`.
- `compare_control.py`: paired holdout comparison of nl90, cb54_4k and the released model. It writes `compare_control.json`.
- `cb54_4k/`: the 54-feature control model.
- `build.log`: the log of the release run.

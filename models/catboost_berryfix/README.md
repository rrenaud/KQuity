# Preferred CatBoost win model, rebuilt on the fixed `berries_avail` feature

Same architecture and recipe as `models/catboost_599` (CatBoost depth 7, lr 0.05, 600 iterations max, early stopping 40, 54 features, symmetry augmentation, 10% of states kept), retrained 2026-12-19 after the `berries_avail` fixes (gate use spends a berry, famine respawn after 90 s, per-version Dusk berry totals; see `model_experiments/berry_fix/README.md`). `model.cbm` is seed 0 (selected before seeing results); 599 trees.

- Training data: top 200k games of the current quality-filtered pool with every tournament holdout game excluded (199,822 games, 3.39M states before symmetry augmentation, 10% of games held out for early stopping). The original pre-2026-01-16 selection used for `catboost_599` is not available on this machine.
- `berry_weights.json` is byte-identical to `models/catboost_599/berry_weights.json` (SHA-256 `135f95bd…9f0a`) and must stay next to the model: `win_model.load_win_model` checks its hash. The weights were not refit.
- Model SHA-256: `e0a09a4ff8e3cbb5cb44ffa10f040bed76ae4c6c281220d8453a26401d29ee16`.
- `evaluation.json`: per-seed (0-2) mean per-game log loss on the three tournament holdouts against `catboost_599` scored on the same fixed features, plus famine-state (`berries_avail == 0`) and version >= 20.11 slices. Reproduce with `model_experiments/berry_fix/rebuild_catboost.py`.

Seed 0/1/2 delta vs `catboost_599` (negative better, mean ± game SE): tourn_old −0.0007/−0.0007/−0.0010 (±0.0009), tourn2026 −0.0051/−0.0051/−0.0042 (±0.002), wide2026 +0.0003/+0.0007/+0.0006 (±0.0006). Seeds share holdouts, so they measure training randomness only. Differences are small; the fix itself was neutral in the controlled LightGBM A/B, so the gain mostly reflects the larger, more recent training pool. Famine-state loss is mixed across seeds (see the file), no reliable gain.

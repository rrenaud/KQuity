# Held-out (5-fold) variants of the preferred CatBoost-60 model

Five copies of `models/catboost_nl90/model.cbm`, each trained with the same recipe, data pool, seed and hyperparameters (60 features, ≤4000 iterations, see `models/catboost_nl90/README.md`). The only difference is that `fold{k}` never saw a game with `game_id % 5 == k`, so it trains on about 160k of the 199,822 pool games. For any game, in the pool or not, the model of fold `game_id % 5` gives a held-out, prod-like prediction. These are the default for `win_model.load_cv_win_models()`. The previous CatBoost-54 folds are in `models/catboost_berryfix_cv`.

```python
from win_model import load_cv_win_models, predict_held_out
models = load_cv_win_models()                  # [fold0 .. fold4], 60 features each
p = predict_held_out(models, X, game_ids)      # X from materialize_entries(..., history=True)
```

Each `fold{k}/` has:
- `model.cbm`
- `berry_weights.json`, which `load_win_model` checks by hash
- `model.kq.json` for the Rust `kq` binary

They were built by `model_experiments/history_nl90/build_nl90.py` in the same run as the full model. Numbers are in `models/catboost_nl90/evaluation.json` under `fold{k}`.

## Results

The pool held-out column is per-game log loss on the fold's ~40k held-out pool games (10% kept states). It is compared with the `catboost_berryfix_cv` fold that held out the same games, on the same states, so both sides are out of sample. The tournament columns are deltas against the released `catboost_berryfix` model (not its folds), in milli-nats per game, ± game SE.

| fold | trees | pool held-out | berryfix_cv fold | delta | tourn_old | tourn2026 | wide2026 |
|---|---|---|---|---|---|---|---|
| 0 | 794 | 0.52998 | 0.53112 | −1.14 ± 0.16 | +0.38 ± 1.18 | −2.84 ± 2.77 | −1.05 ± 0.84 |
| 1 | 1143 | 0.52969 | 0.53139 | −1.70 ± 0.17 | +0.32 ± 1.25 | −2.42 ± 2.68 | −1.26 ± 0.89 |
| 2 | 1042 | 0.52957 | 0.53143 | −1.86 ± 0.17 | +0.69 ± 1.18 | −3.43 ± 2.48 | −1.75 ± 0.85 |
| 3 | 1056 | 0.52977 | 0.53139 | −1.62 ± 0.17 | +0.34 ± 1.19 | −4.21 ± 2.62 | −1.89 ± 0.85 |
| 4 | 1168 | 0.52918 | 0.53107 | −1.90 ± 0.17 | −0.11 ± 1.21 | −2.52 ± 2.62 | −1.22 ± 0.87 |

The pool gain mixes the history features with the higher iteration cap. On the tournament holdouts the cap alone is worth about −0.5 mn on wide2026 and −1.0 on tourn_old (see the control in `models/catboost_nl90/README.md`).

# Held-out (5-fold) variants of the preferred CatBoost-54 model

Five copies of `models/catboost_berryfix/model.cbm` trained with the same recipe, data pool, seeds and hyperparameters (top-200k quality-filtered games with tournament holdouts excluded, 10% of states kept, symmetry augmentation, depth 7, lr 0.05, ≤600 its, early stopping 40, random_seed 0). The only difference: `fold{k}` never saw a game with `game_id % 5 == k`, so it trains on ~160k of the 199,822 pool games. For any game, anywhere (pool or not), the model of fold `game_id % 5` gives a held-out, prod-like prediction.

```python
from win_model import load_cv_win_models, predict_held_out
models = load_cv_win_models()                  # [fold0 .. fold4]
p = predict_held_out(models, X, game_ids)      # each row scored by the fold that held out its game
```

Each `fold{k}/` has `model.cbm`, `berry_weights.json` (same as the released model; `load_win_model` checks its hash) and `model.kq.json` for the Rust `kq` binary. Built by `model_experiments/berry_fix/build_cv_folds.py` (about 2 minutes per fold); `evaluation.json` holds the numbers below.

## How close to prod

Mean per-game log loss, fold model minus released model on the same states (± game SE). Pool states are the 10% kept states of each fold's ~40k held-out games.

| fold | trees | pool held-out | released (in sample) | tourn_old | tourn2026 | wide2026 |
|---|---|---|---|---|---|---|
| 0 | 598 | 0.53112 | 0.53005 | -0.0005 ± 0.0004 | +0.0002 ± 0.0008 | +0.0003 ± 0.0003 |
| 1 | 599 | 0.53139 | 0.53016 | +0.0003 ± 0.0003 | +0.0008 ± 0.0007 | +0.0007 ± 0.0003 |
| 2 | 600 | 0.53143 | 0.53006 | +0.0004 ± 0.0004 | -0.0004 ± 0.0009 | +0.0001 ± 0.0003 |
| 3 | 600 | 0.53139 | 0.53006 | +0.0001 ± 0.0004 | -0.0008 ± 0.0007 | +0.0002 ± 0.0003 |
| 4 | 597 | 0.53107 | 0.52972 | -0.0002 ± 0.0003 | +0.0014 ± 0.0007 | +0.0006 ± 0.0002 |

- On the tournament holdouts (unseen by every model) the fold models match the released model to within ~0.001, about the size of seed noise in the 3-seed rebuild. wide2026 is slightly worse on average (+0.0004), which fits 20% less data.
- On the pool, the released model is ~0.0013 better because it trained on those games. That is the in-sample optimism the held-out folds remove.

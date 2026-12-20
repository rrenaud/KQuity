# CPU CatBoost and XGBoost comparison

[Setup](#setup) · [Results](#results) · [Caveats](#caveats) · [Reproduce](#reproduce)

## Setup

CatBoost 1.2.10 and XGBoost 3.4.1 were installed in `~/envs/kquity`. Both use the same pre-2026 selected games, seed-0 sampled states, 54 features and pre-cutoff berry weights as the LightGBM experiment in [README.md](README.md). Both train on CPU with team-swapped augmentation. Hold out 10% of training games, selected by a fixed random seed, to measure validation log loss and stop after 40 rounds without improvement. No future holdout data is used for training or early stopping.

The initial fixed settings for both were depth 7, learning rate 0.05 and at most 600 trees; XGBoost uses histogram trees with 255 bins. The selection and feature weights are fit on the full pre-cutoff game pool, including the early-stopping subset, but not on the fresh holdouts. The comparison is exploratory: one training seed, one configuration per package, and the same future holdouts previously used for other decisions. The alternative models see only 90% of pre-cutoff games; the saved berry LightGBM sees all of them. This is a comparison to actual saved models, not a controlled architecture ablation at identical sample size or tuning budgets.

## Results

Per-game log loss delta relative to the actual current preferred model (negative is better):

| Single model | Tournament | Competitive | Casual |
|---|---:|---:|---:|
| Berry LightGBM, seed 0 | −0.001380 | −0.001716 | −0.001868 |
| XGBoost, seed 0, 599 trees | −0.002892 | −0.002764 | −0.001726 |
| CatBoost, seed 0, 599 trees | −0.002995 | −0.002837 | **−0.004991** |
| CatBoost, seed 0, 1,190 trees | **−0.003755** | **−0.003236** | −0.004297 |

For the 599-tree CatBoost model, the paired 95% cabinet-day bootstrap interval on the difference from berry LightGBM is [−0.002006, −0.001238] on tournament, [−0.001608, −0.000683] on competitive, and [−0.003842, −0.002421] on casual games. These quantify holdout sampling variability conditional on the trained models; they do not account for tuning or training-seed variance. Both models were still improving on the pre-cutoff validation data when the 600-tree cap was reached, so the CatBoost fit was extended to 1,200 rounds, selecting 1,190 using the same pre-cutoff validation set. It further improves tournament and competitive loss but gives back some casual performance. For 1,190 trees, the corresponding intervals versus berry LightGBM are [−0.002824, −0.001948], [−0.002088, −0.000973], and [−0.003495, −0.001297]. Raw results and cluster-bootstrap outputs are alongside this file.

## Caveats

The original 2026 future sets have been repeatedly inspected, and no package/parameter comparison here is an untouched final test. A production choice needs multiple training seeds, a comparable validation protocol, a final fit including the held-out training games, and a still later or otherwise independent evaluation. The models need berry-weight-aware 54-feature inference; no production symlink was changed. Neither CatBoost nor XGBoost has been validated for prediction latency or the existing export integration.

## Reproduce

First run `experiment.py` from the previous report, which creates `/tmp/kquity_future/train.bin` and builds the matching feature materializer with the saved pre-cutoff weights. Then:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=12 ~/envs/kquity/bin/python model_experiments/future_recipe/other_boosters.py xgboost
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=12 ~/envs/kquity/bin/python model_experiments/future_recipe/other_boosters.py catboost
# Preserve the 600-round CatBoost model as catboost_600_seed0.cbm before:
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 ~/envs/kquity/bin/python model_experiments/future_recipe/booster_diagnostics.py
```

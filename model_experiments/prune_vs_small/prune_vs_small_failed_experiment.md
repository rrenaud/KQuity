# Prune a big forest instead of training a small one: a failed experiment

[Summary](#summary) · [Idea](#idea) · [Setup](#setup) · [Results](#results) · [Why it failed](#why-it-failed) · [Where pruning still wins](#where-pruning-still-wins) · [Caveats](#caveats) · [Follow-ups](#follow-ups) · [Reproduce](#reproduce) · [Files](#files)

Ran 2026-12-14/15. Conclusion: **to get a small win-probability model, don't Ren-prune the preferred 100×100 forest. Above ~5 KB, train a small booster directly on outcomes.** Pruning wins only below ~5 KB. A shallow, many-tree CatBoost (depth 4) is as good as the 1.1 MB preferred model at 5 KB and beats it from ~9 KB.

## Summary

Log-loss minus `current_preferred_model.mdl` on the time-split test set: games from 2026-07-01, 23,534 games, preferred log-loss 0.57250. Each cell is the best variant at or below the byte budget, with a 95% game-level paired bootstrap CI.

| Budget | Ren-pruned preferred model | LightGBM trained small | CatBoost trained small |
|---|---|---|---|
| ≤3 KB | — | +0.0026 | +0.0021 |
| ≤4.5 KB | **+0.0014** [+0.0011, +0.0016] | +0.0023 | +0.0021 |
| ≤5.5 KB | +0.0008 | +0.0008 | **+0.0000** [−0.0004, +0.0004] |
| ≤7.5 KB | +0.0005 | +0.0004 | **+0.0000** |
| ≤10 KB | +0.0003 | −0.0002 | **−0.0010** [−0.0013, −0.0006] |
| ≤14.5 KB | +0.0001 | −0.0007 | **−0.0010** |
| ≤19 KB | +0.0000 | −0.0009 | **−0.0012** [−0.0015, −0.0008] |
| ≤25 KB | +0.0000 | −0.0009 | **−0.0013** |

Negative means better than the preferred model. The 2026 tournament subset (4,787 test games) shows the same pattern with wider CIs; see [`direct_small.md`](../../model_compression/direct_small.md).

- **The hypothesis was wrong above ~5 KB.** Pruning a big forest can at best approach that forest, and the forest itself is only an average model.
- **Small boosters beat it.** Boosters trained directly at small size pass the big forest.
- **Pruning wins only at the tightest budgets.** Below ~5 KB, the pruned forest is ~0.001 better than anything trained small, and its CI is tighter. Its loss there is concentrated in KL to a known model rather than in variance from training.

## Idea

The "grow big, then prune" intuition comes from Ren et al., *Global Refinement of Random Forest*, CVPR 2015:

1. A large ensemble finds good splits.
2. Sibling-merge pruning with a global least-squares leaf refit then removes the redundant leaves.
3. The result should beat a model trained at the target size, which never had the capacity to find those splits.

The earlier compression work ([Ren explainer](https://claude.ai/artifact/8MoJzbNMapjr99SewdSqEg), [`HOLDOUT_EVAL.md`](../../model_compression/HOLDOUT_EVAL.md)) showed that Ren pruning of the preferred model costs little:

- **~10 KB:** about +0.0003 log-loss on clean holdouts.
- **~18 KB:** essentially nothing.

The open question was whether that is a good deal compared with simply training a small model.

## Setup

- **Data.** The time split from [`scaling_timesplit/`](../../scaling_timesplit/README.md):
  - **Training:** all quality-filtered games before 2026-05-01, 240,839 games, seed-0 full pool, symmetry-augmented, 52 features.
  - **Validation:** May–June 2026, 9,611 games, used for early stopping and codebook fitting.
  - **Test:** games from 2026-07-01, minus the games used to fit Ren leaf refits, 23,534 games.
- **Ren-pruned models.** The 7 existing `.kqf` models in `model_compression/ren_models/`, built in [`holdout_eval.py`](../../model_compression/holdout_eval.py):
  - Source: the preferred model, 100 trees × 100 leaves.
  - Pruned down to 1,500–8,000 leaves, with K = 32/64 leaf codebooks.
- **LightGBM trained small:**
  - num_leaves {4, 8, 16, 31, 63}, learning rate 0.1.
  - Early stopping at 100 rounds, at most 2,000 trees.
- **CatBoost trained small:** depth {4, 6}, learning rate 0.1, at most 1,500 trees.
- **Size points.** Each small model was truncated at 10, 20, 40, …, 1,280 trees, plus its best iteration. Each truncation was stored three ways:
  - f32 leaves;
  - K = 32 codebook (k-means, then LS refit to the model's own logits on 100K validation rows);
  - K = 64 codebook, same fit.
- **Bytes.** Sizes are real encoded bytes, from `forest_codec.encode` / `catboost_distill.encode` followed by LZMA, the same codecs as the Pareto frontier. Decoded predictions were checked against the original model to within 1e-4.
- **Metric.** Per-state log-loss minus the preferred model's log-loss, with 1,000 game-level paired bootstrap resamples.

## Results

![log-loss vs bytes](../../model_compression/direct_small.png)

**Best validation log-loss per recipe:**

| Recipe | Trees at best | Val log-loss |
|---|---|---|
| LightGBM L4 | 2000 (cap) | 0.57352 |
| LightGBM L8 | 1202 | 0.57315 |
| LightGBM L16 | 960 | 0.57328 |
| LightGBM L31 | 368 | 0.57328 |
| LightGBM L63 | 236 | 0.57323 |
| CatBoost depth 4 | 1273 | 0.57285 |
| CatBoost depth 6 | 777 | 0.57279 |

**Points of reference:**

- **Preferred model retrained on this split.** The unpruned 100×100 LightGBM is −0.00012 [−0.0003, +0.0001] vs the preferred model. So the preferred model is not handicapped by being older; retraining it on newer data barely moves it.
- **Smallest CatBoost that ties the preferred model.** `cbD4_T320_K=32`: 320 depth-4 oblivious trees with a 32-value leaf codebook, 5.0 KB. That is ~220× smaller than the preferred model's 1.1 MB.
- **CatBoost that beats the preferred model.** `cbD4_T640_K=32`: 8.9 KB, −0.0010 log-loss. A gain this size is about what the berry-difficulty features buy (~−0.001).

## Why it failed

1. **The teacher is the ceiling, and it is mediocre.**
   - Ren pruning minimizes KL to the source forest, so at best it converges to the preferred model (Δ = 0 at 18 KB).
   - The preferred recipe (100 leaves × 100 trees, effectively lr 0.1 with no early stopping) is far from the best use of 1.1 MB.
   - The time-split scaling study already showed that the 100×100 LightGBM recipe is beaten by CatBoost54 (−0.0024) and by early-stopped LightGBM.
2. **Shallow, many-tree models are both smaller and better here.**
   - A depth-4 oblivious tree stores 4 split pairs and 16 leaves, whereas a 100-leaf tree stores 99 splits.
   - Win probability is mostly smooth and additive in a few features (berries, snail, queen lives), so many shallow trees fit it well.
   - Big trees spend bytes on high-order interactions that do not generalize, and pruning removes that capacity but cannot reshape it into the additive structure.
3. **Ren's setting differed.** Ren et al. pruned random forests of fully grown trees, where most leaves really are redundant. A boosted ensemble's leaves are already sequential residual corrections, so less of it is redundant.

## Where pruning still wins

- **Below ~5 KB, roughly 1,500–2,000 leaves,** the Ren-pruned model is the best option measured:
  - **Ren at 4.4 KB:** +0.0014.
  - **Best model trained small at ≤4.5 KB:** +0.0021.
- **Pruning gives the more predictable cost.** Its CIs are ~3× tighter than the small boosters', because its loss is close to KL to a known model. It is not a fresh draw from training noise.
- **Pruning needs no retraining.** It needs no access to training data or a training pipeline.

## Caveats

- **The two arms used different training data.** The Ren teacher (the preferred model) was trained on the older quality-filtered export (through 2026-01-15), while the small models were trained on data through 2026-04-30. The retrained 100×100 control (−0.00012, CI spans 0) suggests the effect is small, but it does not cancel completely.
- **Variant selection was mildly optimistic.** The best variant per budget was picked on the test set, which favors the small-model arms, because they have more variants (recipes × truncations × codebooks) than Ren (7 points). The ≥0.001 gaps from 9 KB on are much larger than this selection effect.
- **The test is a single split.** There is one training seed per recipe. The CIs cover test-set sampling, not training variance. CLAUDE.md puts seed variance at ±0.0004–0.0006 for comparable metrics, which does not threaten the ≥9 KB conclusion. It could flip the 5–7.5 KB rows.
- **Only 52 features were used.** The small models do not use berry-difficulty features, so the comparison is like for like.

## Follow-ups

- **Prune a better teacher.** Ren-prune CatBoost depth 4 × 1,273 (oblivious trees prune differently: merge by level) or LightGBM L8 × 1,202. If pruning a strong teacher beats training small at the same budget, the "grow then prune" idea survives with a better source model.
- **Reconsider the preferred model itself.** These results are more evidence that a CatBoost (or a shallow early-stopped LightGBM) should replace the 100×100 LightGBM. See the time-split scaling study.
- **Add seeds** for the 5–7.5 KB band, where the arms are within noise.

## Reproduce

```
python model_compression/holdout_eval.py build        # Ren-pruned .kqf models (if not present)
python scaling_timesplit/run.py split                 # time-split game ids
python scaling_timesplit/run.py materialize --seeds 0 # features for train pool / val / test
python model_compression/direct_small.py train        # train small LightGBM + CatBoost, truncate, codebooks, encode
python model_compression/direct_small.py analyze      # score, bootstrap, write direct_small.md/png/json
```

## Files

- [`model_compression/direct_small.py`](../../model_compression/direct_small.py) — training, truncation, codebooks, byte encoding, paired bootstrap.
- [`model_compression/direct_small.md`](../../model_compression/direct_small.md) — full tables (all + tournament) with variant names.
- [`model_compression/direct_small.png`](../../model_compression/direct_small.png) — log-loss vs bytes.
- [`model_compression/results_direct_small.json`](../../model_compression/results_direct_small.json) — raw results.
- [`model_compression/HOLDOUT_EVAL.md`](../../model_compression/HOLDOUT_EVAL.md) — Ren-pruned models vs teacher on clean holdouts.
- [`model_compression/pareto_frontier.md`](../../model_compression/pareto_frontier.md) — size vs KL Pareto frontier (Ren, CatBoost distillation, rule lists).
- [`scaling_timesplit/README.md`](../../scaling_timesplit/README.md) — time-split scaling study (CatBoost54 vs LightGBM).

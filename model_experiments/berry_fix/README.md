# berries_avail fixes: A/B and model rebuild (2026-12-18)

[Summary](#summary) · [What changed](#what-changed) · [A/B](#ab-legacy-vs-fixed-vs-fixed--version) · [Rebuilt model](#rebuilt-model) · [Famine states](#famine-states-berries_avail--0) · [CatBoost-54 rebuild](#catboost-54-rebuild) · [Rebuild status](#rebuild-status) · [Files](#files)

## Summary

- Feature 51 (`berries_avail / 70`) was wrong in three ways; all are fixed in Python and Rust (bit-identical, `kq-rs/parity_test.py`).
- On matched data the fixes are **neutral for accuracy** (|Δ log loss| <= 0.002, mostly inside the 95% CI). Feature 51 is weak (rank 26/52 by gain), so this is expected: the fix is about correct state, not a better model.
- The **game version id as a 53rd feature adds nothing** (-0.0001 log loss, CI includes 0), so the model stays at 52 features. The version stays on `GameState.version_id` / Rust `State.version_id` and in the header.
- **The preferred model is now the CatBoost-54 model** (`models/catboost_berryfix`, see [CatBoost-54 rebuild](#catboost-54-rebuild)). The LightGBM-52 rebuild described below is kept (`qf_200k_symaug_100l_100t_berryfix.mdl`, the one the Rust `kq` binary can load). It was retrained on the fixed feature with the current QF pool (it grew from 182k to 275k games since the old model) and is better on all three holdouts. That gain comes from the newer, larger pool, not from the berry fix (see the A/B).

## What changed

1. A drone using a speed or wings gate spends its berry: `berries_avail` now drops (it did not).
2. Famine: when the last berry is consumed the map is dry for 90 s, then all berries respawn (`berries_avail` resets). Measured on ~1.5k famines in 2022-2026: sharp edge at ~89 s, mode 90.0-90.5 s, identical every year. Before, the feature just went negative in long games.
3. Per-version berry totals: Dusk has 60 berries from version 20.11, 66 before; Day 66, Night 54, Twilight 60 in every version. The version is the last field of `mapstart`; it is now stored in bits 3-7 of every game's header byte (`game_version.py`, `game_versions.json`) and all datasets in KQ_hivemind_data were retagged (`retag_game_versions.py`).

## A/B: legacy vs fixed vs fixed + version

Recipe of `combined_li_qf/retrain_with_drop.py` config A (interleaved QF+LI, top 200k, all holdouts excluded, `drop_prob` 0.9, symmetry-augmented, 100 leaves / 100 trees). Three seeds = three random 90% subsets of the games, identical across arms (paired). `legacy` was run from a clean checkout of the old code on the same data. Log loss, lower is better; Δ is vs legacy with a 95% CI from resampling whole games. Full table with the version-alone contrast: [ab_results_raw.md](ab_results_raw.md).

| holdout (games) | slice | legacy | fixed | fixed + version | fixed − legacy [95% CI] |
|---|---|---|---|---|---|
| tourn_old (693) | all (all <20.11) | 0.5668 | 0.5663 | 0.5663 | -0.0005 [-0.0020, +0.0008] |
| tourn2026 (141) | all | 0.5816 | 0.5804 | 0.5803 | -0.0012 [-0.0031, +0.0004] |
| tourn2026 | versions < 20.11 (79) | 0.5894 | 0.5869 | 0.5863 | -0.0025 [-0.0055, -0.0002] |
| tourn2026 | versions >= 20.11 (62) | 0.5725 | 0.5729 | 0.5732 | +0.0003 [-0.0018, +0.0024] |
| wide2026 (1238) | all | 0.5605 | 0.5608 | 0.5606 | +0.0003 [-0.0007, +0.0012] |
| wide2026 | versions < 20.11 (429) | 0.5793 | 0.5811 | 0.5807 | +0.0018 [-0.0000, +0.0038] |
| wide2026 | versions >= 20.11 (809) | 0.5491 | 0.5485 | 0.5484 | -0.0006 [-0.0017, +0.0003] |

The legacy arm reproduces the documented preferred-model log loss (0.5668 vs 0.5669 on tourn_old). Only one slice is significant on its own (tourn2026 old versions, -0.0025) and its mirror (wide2026 old versions, +0.0018) points the other way, so there is no consistent effect to claim.

## Rebuilt model

`qf_200k_symaug_100l_100t_berryfix.mdl`: top 200k games of the current quality_filtered pool (199,822 games, 6.78M symmetry-augmented states), `drop_prob` 0.9, seed 42, 100 leaves / 100 trees (`rebuild_preferred.py`, results in `rebuild_results.json`). Both models scored on the fixed features:

| holdout | model | log loss | acc | AUC | ECE | egg inversion | symmetry dev |
|---|---|---|---|---|---|---|---|
| tourn_old | previous | 0.5680 | 0.6894 | 0.7680 | 0.0114 | 0.0104 | 0.0170 |
| tourn_old | **rebuilt** | **0.5657** | 0.6913 | 0.7703 | 0.0084 | 0.0086 | 0.0127 |
| tourn2026 | previous | 0.5833 | 0.6712 | 0.7504 | 0.0225 | 0.0122 | 0.0177 |
| tourn2026 | **rebuilt** | **0.5805** | 0.6753 | 0.7543 | 0.0171 | 0.0124 | 0.0126 |
| wide2026 | previous | 0.5619 | 0.6932 | 0.7736 | 0.0083 | 0.0140 | 0.0168 |
| wide2026 | **rebuilt** | **0.5610** | 0.6936 | 0.7745 | 0.0074 | 0.0116 | 0.0132 |

The previous model was documented at 0.5669 on tourn_old with the old feature, so running it on the fixed feature costs ~0.001. The rebuilt model is single-seed on the full data (no variance estimate); treat differences under ~0.001 as noise. The training data also changed (the pool grew and now holds much more 2025-26 data), so the improvement is not attributable to the berry fix.

## Famine states (berries_avail == 0)

`famine_eval.py` / `famine_analyze.py`; full output in [famine_results_raw.md](famine_results_raw.md). States where the map is dry make up 1.6% of tournament-holdout states (14,174 states from 98 games, both orientations) but only 0.04% of the low-quality tail (4,794 states, 145 games). "Tail" = 94k QF/LI games ranked below every model's training cut (out of sample for the rebuilt model and the A/B arms; the previous model's training set is unknown). The legacy feature never reached 0 (minimum 30/70), so the legacy models never saw such a state; the rebuilt model trained on 19,120 of them (2,626 games, 0.56% of states).

| famine states | n games | legacy | previous | fixed | fixed + version | rebuilt |
|---|---|---|---|---|---|---|
| tournament holdouts (pooled) | 98 | 0.5209 | 0.5154 | 0.5247 | 0.5185 | 0.5206 |
| tail (out of sample) | 145 | 0.6305 | 0.6182 | 0.6057 | 0.6077 | 0.5939 |

- **No detectable difference on tournament famine states.** All pairwise CIs include 0 (e.g. rebuilt − previous +0.005 [-0.016, +0.028]); 98 games is too few to see a ~0.01 effect. Per holdout the sign flips (wide2026 worse, tourn2026 better), so there is nothing to claim.
- **Tail: the fixed feature helps** (fixed − legacy -0.025 [-0.049, -0.004]; rebuilt − previous -0.024 [-0.051, +0.004]), in lower-quality games.
- **The rebuilt model does react to a dry map; the previous one barely does.** Re-scoring famine states with the feature set to 35/70 instead of 0 moves P(win) by 0.03-0.06 on average (max 0.32) for the rebuilt model and 0.006-0.010 for the previous one.
- Famine states are late and mostly decided, so loss there (0.52 on holdouts) is below the all-state loss (0.564).

## CatBoost-54 rebuild

`rebuild_catboost.py`, results in `cb_rebuild/results.json` (= `models/catboost_berryfix/evaluation.json`). Recipe of `model_experiments/future_recipe/other_boosters.py` (depth 7, lr 0.05, <= 600 its, early stopping 40 on 10% of games, 10% of states kept, symmetry augmentation, 54 features with the frozen `models/catboost_599/berry_weights.json`), trained on the top-200k current quality-filtered games with every tournament holdout excluded (199,822 games). The original pre-2026-01-16 training selection is not available here, so the comparison is against the shipped `catboost_599` scored on the same fixed-feature holdouts, not a controlled legacy-vs-fixed A/B (that was done with LightGBM above). Seeds 0-2 differ in the validation split and CatBoost seed; every run used all 600 iterations (599 trees), so more trees might still help.

Mean per-game log loss delta vs shipped `catboost_599` (negative better; ± game SE):

| holdout | shipped | seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|
| tourn_old | 0.5187 | -0.0007 ± 0.0009 | -0.0007 ± 0.0009 | -0.0010 ± 0.0009 |
| tourn2026 | 0.5420 | -0.0051 ± 0.0020 | -0.0051 ± 0.0021 | -0.0042 ± 0.0019 |
| wide2026 | 0.5177 | +0.0003 ± 0.0006 | +0.0007 ± 0.0006 | +0.0006 ± 0.0006 |

- Small gain on tourn2026, a tie elsewhere. Consistent with the earlier findings: the berry fix is neutral and the movement comes from the larger, more recent pool (which the shipped model, trained on pre-2026-01-16 games, did not see).
- Famine states (`berries_avail == 0`): loss per seed is within +-0.015 of the shipped model on each holdout, mixed signs (tourn2026 better on all seeds, wide2026 worse on all seeds); too few games to claim anything.
- Seed 0 was selected before seeing results and ships as `models/catboost_berryfix/model.cbm`. Seeds share holdouts, so they measure training randomness only.

## Rebuild status

Done: LightGBM and CatBoost models, symlink (`current_preferred_model.mdl` -> CatBoost), tests, golden `tests/benchmark_expected.npz`, datasets retagged.

`state_seq` is **pinned to the previous model** (`state_seq/teacher.py`): its caches (`cache/` 49 GB, `cache_scale/` 78 GB: features, teacher logits, leaves, SVD/embeddings), results and Optuna studies were built from it. Switching means rebuilding all of that; not done.

Not rerun (outputs derived from the old model; each picks up the new model by default the next time it runs): `leaf_game_rep` (results_*.json/txt, report.html), `combat_value` (`break_even_vdecomp.html` etc.), `martingale_analysis`, `worker_state_values` (also needs the missing `worker_state_values.json`), `predictions/*.json`, `scene_ablation`, `temporal_quality`, `player_ratings` feature experiments, `model_experiments/ebm`. Numbers in `docs/training_lightgbm_win_predictor.md` and the model-experiment reports still describe the old model.

## Files

- `ab_train.py`, `ab_analyze.py`, `ab/` (predictions and one model per arm), `ab_results_raw.md`
- `rebuild_preferred.py`, `rebuild_results.json` (LightGBM-52); `rebuild_catboost.py`, `cb_rebuild/` (CatBoost-54; seeds 1-2 models are not shipped)
- `famine_eval.py`, `famine_analyze.py`, `famine_results_raw.md`, `famine/` (per-state predictions)
- Berry/version analysis: `berry_slot_analysis/famine_gap.py`, `famine_total.py`, `famine_version.py`

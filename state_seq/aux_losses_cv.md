# Auxiliary losses on the online session-memory GRU: weight sweep, 5-fold CV and a full-data model

[Summary](#summary) · [Setup](#setup) · [Weight sweep (fold 0)](#weight-sweep-fold-0) · [Longer training (fold 0)](#longer-training-fold-0) · [5-fold CV](#5-fold-cv) · [Full-data model](#full-data-model) · [Caveats](#caveats) · [Files and reproduction](#files-and-reproduction)

GPU runs on 2026-12-30 (Pacific): weight sweep 11:53 AM to 1:44 PM, 4 epochs 2:47 to 3:37 PM, full model 4:20 to 4:28 PM, CV folds 1–4 4:28 to 6:08 PM.
- The runs used base commit a04dee4 plus the `--folds full` change committed here.
- The full branch history, with the sweep's plot and the artifact, is on `t3/gru-win-prob-log-loss` (commit 0f2ff6e).
- Artifact on the GRU's losses: https://claude.ai/artifact/NyPnitYEUz5AD69LU8PqF4
- The modelling decision ablations ([public page](https://rrenaud.github.io/KQuity/model_experiments/numbers/), [source](../model_experiments/numbers/index.html)) show the result in two places:
  - in the sheet, as a part of the new GRU: per-game mn on tournament games, 2.3 ± 1.8 (`model_experiments/numbers/gru_aux_cv.py`). That interval is wide because it adds a t interval over only 2 seeds.
  - in the experiment log, as the per-state number below (source `history.json`).

## Summary

The GRU's three existing auxiliary losses still help the win probability once cross-game history is in the model.
- **Pooled over 5 folds** (154,058 held-out games), they improve it by **−3.00 mn/state [−3.30, −2.72]**.
- The gain holds on every fold (−2.6 to −3.4), in tournament games (−2.60) and in casual games (−3.16).
- The aux terms are next event ×0.3, every player's next intent ×1, and how the game ends ×0.3.

Other findings:
- **Weights:** the current ×1 weights are at or near the best; ×0.25–×1 give about the same gain, and ×2 and ×4 give less.
- **Longer training:** the gain is not a head start. At 4 epochs it is still −2.53.
- **Full-data model:** one model of this recipe is trained on every game, for use on new games.

Recommendation: keep aux ×1 in the GRU recipe.

## Setup

- **Trainer:** `train_gru_fast.py` with `--memory seat --rates attn --pregame oridge`: session memory per cabinet seat, attention over the ten seats' player stats, and the online ridge pregame logit.
- **Holdout:** strict and online. Fold k is `game_id % 5 == k`. Every player, team and session input comes only from visible games that ended before the game.
- **Training:** 2 epochs, cosine LR. Early stopping uses 10% of the training games, with 4 evaluations per epoch.
- **Arms:**
  - control: win probability only;
  - aux1: `next_event:0.3+intent_next:1+game_end:0.3`.
- **Scoring:** for each fold and arm, the logits of seeds 0 and 1 are averaged. The score is held-out log loss in mn/state, with a paired game bootstrap for the 95% interval.

## Weight sweep (fold 0)

auxS multiplies all three weights by S. Source: `results_aux_scale_f0.txt`.

| arm | mn/state | vs control: all | tournament | casual |
|---|---|---|---|---|
| control | 544.17 | | | |
| aux ×0.25 | 541.97 | −2.20 [−2.71, −1.65] | −1.08 | −2.66 |
| aux ×0.5 | 541.71 | −2.47 [−3.11, −1.83] | −0.95 | −3.07 |
| **aux ×1** | **541.57** | **−2.60 [−3.33, −1.91]** | −2.08 | −2.81 |
| aux ×2 | 542.92 | −1.26 [−2.26, −0.31] | −1.58 | −1.13 |
| aux ×4 | 542.39 | −1.78 [−2.67, −0.98] | −1.81 | −1.78 |

The same comparison without cross-game history (no memory, stats or pregame logit):

| arm | mn/state | vs control |
|---|---|---|
| control | 564.92 | |
| aux ×1 | 562.56 | −2.36 [−2.84, −1.86] |
| aux ×2 | 562.50 | −2.42 [−2.93, −1.89] |

So history does not absorb the aux gain: it is about the same with history (−2.60) and without it (−2.36).

## Longer training (fold 0)

Source: `results_aux_ep4_f0.txt`.

| | control | aux1 | aux1 − control |
|---|---|---|---|
| 2 epochs | 544.17 | 541.57 | −2.60 [−3.33, −1.91] |
| 4 epochs | 543.17 | 540.64 | −2.53 [−3.57, −1.49] |

Doubling the epochs helps both arms by about 1 mn: −1.00 [−1.91, −0.09] for control. The gap between them stays the same.

## 5-fold CV

Source: `results_aux_cv.txt`; per-game loss sums are in `results_aux_cv_per_game.npz`.

| fold | games | control | aux1 | aux1 − control |
|---|---|---|---|---|
| 0 | 30,766 | 544.17 | 541.57 | −2.60 |
| 1 | 30,720 | 547.09 | 543.70 | −3.39 |
| 2 | 30,859 | 543.36 | 540.47 | −2.89 |
| 3 | 30,789 | 545.04 | 542.08 | −2.96 |
| 4 | 30,924 | 548.40 | 545.26 | −3.15 |
| **pooled** | **154,058** | **545.62** | **542.62** | **−3.00 [−3.30, −2.72]** |
| tournament | 33,727 | 519.69 | 517.10 | −2.60 [−3.27, −1.88] |
| casual | 120,331 | 556.01 | 552.85 | −3.16 [−3.48, −2.85] |

## Full-data model

`train_gru_fast.py --folds full` trains one model on every game.
- **Inputs:** player rates, online ridge and pregame logits come from `scripts/prep_online.sh 5`. Index 5 hides nothing, since `game_id % 5` is never 5.
- **Checks:** `test_online_inputs.py` still checks that later games do not change earlier games' inputs. That check passed. The held-out scramble check is skipped because nothing is held out.
- **Run:** aux1, seed 0, 2,124 steps, 470 s. Early-stopping loss 538.2 mn/state, still falling at the last evaluation.
- **No test score:** nothing is held out, and the early-stopping games' players also appear in training.
- **Output:** `runs/mem_full/aux1@seat@pre-oridge@rates-attn@online@role_full_s0.{pt,json}`, on beast, not in git (17 MB).

## Caveats

- The sweep and the epoch comparison use fold 0 only, with 2 seeds.
- The no-history arms use only fold 0.
- Each arm's sweep interval is computed separately, so the ordering of ×0.25–×1 is within noise. Only ×2 and ×4 are clearly worse than ×1 on the point estimate.
- The early-stopping curves were still falling at the end of 2 epochs, so neither arm is fully trained. The 4-epoch result shows the gap survives at least twice the training.
- All CV runs share the 2-epoch budget, and the full model has one seed.

## Files and reproduction

All paths are under `state_seq/`.

| file | what |
|---|---|
| `scripts/mem_aux_scale_f0.sh` | weight sweep, fold 0 (tag `mem_aux_scale`) |
| `scripts/mem_aux_ep4_f0.sh` | control vs aux1, 4 epochs (tag `mem_aux_ep4`) |
| `scripts/mem_aux_cv.sh [folds]` | control vs aux1 on folds 1–4 (tag `mem_aux_cv`); fold 0 comes from the sweep |
| `scripts/mem_full.sh` | full-data model (tag `mem_full`); run `scripts/prep_online.sh 5` first |
| `aux_cv_eval.py` | pooled 5-fold evaluation → `results_aux_cv.{txt,json}`, `results_aux_cv_per_game.npz` |
| `plots/aux_scale_curves_f0.png` | early-stopping curves of the sweep |
| `logs/prep_online_f5.log`, `results_online_ridge_online_f5.*` | building the index-5 inputs |

The GPU jobs ran through gpuq (experiment `state-seq-mem-pre`). Their logs are in `~/gpuq-runs/state-seq-mem-pre/<run>/logs/stdout.log` on beast:

| job | run |
|---|---|
| weight sweep | `run-20261230T195316Z-c879f19e9b` |
| 4 epochs | `run-20261230T224647Z-a93ce877e2` |
| full model | `run-20261231T002007Z-1c25ff44cb` |
| CV | `run-20261231T002007Z-cbec1cd889` |

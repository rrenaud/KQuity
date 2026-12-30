# Failed experiment: richer end-of-game targets for the GRU and CatBoost win models

[Summary](#summary) · [Question](#question) · [Setup](#setup) · [GRU: time-to-end heads](#gru-time-to-end-heads) · [CatBoost: winner × condition multiclass](#catboost-winner--condition-multiclass) · [Matched CPU cost](#matched-cpu-cost) · [Where the 6-way gain lands](#where-the-6-way-gain-lands) · [Fewer states](#fewer-states) · [Time-to-end classes](#time-to-end-classes) · [Why it failed](#why-it-failed) · [Caveats](#caveats) · [Conclusion and next step](#conclusion-and-next-step) · [Files and reproduction](#files-and-reproduction)

Runs on 2026-12-29 8:26 PM to 2026-12-30 3:11 AM (Pacific), base commit 57dc4f4. Artifact on the GRU's losses: https://claude.ai/artifact/NyPnitYEUz5AD69LU8PqF4

Only this report is on `main`. The code, results and logs are on branch `t3/gru-win-prob-log-loss`, not merged: [commit a04dee4, `state_seq/`](https://github.com/rrenaud/KQuity/tree/a04dee4265350d2f231a7d8a7e253f5dc5b734ea/state_seq). The four results are also rows in the experiment log of the modelling decision ablations, [model_experiments/numbers/index.html](../model_experiments/numbers/index.html#log) (source `history.json`).

## Summary

We tried to give the win-probability models more supervision than the one bit per game, which team won.
- The GRU got heads for the time left until the game ends.
- CatBoost got multiclass labels: the winner × how the game ended, optionally × whether it ends soon.

**Nothing here is worth putting into production.**

| experiment | held-out change, mn/state (95% paired game bootstrap) | verdict |
|---|---|---|
| GRU + `time_end` head (fold 0, 2 seeds) | +0.06 [−0.28, +0.41] | no effect |
| GRU + `time_end_win` head (fold 0, 2 seeds) | −0.23 [−0.61, +0.11]; tournament −1.12 [−1.97, −0.22] | no clear effect; the tournament gain is one of six subsets tested, on one fold |
| CatBoost 6-way (winner × condition) vs binary, **5 folds pooled** | **−0.29 [−0.45, −0.13]**; casual −0.44, tournament +0.10 | real but small; casual games only |
| same, each blended with the GRU, 5 folds | −0.17 [−0.25, −0.10] | small |
| CatBoost 12-class (+ ends within 30 s) vs 6-way, fold 0 | −0.11 [−0.33, +0.10] | no extra gain, 2× slower |
| CatBoost 18-class (+ 15 / 45 s) vs 6-way, fold 0 | +0.02 [−0.21, +0.26] | no extra gain, 2.5× slower |

For scale:
- The GRU's existing aux losses (next event, intent, game ending) are worth −2.1 mn/state across 5 folds.
- CatBoost trails the GRU by +2.5 mn/state on these folds.

The 6-way objective closes about a tenth of that gap, only on casual games, and slows CatBoost training by 2× (at 30% of the states) to 8×.

## Question

The win label is one bit per game, shared by every state in it. Labels that say more about how and when the game ends could act as auxiliary targets, which would help the model find what matters in the state.
1. Does predicting **how long is left**, optionally per winner, help the GRU's win probability?
2. Can **CatBoost** use an auxiliary target at all? Does a multiclass label over winner × win condition, summed back to P(blue), beat the binary loss?
3. Does splitting the label further by **whether the game ends soon** add more?

## Setup

- **Data:** the queen cache `cache_scale/queens/all`, 154,058 games and 23.37M states. Fold k holds out the games with `game_id % 5 == k`. Held-out games are never fitted on and never feed another game's inputs (the online holdout).
- **Inputs:**
  - The GRU is the online recipe: `--memory seat --rates attn --pregame oridge`, config `ne+in+end`.
  - CatBoost is CatBoost-60 (`features60_lag`) plus the online ridge pregame logit with cabinet-seat terms (`oridge_sess`, `online_ridge_sess.py`).
  - CatBoost recipe: depth 7, lr 0.05, train on 10% of states (keep 0.1), symmetric training (each state and its team swap). The held-out prediction averages the state and its swap.
- **Win condition label:** `intents/int_end.npy`, 6 classes, blue/gold × military/economic/snail. The swap flips the winner and keeps the condition (`END_SWAP`).
- **Time left:** the last state's timestamp minus the state's timestamp. It is used only as a target. Median 59 s; 27% of states are within 30 s of the end, about the same for every ending.
- **Units:** mn/state = milli-nats of win log loss per held-out state. Negative changes are better. Intervals come from a paired game bootstrap, 1,000 resamples.

## GRU: time-to-end heads

Two heads, each with weight 0.3 (the same as `game_end`), over 20 log-spaced bins of time left from 1 to 512 s:
- `time_end` predicts one distribution of time left.
- `time_end_win` predicts one distribution per winner and is scored only on the actual winner's, so it learns how long each side needs to win.

Fold 0, seeds 0 and 1, gpuq run-20261230T042600Z-bf6abe7eaa (8:26–9:05 PM). Each arm is the mean logit of the 2 seeds:

| arm | mn/state | vs baseline, all | tournament | casual |
|---|---|---|---|---|
| `ne+in+end` (baseline) | 541.57 | | | |
| `+time_end` | 541.63 | +0.06 [−0.28, +0.41] | −0.32 [−1.16, +0.45] | +0.21 [−0.15, +0.55] |
| `+time_end_win` | 541.34 | −0.23 [−0.61, +0.11] | **−1.12 [−1.97, −0.22]** | +0.12 [−0.26, +0.52] |

The time heads themselves work:
- Held-out cross-entropy is about 2.15 nats, against 2.49 for the training bin frequencies.
- The predicted mean is off by about 41 s on average, against 49 s for always guessing the median.

They don't improve win probability, though. The tournament gain was not confirmed on other folds.

## CatBoost: winner × condition multiclass

CatBoost has no "aux loss" in the neural-net sense, because a tree has no learned representation to shape. The nearest thing is a multi-output loss:
- `MultiClass` grows one oblivious tree per round with a 6-value leaf, so the condition labels change which splits are chosen.
- P(blue) is the sum of the three blue classes.

As far as we know CatBoost has no per-target loss weights. LightGBM's multiclass grows separate trees per class, so its classes share nothing.

Seed 0, `oridge_sess`, 6-way minus binary trained on the same states:

| fold | all | tournament | casual |
|---|---|---|---|
| 0 | −0.47 [−0.80, −0.15] | −0.22 | −0.58 |
| 1 | −0.37 [−0.79, +0.01] | +0.38 | −0.68 |
| 2 | −0.42 [−0.79, −0.06] | −0.58 | −0.35 |
| 3 | −0.16 [−0.49, +0.17] | +0.24 | −0.33 |
| 4 | −0.01 [−0.35, +0.33] | +0.67 [−0.04, +1.38] | −0.28 |
| **pooled** | **−0.29 [−0.45, −0.13]** | +0.10 [−0.21, +0.39] | **−0.44 [−0.64, −0.25]** |

- On fold 0, seeds 0–2 give −0.47, −0.32 and −0.32. The 3-seed mean-logit models compare at −0.39 [−0.71, −0.10].
- The gain shrank on later folds. Fold 0 was the first we looked at, and it overstated the effect.
- As a by-product, the 6-way model predicts the ending: about 1,050 mn/state of 6-way cross-entropy, against 1,478 for the class frequencies. Given the true winner, the condition costs about 507 mn/state.

## Matched CPU cost

The 6-way model trains about 8× slower at keep 0.1: about 36 min per seed against 4.5 min (three jobs sharing 32 cores). Could the binary loss do as well given the same CPU? Fold 0, `oridge_sess`:

| model | mn/state | train time |
|---|---|---|
| binary, seed 0 | 544.69 | 4.5 min |
| binary, depth 9, lr 0.03 | 544.65 | 4.7 min |
| binary, keep 0.3 | 544.59 | 14.5 min |
| binary, keep 0.8 | 544.92 | 21 min |
| binary, mean of 3 seeds | 544.56 | 14 min |
| binary, mean of all 6 runs above | 544.52 | 54 min |
| 6-way, seed 0 | 544.21 | 36 min |

- Extra compute barely helps the binary model: more states, deeper trees or more seeds all land between 544.5 and 544.9.
- With 8× the states it got worse, +0.23 [+0.01, +0.45]. States within a game are strongly correlated, and the label is still one bit per game.
- At matched cost the 6-way model wins on fold 0:
  - one 6-way model against the 3-seed binary mean: −0.35 [−0.70, −0.01];
  - the 3-seed 6-way mean against the 6-run binary mean: −0.35 [−0.67, −0.07].
- Across 5 folds the 6-way gain is about −0.3 mn/state.

## Where the 6-way gain lands

Fold 0, 3-seed means, 6-way minus binary, split by how the game actually ended. This is a diagnostic: the split uses the outcome, so it is not something you could select on in advance.

| ending | share of states | change, mn/state |
|---|---|---|
| snail | 7.6% | −5.48 [−7.41, −3.52] |
| economic | 22.6% | −1.43 [−2.11, −0.74] |
| military | 69.8% | +0.50 [+0.18, +0.84] |

The gain is concentrated in the last half of each game (−0.80 in the third quarter, −1.37 in the last), and is similar on every map except dusk (+0.05). The condition labels make the trees spend splits on the snail and berry races, at the cost of military games. That points to a feature gap, not a loss gap:
- `snail_position` is scaled by screen width, not the map's track.
- Nothing gives the time for the snail to reach its goal, the berry deposit rate, or how long the rider has been on the snail. The `getOnSnail` event has the time and rider; the materialiser uses them only to extrapolate the position.

## Fewer states

Since states add little, can the 6-way model train cheaply? Fold 0, keep 0.03, seeds 0–2, mean logits:

| model | mn/state | approx. train time per seed |
|---|---|---|
| binary, keep 0.1 | 544.56 | 5–7 min |
| binary, keep 0.03 | 544.72 | 1.5 min |
| 6-way, keep 0.03 | 544.29 | 10–12 min |
| 6-way, keep 0.1 | 544.17 | 50–65 min |

Times are under 4 parallel jobs.
- At keep 0.03, 6-way minus binary is −0.43 [−0.75, −0.10], the same gain as at keep 0.1.
- Against today's binary model at keep 0.1 it's −0.27 [−0.62, +0.06], at about 2× its cost.
- So the cost of the 6-way loss can be cut. Its size can't.

## Time-to-end classes

The labels were winner × condition × time-left bucket: 12 classes with a cut at 30 s, or 18 classes with cuts at 15 and 45 s. Fold 0, seed 0, the same training states as the 6-way and binary seed-0 models:

| model | mn/state | vs 6-way | train time |
|---|---|---|---|
| binary | 544.69 | +0.48 | 4.5 min (unloaded) |
| 6-way | 544.21 | | 36 min (unloaded) |
| 12-class (30 s) | 544.10 | −0.11 [−0.33, +0.10] | 2.0 h (loaded) |
| 18-class (15 / 45 s) | 544.23 | +0.02 [−0.21, +0.26] | 2.5 h (loaded) |

- With the time bucket summed out, the ending is predicted no better: 1,051 to 1,052 mn/state of 6-way cross-entropy for all three.
- We didn't try per-map time cuts. The time-left distribution is nearly the same on day, night and dusk. Twilight runs about 20% shorter, but map is already an input.

## Why it failed

1. **The trees have no representation for an aux target to shape.** For a neural net, aux losses mostly help by training the hidden state. A multi-output loss only redirects split choices, and it helped only where the binary model lacked features (snail and berry races), while costing military games.
2. **More label detail isn't more information about the winner.** Time left and the finer endings are largely determined by the same state the model already sees. Where they differ (exactly when a snail will arrive), the inputs needed to use them are missing.
3. **Signal from one fold.** Fold 0's −0.47 became −0.29 pooled, and the GRU's tournament −1.12 is one subset of six. We should have treated the first-fold numbers as tentative.

## Caveats

- The GRU time heads were tested on fold 0 only, with 2 seeds and one weight (0.3). Other weights, or a 6 × 20 head conditioned on the ending, were not tried.
- The CatBoost folds 1–4 used one seed each. Fold 0 seed spread is about 0.15 mn/state for these models.
- CatBoost early stopping used the multiclass validation loss, not win-probability log loss. Stopping on win probability might give the multiclass models a little more.
- The time-split CatBoost models trained under 4 parallel jobs, so their times aren't directly comparable with the unloaded fold-0 runs.

## Conclusion and next step

Keep the production CatBoost binary. The 6-way objective is a real but small gain (−0.29 mn/state, casual games only) for 2–8× the training cost. It would also need multiclass support in the Rust evaluator.

The useful finding is where that gain comes from: snail and economic endings. The likely better route is features, not losses. Candidates:
- snail distance to goal on the map's track, and time to goal at the current speed;
- time on the snail, and eats this ride;
- berry deposit rate, and time to an economic win;
- each team's fastest race.

These are all past-only, so they're as causal as the current inputs. Test them binary and with the 6-way loss at keep 0.03, on all 5 folds.

## Files and reproduction

All paths below are in [`state_seq/` at commit a04dee4](https://github.com/rrenaud/KQuity/tree/a04dee4265350d2f231a7d8a7e253f5dc5b734ea/state_seq) on branch `t3/gru-win-prob-log-loss`, not on `main`.

Code:
- `train_gru_fast.py`: terms `time_end` and `time_end_win`. `TB_EDGES` sets the bins; `time_eval` gives held-out time cross-entropy and mean error, saved in each run's npz and json.
- `catboost_online.py`: `--objectives binary,end6,end6t<edges>`, plus `--keep`, `--depth` and `--lr`. It writes:
  - `runs/catboost_online_<tag>/preds_f<k>_s<seed>.npz`;
  - per-game losses, `game_loss_*.npz`;
  - class probabilities and per-game 6-way cross-entropy, `end6*_*.npz`;
  - the models, `*.cbm`;
  - `results_catboost_online_<tag>_f<k>_s<seed>.{txt,json}`.
- `online_ridge_sess.py`: the `oridge_sess` pregame input, `pregame_online_sess_f<k>.npz`, built for folds 0–4.

Scripts:
- GRU: `scripts/mem_time_end_f0.sh`, through gpuq.
- CatBoost queue: `scripts/cb_aux_jobs.sh`, which logs to `logs/cb_aux_jobs.log` and `logs/catboost_online_<name>.log`.
- Fold 0 6-way runs: `catboost_online.py --fold 0 --seed {0,1,2} --arms oridge_sess --objectives binary,end6 --tag end6 --threads 10`.
- Matched-compute runs: tags `bin_keep03`, `bin_keep08`, `bin_d9lr03`.

Results:
- `results_time_end_f0.txt`
- `results_catboost_end6_f0_3seed.txt`
- `results_catboost_end6_f0_splits.txt`
- `results_catboost_end6_matched_cpu_f0.txt`
- `results_catboost_aux_summary.txt`, the 5-fold table, keep 0.03 and the time splits

Model outputs are in `runs/` (a symlink, not in git): `runs/mem_time_end/` and `runs/catboost_online_*`.

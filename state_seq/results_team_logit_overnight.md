# Team history, trees and ensembles: overnight results (2026-12-27)

[Summary](#summary) · [Team logit](#team-logit) · [GRU](#gru) · [Five-fold check](#five-fold-check) · [Strict holdout](#strict-holdout) · [Online ridge](#online-ridge) · [Fully online inputs](#fully-online-inputs) · [Online-only code](#online-only-code) · [Trees](#trees) · [Ensembles](#ensembles) · [Policy port](#policy-port) · [Nulls](#nulls) · [Files](#files)

All numbers are held-out log loss on the queen cache, in milli-nats (mn) per state unless marked per game. Fold k holds out `game_id % 5 == k`. Held-out games are only ever predicted. Brackets are 95% intervals from a paired bootstrap over games. Runs went from 11:53 PM (Dec 26) to 8:20 AM PST.

## Summary

- **Team history should enter as one cross-fitted number, the team logit.** `build_team_logit.py` fits CatBoost on tournament games using each team's past-only history in this tournament: results, residual against the player-only prediction, and stat profile. It also uses earlier tournaments and roster familiarity. The output is how far that moves the player-only pregame logit. It is exactly 0 in casual games.
- **In the best GRU, across all five folds:** −0.75 [−1.09, −0.38] mn/state overall, **−2.72 [−3.70, −1.58] on tournament states**, and +0.04 on casual states. Every fold improves.
- **The 92 raw team inputs are worse than the single logit** in both model families. In the GRU they gave −0.6 on fold 0 against −1.7 for the logit, and adding both is worse than the logit alone. In CatBoost they cost casual games +2 mn: a casual game's zeros look like an average tournament team to the tree splits.
- **Best single model, fold 0:** GRU with seat memory + statsid + team logit + seat attention, **540.11**. Best CatBoost-60: **542.50**, with statsid + session + team logit.
- **Best overall, fold 0:** an equal average of 8 models (2 CatBoost, 6 GRUs), **538.80**. CatBoost adds about three times as much to the GRU as a second GRU seed does.
- **Policy (next-action) model:** pregame and team inputs do not change next-action NCE (within 0.0008). Its auxiliary win-probability head gains 7 mn.

## Team logit

Pregame per-game log loss on held-out tournament games (mn/game). The baseline is a logistic on the statsid and session pregame logits.

| fold | statsid + session | + team logit |
|---|---|---|
| 0 | 622.0 | 606.5 |
| 1 | 624.5 | 609.1 |
| 2 | 623.1 | 613.2 |
| 3 | 612.0 | 600.2 |
| 4 | 620.8 | 610.2 |

Recipe (`team_history.py`'s best "sides all" encoding):
- **Inputs:** separate columns per team for:
  - tournament results (residual mean, win mean, count);
  - 32-number stat profile (own and opponents');
  - earlier tournaments under the same team name;
  - familiarity and rating tiers.
- **Model:** CatBoost depth 4, lr 0.03, l2 10, 1000 rounds, trained on both team orders.
- **Cross-fitting:** training games are cross-fitted in 5 chunks by `(gid // 5) % 5`.

## GRU

Fold 0, `train_gru_fast.py --memory seat --rates attn`, 2 epochs, seed 0.

| pregame / team input | all | Δ tournament | Δ casual |
|---|---|---|---|
| statsid (previous best) | 541.78 | | |
| statsid + 92 raw team inputs | 541.17 | −2.09 | −0.01 |
| **statsid + team logit** | **540.11** | −4.39 | −0.58 |
| statsid + team logit + raw inputs | 541.59 | | |

At the first state of a game, the GRU with raw team inputs scored 605.0 mn on tournament games, matching the pregame CatBoost team model (606.6). So the GRU did read the raw inputs. The logit is still better per state.

Tried on the team-logit GRU without gain:

| variant | mn/state |
|---|---|
| seed 1 | 540.94 (seed spread about 0.8) |
| weight decay 0.01 | 540.16 |
| hidden 768 | 540.42 |

On the raw-team GRU, 4 epochs gave 542.27, which overfits.

## Five-fold check

Best GRU with vs without the team logit, same seed and recipe, each fold's pregame inputs fitted on its own training games.

| fold | statsid | + team logit | Δ all | Δ tournament | Δ casual |
|---|---|---|---|---|---|
| 0 | 541.78 | 540.11 | −1.67 | −4.39 | −0.58 |
| 1 | 544.70 | 544.13 | −0.57 | −2.39 | +0.17 |
| 2 | 540.32 | 539.72 | −0.61 | −1.92 | −0.08 |
| 3 | 542.42 | 541.81 | −0.61 | −2.58 | +0.19 |
| 4 | 545.27 | 544.98 | −0.29 | −2.30 | +0.50 |
| **pooled** | | | **−0.75 [−1.09, −0.38]** | **−2.72 [−3.70, −1.58]** | +0.04 [−0.19, +0.28] |

## Strict holdout

Added 2026-12-27 evening (runs 5:35 to 6:10 PM PST). The team logit above let earlier fold-k games into team histories as inputs (results, residuals, stat profiles), as a live model would. Under the strict definition, a held-out game must not inform anything else. `build_team_logit.py --strict` (`team_history.build(k, hide_fold=True)`):
- removes fold-k games from every team's history;
- fits the stat standardization on training games only;
- drops the KQTrueSkill rating tiers from `fam`, because they are rated from all games.

The output is `team_logit_strict_f<k>.npz`, added as column `tdeltas` by `add_tdelta.py --strict`.

Pregame, held-out tournament games (mn/game):

| fold | base | + team logit | + strict team logit |
|---|---|---|---|
| 0 | 622.0 | 606.5 | 609.9 |
| 1 | 624.5 | 609.1 | 610.6 |
| 2 | 623.1 | 613.2 | 615.8 |
| 3 | 612.0 | 600.2 | 601.4 |
| 4 | 620.8 | 610.2 | 612.6 |

Best GRU, `--pregame statsid+tdeltas` vs `statsid` (gpuq run-20261228T013718Z-6d7b10c300, `scripts/mem_tdeltas_folds.sh`):

| fold | statsid | + strict team logit | Δ all | Δ tournament | Δ casual |
|---|---|---|---|---|---|
| 0 | 541.78 | 540.31 | −1.47 | −3.90 | −0.49 |
| 1 | 544.70 | 544.20 | −0.50 | −2.29 | +0.23 |
| 2 | 540.32 | 539.96 | −0.36 | −1.53 | +0.11 |
| 3 | 542.42 | 541.69 | −0.73 | −2.61 | +0.03 |
| 4 | 545.27 | 545.23 | −0.04 | −0.55 | +0.16 |
| **pooled** | | | **−0.62 [−0.92, −0.27]** | **−2.18 [−3.14, −1.27]** | +0.01 [−0.23, +0.26] |

Strict vs the earlier team logit, pooled: +0.13 [−0.04, +0.29] all, +0.54 [−0.02, +1.01] tournament. The leak was worth about half a mn on tournament states; the gain survives.

CatBoost-60, fold 0: sid + strict team logit **542.75**, vs 542.50 with the earlier logit and 544.05 without one (`results_catboost_team_tlogit_strict.txt`).

Not yet strict: the ensembles above; and the statsid and session pregame features and the GRU seat memory, which still read earlier held-out games' results and stats.

### All inputs strict, fold 0, one GRU

8:03 to 8:19 PM PST, gpuq run-20261228T041229Z-8a98e2af8f. `train_gru_fast.py --strict` with `scripts/prep_strict_f0.sh` inputs. No fold-0 game enters any other game's inputs:
- **Player rates:** `player_rates_strict_f0.npz` (`past_rates(..., hide)`; population rate also from visible games).
- **statsid and session pregame logits:** `pregame_logits_strict_f0.npz` (`pregame_logits.py --strict`).
- **Seat memory index:** `session_index_k16_strict_f0.npz` (`SM.strict_games`: fold-0 cache games out of the history chain; 13% of history entries had been fold-0 games).
- **Team logit:** `team_logit_allstrict_f0.npz`, built on the strict pregame logits (`build_team_logit.py --allstrict`), column `tdeltas` of the strict pregame file.

Identity: the GRU has no learned player table (`--players none`); per-player identity enters through statsid's ridge id term (fitted on training games only) and the seats' past stat rates.

Pregame, held-out fold 0 (mn/game): session 673.12 → 675.02 strict; statsid 660.72 → 660.12 strict. Team logit on held-out tournament games: 624.52 → 609.70.

| GRU, fold 0, seed 0 | all | tournament | casual |
|---|---|---|---|
| statsid (non-strict) | 541.78 | 518.29 | |
| statsid + team logit (non-strict) | 540.11 | 513.90 | |
| statsid + strict team logit, other inputs non-strict | 540.31 | 514.39 | |
| **everything strict** | **540.67** | **513.40** | **551.57** |

Everything strict vs strict team logit only: +0.37 [−0.40, +1.08] all, −0.98 [−2.74, +0.61] tournament, +0.91 [+0.19, +1.69] casual. Within seed spread (about 0.8) overall; casual games lose about 1 mn with the thinner session and player histories. Everything strict vs the old non-strict statsid baseline: −1.10 [−2.07, −0.08].

CatBoost-60 + statsid + session + team logit, all strict, fold 0 (8:31 PM PST, `catboost_team.py --arms sid+tlogit --tag strict`): **542.53** (930 rounds), vs 542.50 non-strict and 542.75 with only the team logit strict. Against the strict GRU: +1.86 [+0.50, +3.25]. Equal-logit average of the strict CatBoost and the strict GRU: **539.48** (non-strict pair: 539.09).

### Strict is the default

As of 2026-12-27 evening, strict holdout is the default:
- `train_gru_fast.py`, `pregame_logits.py` (one fold at a time), `build_player_rates.py` (`--fold K`), `build_team_logit.py`, `add_tdelta.py` and `catboost_team.py` (`--holdout strict`, arms `sid`, `sid+tlogit`).
- `--leaky` gives the old behaviour. `--team-only` (`catboost_team.py --holdout team-only`) gives the strict team logit on leaky pregame logits.
- The older scripts in `scripts/` now pass `--leaky`, so they still reproduce their recorded runs.
- Strict inputs exist for fold 0 only: `scripts/prep_strict_f0.sh`.

## Online ridge

Can the batch statsid ridge be replaced by one the network could use in production: past games only, no cross-fitting? `online_ridge.py` runs the same model forward in time as a Bayesian logistic filter, strict on fold 0 (Dec 27, 10:00–11:02 PM PST).

- **Model:** logit = b · (101 standardized past-only stat columns + bias) + Σ ± u for each player and role.
- **Prior:** u ~ N(0, s_q²) for queens and N(0, s_w²) for workers. b ~ N(0, s_b²) with full covariance.
- **Updates:** before each game, predict with the moderated logit m / √(1 + πv/8). After it, take one extended-Kalman step. A player's variance grows by τ² per year since their last game.
- **Held-out games** are predicted but never update anything.
- **Hyperparameters** were chosen on the training games' prequential loss: s_q 0.2, s_w 0.1, τ 0.1, s_b 0.04. A small s_b (stat coefficients that move slowly) was worth 1 mn/game over s_b 0.3. The first, wider grid is in `logs/online_ridge_strict_f0_widegrid.log`.

Pregame, held-out (mn/game):

| | all | tournament | casual |
|---|---|---|---|
| batch statsid (strict) | 660.12 | 630.93 | 668.36 |
| online ridge | 662.41 | 637.57 | 669.43 |
| online − batch | +2.29 [+1.18, +3.38] | +6.64 [+3.92, +9.38] | +1.07 [−0.03, +2.19] |

**Holdout fix (11:40 PM PST).** The first version applied a player's drift to their stored variance when predicting a held-out game, so a held-out game's existence and timing, but not its outcome or stats, changed later games' variances. Now held-out games change no state. Check: dropping the held-out games from the stream, or scrambling their outcomes and stats, leaves every training game's logit and per-seat μ, σ, n bit-identical. Logits moved by at most 0.07. Selected settings and held-out scores are unchanged to 0.05 (numbers here are after the fix; `lpo_statsid.py` had the same issue and is fixed too). The three GRU arms below used the pre-fix inputs and were not rerun.

The gap is +2.8 in the first half of the period and +1.8 in the second. Correlation with statsid is 0.93. For a held-out game, batch statsid is fitted on all training games, including the same players' later games, often in the same tournament. The online filter has only the past. So part of the batch advantage is information a deployed model would not have.

GRU, fold 0, strict, seed 0, same recipe otherwise (seat memory, seat attention, team logit delta; `scripts/mem_oridge_f0.sh`, gpuq run-20261228T064216Z-c62b554c1b), mn/state:

| pregame input | all | tournament | casual | vs statsid, all | vs statsid, tournament |
|---|---|---|---|---|---|
| statsid, early (input at every step) | 540.67 | 513.40 | 551.57 | | |
| online ridge, early | 541.71 | 516.38 | 551.84 | +1.04 [+0.34, +1.75] | +2.98 [+1.14, +5.05] |
| online ridge, late (`--late oridge`) | 542.23 | 517.01 | 552.31 | +1.55 [+0.73, +2.35] | +3.60 [+1.38, +5.83] |
| online ridge, late + per-seat μ, σ, n (`--rates attn-or`) | 542.31 | 517.61 | 552.19 | +1.64 [+0.78, +2.45] | +4.20 [+2.03, +6.56] |

- The GRU passes through about half of the pregame gap, almost all of it on tournament games.
- **Late fusion is worse than early fusion** (+0.5). Late fusion adds the logit to the output through a gate softplus(w·h + c), initialised at 1. Given as an input, the GRU can make the prior's weight depend on the game state, which a gate on top of the output can't do.
- **Per-seat online strength and uncertainty in the seat tokens add nothing.**
- Single seed: a seed spread of about 0.8 is comparable to the late-versus-early and seat-token differences. The online-versus-batch gap on tournament games is larger than that.

### Leave-player-out statsid

Where does the batch advantage come from: the stat weights seeing the future, or a player's own later games? `lpo_statsid.py` (Dec 27, 11:19–11:25 PM PST, CPU) keeps the six batch statsid fits: one on all training games for held-out games, and one per inner chunk for training games. Their logits reproduce the saved column to 1e-7. In each game it then replaces the players' batch identity terms with past-only ones from a one-dimensional Kalman filter for each player:
- **B, leave-player-out:** a player's own term comes from their earlier games, with everyone else held at their batch coefficients. Future games fit everything except that player's own term.
- **A, all-past:** every identity term is past-only; only the stat weights are batch.

Settings were chosen on the training games' prequential loss: s_q 0.2, s_w 0.1, τ 0.1 for both.

| held-out, mn/game | all | tournament | casual | − statsid, all | − statsid, tournament |
|---|---|---|---|---|---|
| batch statsid | 660.12 | 630.93 | 668.36 | | |
| B leave-player-out | 662.68 | 638.57 | 669.49 | +2.56 [+1.56, +3.60] | +7.64 [+4.93, +10.42] |
| A all-past identity | 662.31 | 637.42 | 669.35 | +2.20 [+1.22, +3.17] | +6.48 [+3.92, +9.09] |
| online ridge (everything online) | 662.41 | 637.57 | 669.43 | +2.29 [+1.18, +3.38] | +6.64 [+3.92, +9.38] |

All three past-only versions land within 0.4 of each other. Fitting the stat weights on future games buys nothing (A ≈ online ridge). Holding other players at their batch values doesn't help either (B is slightly worse than A). **The whole 2.2–2.6 mn/game edge of batch statsid on held-out games comes from each player's own later games**, mostly in tournaments (+6.5 to +7.6), where those later games are often in the same event. A deployed model would not have them. So the GRU's 1.0 mn/state loss with the online ridge measures how optimistic batch statsid is, not a weakness of the online filter. No GRU run for these variants: their pregame scores are no better than the online ridge's.

## Fully online inputs

`train_gru_fast.py --online` (Dec 27–28): every input of a game comes only from earlier games. The GRU weights and the input standardizers are still fitted on all training games.
- **Pregame columns** are read only from `pregame_online_f<k>.npz`, which only `online_ridge.py --online` writes (`oridge`, `oridge_noteam`). Batch columns (statsid, the CatBoost team logit) fail with an error.
- **Player rates** come from `player_rates_online_f<k>.npz` (`build_player_rates.py --online`). The population rate and the prior size are running values over earlier visible games instead of whole-timeline ones.
- **Allowed:** seat memory and history attention, which use only earlier games of the session.
- **Refused:** `--players` (learned ID tables, fitted on the same players' later games) and `--team-hist`.

`online_ridge.py --online` also standardizes the stat columns by running means and sds. For tournament games it adds two Gaussian terms updated like a player's: the team in this tournament (prior sd s_t) and the team name across tournaments (s_n). These replace the batch CatBoost team logit. Chosen on the training games' prequential loss: s_q 0.2, s_w 0.07, τ 0.1, s_b 0.04, s_t 0.6, s_n 0.3. A first grid had s_t at its edge (`logs/online_ridge_online_f0_grid1.log`).

`test_online_inputs.py` checks causality. Scrambling every game after the median time (stat numerators, denominators and outcomes) leaves all inputs of earlier games unchanged to 5e-10; the per-seat update counts are exactly equal. The residual is cumulative-sum rounding, not information. Scrambling the held-out games changes no other game's inputs at all (exactly 0). The scrambled games' own logits move by up to 4.3, so the scramble took effect.

Pregame, held-out (mn/game):

| | all | tournament | casual |
|---|---|---|---|
| online ridge, online, with team terms | 658.67 | 621.29 | 669.23 |
| online ridge, online, no team terms | 662.32 | 637.46 | 669.34 |
| strict online ridge | 662.41 | 637.57 | 669.43 |
| batch statsid (strict) | 660.12 | 630.93 | 668.36 |
| batch statsid + CatBoost team logit delta (strict, not online) | 656.77 | 615.73 | 668.36 |

The team terms are worth −3.65 [−4.64, −2.65] overall and −16.2 on tournament games. Running population rates and standardization cost nothing (662.32 vs 662.41).

GRU, fold 0, seed 0, otherwise the best recipe (seat memory, seat attention; `scripts/mem_online_f0.sh`, gpuq run-20261228T075054Z-7f246da61b, 11:50 PM–12:04 AM PST), mn/state:

| inputs | all | tournament | casual |
|---|---|---|---|
| strict: statsid + team logit (not online) | 540.67 | 513.40 | 551.57 |
| strict: online ridge + team logit | 541.71 | 516.38 | 551.84 |
| **online: online ridge with team terms** | **542.14** | 516.66 | 552.33 |
| online: online ridge, no team terms | 543.18 | 521.16 | 551.99 |

- **Fully online against the best strict model:** +1.47 [+0.65, +2.39] overall, +3.26 [+0.93, +5.82] on tournament states.
- **The online team terms in the GRU:** −1.04 [−1.83, −0.22], and −4.50 on tournament states.
- Casual states are within 0.8 across all four.

## Online-only code

On Dec 29 the code was cut down to the online path. Every input indexed by a player, a team or a cabinet session now comes only from earlier visible games. Everything else in this document records runs made with code that no longer exists in the working tree.
- **`train_gru_fast.py`:**
  - always holds out fold k and always reads online inputs;
  - run names end in `@online`;
  - `--leaky`, `--online` (now implied), `--players`, `--team-hist`, `--rates player` and `--fold-by session` are gone.
  - `--fold-by session` went because the memory of a held-out game would read other held-out games.
- **Inputs:**
  - `build_player_rates.py --fold K` writes only `player_rates_online_fK.npz`;
  - `online_ridge.py --fold K` writes only the online files and compares with and without its team terms (not with statsid);
  - `player_strength.py` is now only the stats loader and the online `past_rates` (no KQTrueSkill context, no batch ID fits).
- **Session memory:** `session_memory.SessionMemory` and `HistoryAttention` refuse to run unless `STRICT_FOLD` is set.
- **Deleted** (batch fits on players' or teams' later games):
  - `pregame_logits.py` (statsid, strength, ts), `lpo_statsid.py`;
  - `team_history.py`, `build_team_inputs.py`, `build_team_logit.py`, `add_tdelta.py`;
  - `catboost_pregame.py`, `catboost_team.py`, `build_pregame_context.py`;
  - their launch scripts.
- **New scripts:**
  - `scripts/prep_online.sh K` builds a fold's inputs and runs the causality test;
  - `scripts/mem_online_f0.sh` trains the GRU.
- **Checks:**
  - the rewritten code reproduces the saved fold-0 online inputs (player rates exactly, ridge logits to 2e-7, the float32 storage);
  - `test_online_inputs.py` passes (`logs/test_online_inputs_f0_onlineonly.log`).
- **Old code:** the deleted files had never been committed. They are saved in `~/KQuity-snapshots/state_seq_before_online_only_20261229.tar.gz` (with `.diff` for the tracked files).
- **Not changed:** the older player-GRU line (`player_style.py` and its context builders) still uses learned player embeddings and KQTrueSkill ratings, so it is not online.

## Trees

`catboost_team.py`: CatBoost-60 (`features60_lag`) per state, `build_nl90` recipe (keep 0.1, depth 7, lr 0.05), symmetric training. Fold 0.

| arm | mn/state | Δ tournament | Δ casual |
|---|---|---|---|
| cb60 | 562.16 | | |
| cb60 + strength + session logits | 544.74 | | |
| + statsid + session (sid) | 544.05 | | |
| sid + 92 raw team inputs | 544.34 | −4.0 | **+2.0** |
| sid + tournament flag only | 544.04 | −0.0 | +0.0 |
| **sid + team logit** | **542.50** | −5.86 | +0.16 |
| sid + team logit, seed 1 | 542.40 | | |

The raw-input casual penalty was robust:
- keep 0.3: +2.2;
- lr 0.02: +2.05;
- the flag alone: 0.

Deeper trees (depth 8, keep 0.2) gave 542.57, so the trees plateau around 542.5.

## Ensembles

Fold 0, fixed equal weights on logits (nothing fitted on held-out games). Δ vs the team-logit GRU (540.11).

| ensemble | mn/state | Δ all | Δ tournament | Δ casual |
|---|---|---|---|---|
| CatBoost + team-logit GRU | 539.09 | −1.02 | −1.55 | −0.81 |
| 4 team-logit GRUs | 539.71 | −0.40 | −0.02 | −0.55 |
| **all 8 equal** (2 CatBoost, 4 team-logit GRUs, 2 raw-team GRUs) | **538.80** | −1.31 [−1.81, −0.85] | −1.61 | −1.18 |

## Policy port

`player_style.py` with the intent objective (next-action NCE), best config `qw+ctx+time+head+seat+forms+wd8+anonsc`, fold 0. Context file:

| context | NCE queens known | workers known | workers all | WP aux head |
|---|---|---|---|---|
| exact ratings (`context`) | 0.7740 | 0.5549 | 0.5538 | 553.11 |
| + strength, session logits (`context_pre_f0`) | 0.7742 | 0.5555 | 0.5544 | 547.46 |
| + statsid, session, 46 team inputs per side (`context_sidteam_f0`) | 0.7738 | 0.5547 | 0.5537 | 545.92 |

Who is stronger does not tell the model what a player does next. The win-probability head still gains.

## Nulls

- **Map-keyed pregame history attention** over the last 16 cabinet games (`--hist-attn map`): +0.08 mn on the best config and −0.27 on memory only. The seat memory already holds those games.
- **Longer training (4 epochs)**, weight decay 0.01, hidden 768: no gain.
- **CatBoost:** more training states (keep 0.3), lr 0.02, depth 8: no gain.

## Files

- `online_ridge.py`: online ridge filter; writes `cache_scale/queens/all/online_ridge_strict_f0.npz` (per game logit, m, v; per seat u, sd, n_seen) and the `oridge` column of `pregame_logits_strict_f0.npz` (backup `pregame_logits_strict_f0.before_oridge.npz`); `results_online_ridge_strict_f0.{txt,json}`.
- `lpo_statsid.py`: leave-player-out and all-past statsid; columns `sidlpo`, `sidpast` in `pregame_logits_strict_f0.npz` (backup `.before_lpo.npz`), batch fits cached in `lpo_statsid_batch_f0.npz`; `results_lpo_statsid_strict_f0.{txt,json}`.
- Fully online: `train_gru_fast.py --online`; `build_player_rates.py --online` → `player_rates_online_f0.npz`; `online_ridge.py --online` → `pregame_online_f0.npz`, `online_ridge_online_f0.npz`, `results_online_ridge_online_f0.{txt,json}`; `test_online_inputs.py` (causality check, `logs/test_online_inputs_f0.log`).
- `train_gru_fast.py --late COLS` (gated late fusion), `--rates attn-or`.

**Code:**
- `build_team_inputs.py` (46 raw inputs per team; `team_hist_f<k>.npz`).
- `build_team_logit.py` (`team_logit_f<k>.npz`).
- `add_tdelta.py` (adds column `tdelta` to `pregame_logits_f<k>.npz`; rerun after `pregame_logits.py`).
- `catboost_team.py`.
- `train_gru_fast.py` `--team-hist raw`, `--hist-attn map`; `session_memory.HistoryAttention`.
- `build_pregame_context.py --sid-team`.
- `team_history.build(k)`.

**Scripts** (`scripts/`): `mem_histattn_queens.sh`, `mem_team_queens.sh`, `mem_epochs_queens.sh`, `mem_tdelta_queens.sh`, `mem_reg_queens.sh`, `mem_tdelta_folds.sh`, `prep_tdelta_folds.sh`, `players_policy_pre.sh`.

**Outputs:**
- `runs/mem_pre_queens/*` (per-state logits, JSON with curves, checkpoints);
- `runs/mem_ep4`, `runs/mem_wd01`, `runs/mem_h768`;
- `runs/catboost_team*/preds_f0.npz`, `results_catboost_team*.{txt,json}`;
- `results_players_pol_*.{txt,json}`.

GPU logs are under `~/gpuq-runs/state-seq-mem-pre/`.

**Caveats:**
- `pregame_logits_f1..4.npz` hold only `session`, `statsid` and `tdelta`; `strength` and `both` are zeros in folds 2–4. Fold 1 is complete.
- The ensembles and the trees are fold 0 only.

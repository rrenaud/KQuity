# Ratings Experiment Log

**Contents:** [Experiment 1](#experiment-1-per-player-ratings-10-shards) · [Experiment 2](#experiment-2-queen--avg-worker-ratings-10-shards) · [Experiment 4](#experiment-4-per-cabinet-anonymous-ratings-10-shards) · [Experiment 5](#experiment-5-anonymous-sigma-floor-sweep) · [Experiment 6](#experiment-6-anonymous-discount-sweep--remove-discount) · [Experiment 7: KQTrueSkill pregame ratings](#experiment-7-kqtrueskill-pregame-ratings) · [Experiment 8: Progressive and online raters](#experiment-8-progressive-and-online-raters) · [Experiment 9: Rating vs. training data](#experiment-9-rating-vs-training-data) · [Experiment 10: Game halves and hidden ratings](#experiment-10-game-halves-and-hidden-ratings)

## Experiment 1: Per-Player Ratings (10 shards)

**Date**: 2026-02-09
**Data**: `logged_in_games/gameevents_00[0-9].csv.gz` (10 shards, ~9.5K games, 1.8M samples)
**Split**: 50/50 chronological by game_id
**Model**: LightGBM, 200 leaves, 200 trees

Rating features: queen mu + 4 per-worker mu per team (10 total, 62 features).

| Metric   | Baseline (52) | Ratings (62) | Diff    |
|----------|---------------|--------------|---------|
| Log Loss | 0.5831        | 0.6035       | +0.0204 |
| Accuracy | 69.10%        | 69.81%       | +0.71%  |

Ratings improve accuracy slightly (+0.7%) but hurt log loss (+0.02), suggesting overconfidence on some predictions. Per-worker ratings may be too noisy — workers swap positions and the per-worker mu is keyed to seat position, not identity.

## Experiment 2: Queen + Avg Worker Ratings (10 shards)

**Date**: 2026-02-09
**Data**: same as Experiment 1
**Setup**: Collapse 4 per-worker mus into a single team average before materializing. Still uses the 62-feature pipeline (worker rating slots all get the same avg value).

| Metric   | Baseline (52) | Per-Player (62) | Condensed (62) | PP Diff  | C Diff   |
|----------|---------------|-----------------|----------------|----------|----------|
| Log Loss | 0.5831        | 0.6035          | 0.6617         | +0.0204  | +0.0787  |
| Accuracy | 69.10%        | 69.81%          | 68.04%         | +0.71%   | -1.06%   |

Condensed ratings are **worse than baseline** on both metrics. Per-player ratings at least improve accuracy. This suggests:
1. Individual worker identity matters more than team average skill.
2. Averaging away per-worker signal destroys useful information.
3. The log loss degradation across both rating variants may indicate the model is overfitting to rating features in the training half.

## ~~Experiment 3: Proper 56-Feature Condensed Ratings (10 shards)~~

Removed — condensed ratings consistently worse than baseline across experiments 2 and 3.

## Experiment 4: Per-Cabinet Anonymous Ratings (10 shards)

**Date**: 2026-02-10
**Data**: same as Experiment 1
**Ratings**: `ratings_queen_drone.pkl` — computed with per-cabinet anonymous ratings that fix rating deflation. Previously, anonymous players were excluded from `model.rate()`, so mu leaked out of the system (mean mu dropped 19.0 → 4.4 over 84K rated games). Now each anonymous position uses a shared per-cabinet rating, ensuring teams are always 5v5. Deflation reduced from -14.6 to -2.7 mu, and all 183K games contribute ratings (was 84K).

| Metric   | Baseline (52) | Per-Player (62) | Diff    |
|----------|---------------|-----------------|---------|
| Log Loss | 0.5831        | 0.5885          | +0.0055 |
| Accuracy | 69.10%        | 70.62%          | +1.53%  |

Substantial improvement over Experiment 1's ratings (+1.5% accuracy vs +0.7%). Log loss penalty is also much smaller (+0.005 vs +0.020). Fixing the deflation leak makes per-player mu values more meaningful — a player's mu now reflects actual skill rather than being dragged down by untracked losses to anonymous opponents.

## Experiment 5: Anonymous Sigma Floor Sweep

**Date**: 2026-02-10
**Data**: same as Experiment 1
**Motivation**: Cabinet anonymous ratings let sigma decay naturally (8.33 → ~1-2), but anonymous positions represent *different people each game* — uncertainty should stay high. With decayed sigma, anonymous positions barely absorb mu changes (`mu += (sigma²/team_sigma²) * omega`), forcing disproportionate updates onto logged-in players. A `min_anon_sigma` parameter floors anonymous sigma after each game's update.

### Sigma floor sweep (correlation metric)

| min_sigma | correlation |
|-----------|-------------|
| 0         | 0.1874      |
| 1         | 0.1874      |
| 2         | 0.1905      |
| 3         | 0.1941      |
| 4         | 0.1958      |
| **5**     | **0.1961**  |
| 6         | 0.1957      |
| 7         | 0.1949      |
| 8         | 0.1939      |

Peak at sigma=5. Correlation improves +0.009 over no floor.

### LightGBM A/B with min_anon_sigma=5

| Metric   | Baseline (52) | Per-Player (62) | Diff    |
|----------|---------------|-----------------|---------|
| Log Loss | 0.5765        | 0.6001          | +0.0236 |
| Accuracy | 69.10%        | 70.12%          | +1.02%  |

Sigma floor at 5 improves raw rating correlation but the downstream LightGBM accuracy dips slightly vs Experiment 4 (70.1% vs 70.6%). The model may have been exploiting decayed sigma as a proxy for cabinet activity level. Deflation remains similar (-2.6 mu).

### LightGBM A/B with min_anon_sigma=2

| Metric   | Baseline (52) | Per-Player (62) | Diff    |
|----------|---------------|-----------------|---------|
| Log Loss | 0.5765        | 0.5951          | +0.0186 |
| Accuracy | 69.10%        | 70.29%          | +1.19%  |

### Summary across sigma floor values

| min_sigma | Correlation | Accuracy | Log Loss |
|-----------|-------------|----------|----------|
| 0 (Exp 4) | 0.1874     | 70.62%   | 0.5885   |
| 2         | 0.1905      | 70.29%   | 0.5951   |
| 5         | 0.1961      | 70.12%   | 0.6001   |

Correlation and LightGBM accuracy pull in opposite directions. Higher sigma floors improve raw rating signal but the model benefits from sharper (lower sigma) anonymous ratings — likely using decayed sigma patterns as a proxy for cabinet activity. No floor (Experiment 4) remains the best downstream result.

## Experiment 6: Anonymous Discount Sweep → Remove Discount

**Date**: 2026-02-10
**Data**: same as Experiment 1

Swept `anonymous_discount` (the mu penalty applied to first-time anonymous cabinet ratings):

| discount | correlation |
|----------|-------------|
| **0**    | **0.1883**  |
| **1**    | **0.1883**  |
| 2        | 0.1883      |
| 3        | 0.1882      |
| 4        | 0.1880      |
| 5        | 0.1877      |
| 6        | 0.1874      |
| 7        | 0.1870      |
| 8        | 0.1866      |
| 9        | 0.1860      |
| 10       | 0.1854      |
| 12       | 0.1840      |
| 15       | 0.1815      |

Correlation monotonically decreases with higher discount. Best at 0-1 (0.1883 vs 0.1874 at the previous default of 6).

### LightGBM A/B with discount=0

| Metric   | Baseline (52) | Per-Player (62) | Diff    |
|----------|---------------|-----------------|---------|
| Log Loss | 0.5765        | 0.5890          | +0.0125 |
| Accuracy | 69.10%        | 70.54%          | +1.44%  |

Essentially identical to Experiment 4's 70.6% (within noise). Since discount=0 means anonymous players start at the same default mu as everyone else, the `anonymous_discount` parameter was removed from the code entirely. Deflation with discount=0: -1.5 mu (vs -2.7 at discount=6).

## Experiment 7: KQTrueSkill pregame ratings

**Date**: 2026-12-08
**Ratings**: [KQTrueSkill](https://github.com/rrenaud/KQTrueSkill) production Weng-Lin rater (separate queen/drone ratings, queen weight 2, half-strength updates from partially logged-in games, inferred tournament lineups, pre-HiveMind tournament history as warm-up). `player_ratings/kqtrueskill_pregame.py` replays it over KQTrueSkill's checked-in corpus and records every game's ratings *before* that game updates them. The rater's team-roles term (`b_wtime`) is left out because it is computed from the game's own event log, which would leak the result.
**Data**: the 47,526 games in KQTrueSkill's rating stream that have event logs (10 logged-in seats, 5-9 logged-in seats with empty seats rated as each cabinet's unknown player, or inferred tournament lineups).
**Split**: train on games before 2025-01-01 (32,240 games, half the states dropped), test on games from 2025 on (14,761 games). The 525 rated late-tournament games are never trained on. Every split uses blue/gold swap (symmetry) augmentation.
**Model**: LightGBM, 100 leaves, 100 trees, 3 seeds with 80% bagging, seed predictions averaged.
**Script**: `player_ratings/rating_features_experiment.py`. Results: `player_ratings/results_test2025.json`.

Variants:
- `base`: the 52 in-game features.
- `logit`: 52 + the rater's pregame skill logit (one number per game).
- `ratings`: 52 + 9 features: the logit, plus per team the queen mu, the sum of drone mus, the team sigma, and log(1 + games played by the least experienced seat).
- `prod`: `current_preferred_model.mdl` unchanged. Its 200K quality-filtered training games overlap the test window, so it is optimistic.
- `prod+logit`: a logistic stack of prod's logit with the pregame logit, plus both terms times exp(-t/60s), fit on the training states.

Change in log loss vs `base`: the mean over states, with a 95% CI from a paired bootstrap over games.

### 2025 test (14,761 games)

| Variant | Log Loss | Accuracy | dLL vs base [95% CI] | <30s | 30-60s | 60-90s | 90-120s | 2-3m | 3-5m | 5m+ |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.5634 | 69.5% | | 0.651 | 0.569 | 0.519 | 0.513 | 0.526 | 0.548 | 0.588 |
| logit | 0.5377 | 71.9% | -0.0257 [-0.0294, -0.0219] | 0.608 | 0.540 | 0.498 | 0.496 | 0.510 | 0.532 | 0.568 |
| ratings | 0.5396 | 71.8% | -0.0238 [-0.0277, -0.0198] | 0.609 | 0.542 | 0.500 | 0.499 | 0.513 | 0.533 | 0.572 |
| prod | 0.5610 | 69.7% | -0.0024 [-0.0030, -0.0019] | 0.650 | 0.567 | 0.517 | 0.510 | 0.524 | 0.542 | 0.575 |
| prod+logit | **0.5354** | **72.0%** | -0.0280 [-0.0316, -0.0243] | 0.608 | 0.538 | 0.495 | 0.494 | 0.508 | 0.527 | 0.558 |

Seed-to-seed spread of test log loss: about 0.0001 for `base` and `logit`, 0.0006 for `ratings`. `prod+logit` vs `prod`: -0.0255 [-0.0290, -0.0219]. Stack coefficients: 0.96 x prod logit + 0.49 x pregame logit + 0.33 x pregame logit x exp(-t/60s) + 0.14 x prod logit x exp(-t/60s).

By game type (log loss, base → logit): fully logged-in 0.553 → 0.498, tournament 0.548 → 0.502, partially logged-in 0.572 → 0.560.

### Late-tournament holdout (525 games)

| Variant | Log Loss | Accuracy | dLL vs base [95% CI] |
|---|---|---|---|
| base | 0.5724 | 68.5% | |
| logit | 0.5740 | 68.6% | +0.0015 [-0.0149, +0.0201] |
| ratings | 0.5726 | 68.5% | +0.0001 [-0.0163, +0.0191] |
| prod | **0.5672** | **69.0%** | -0.0052 [-0.0079, -0.0029] |
| prod+logit | 0.5695 | 69.0% | -0.0029 [-0.0183, +0.0138] |

### Takeaways

1. **The ratings help a lot on ordinary games.** On the 2025 test set, the one pregame logit cuts log loss by 0.026 and raises accuracy by 2.4 points. That is about 10x the gain of the production model's 200K games of training data over 32K. The gain is largest early in the game (-0.043 in the first 30s) and still -0.020 after 5 minutes. Unlike Experiments 1-6, log loss improves, not just accuracy.
2. **One number beats the breakdown.** The 9-feature block is slightly worse than the logit alone, and its extra features are noisier across seeds. The rater already combines the ratings well (queen weight, sigmas).
3. **There is no gain on late-tournament games.** Scored alone, the pregame logit gets 0.694 nats there, the same as a coin flip (0.693), against 0.641 on the 2025 test set. Its average |logit| is still 0.53. Late bracket games pit evenly matched top teams against each other, and the rating differences between such teams don't predict the winner. A model trained on all games learns to trust the ratings and gains nothing on this slice, though with 525 games the CI (+/-0.017) can't rule out a small effect either way.
4. **Partially logged-in games gain least** (-0.012). Their empty seats are rated as each cabinet's unknown player, which is weak information.

### Caveats / next steps

- Live use would need Hivemind to supply current KQTrueSkill ratings for the seated players at game start. For games with no ratings, the feature could be set to 0, the same as an even matchup.
- Try shrinking the logit for tournament elimination games, or training with the logit as a LightGBM `init_score` (an offset) so the trees can't overfit to it.
- Train `base` on the full quality-filtered pool and add the logit to it, to check that the gain holds up with more training data.

## Experiment 8: Progressive and online raters

**Date**: 2026-12-08
**Question**: Does Experiment 7's gain hold when nothing sees the future, and does KQuity need KQTrueSkill at all?
**Setup**: rolling origin (`player_ratings/rating_features_rolling.py`). For each half-year 2023H1-2025H2, LightGBM (100 leaves, 100 trees, 2 bagged seeds, symmetry augmented) is trained on every earlier game and scored on the half-year. Late-tournament games are never trained on and are pooled as a holdout. Change in log loss gets a 95% CI from a paired bootstrap over games.

Raters, all giving one pregame blue logit per game:
- **KQTrueSkill fixed** (Experiment 7): production Weng-Lin settings, chosen with 2023+ in view.
- **KQTrueSkill progressive** (`player_ratings/kqtrueskill_progressive.py`): for each half-year, the Weng-Lin settings with the lowest log loss over the previous 365 days. The search covers 3,456 settings (KQTrueSkill's queen/drone grid plus `partial_weight`) and runs on KQTrueSkill's Rust grid code (`kqfast`). The team-roles term stays at 0 because it would leak the result.
- **Weng-Lin, all logged-in games** (`--predict-only-from unfiltered_partitioned`): the progressive Weng-Lin, plus a pregame prediction for every HiveMind game with 1-4 logins. Empty seats are the cabinet's unknown player, and these games never update the ratings, so KQTrueSkill's tuned stream is unchanged. 220K games.
- **Online Elo** (`player_ratings/online_rater.py`): self-contained in KQuity, using only `usergame.csv` and `game.csv`. Each (user, role) has a rating; empty seats are rated per (cabinet, role); the update is `k_role * (outcome - p)`. All 96 settings of a small grid (k_queen, k_drone, unknown-player rate, login-count weighting) run in one 9-second pass over the 210K games with a login, and each half-year uses the best setting over the previous year. From 2023H2 on it chose k_queen 0.05, k_drone 0.02, and unknown players at half rate.

Scored alone (2023+, pregame log loss in bits, the same games for both raters):

| Logged-in seats | Games | Weng-Lin | Online Elo |
|---|---|---|---|
| 1-4 | 134,837 | 0.997 | **0.985** |
| 5-9 | 42,079 | **0.931** | 0.939 |
| 10 | 2,336 | **0.859** | 0.872 |

### 8a: KQTrueSkill fixed vs progressive (KQTrueSkill-rated games, 44,005 test games)

| Variant | Log Loss | Accuracy | dLL vs base [95% CI] |
|---|---|---|---|
| base | 0.5668 | 69.3% | |
| + fixed logit | 0.5433 | 71.7% | -0.0235 [-0.0259, -0.0212] |
| + progressive logit | **0.5421** | **71.8%** | -0.0247 [-0.0269, -0.0225] |

Progressive vs fixed: -0.0012 [-0.0022, -0.0002]. Hindsight in the settings didn't create the gain; re-choosing the settings every half-year even helps a little. Per half-year, the gain is -0.014 (2023H1, 2.7K training games) to -0.029 (2024H1). Late-tournament holdout (524 games): +0.0010 [-0.0140, +0.0167].

### 8b: Weng-Lin vs online Elo (games both rate, 44,005 test games)

| Variant | Log Loss | Accuracy | dLL vs base [95% CI] |
|---|---|---|---|
| base | 0.5668 | 69.3% | |
| + KQTrueSkill progressive logit | **0.5422** | **71.8%** | -0.0246 [-0.0268, -0.0224] |
| + online Elo logit | 0.5492 | 71.2% | -0.0177 [-0.0196, -0.0155] |

Online Elo vs Weng-Lin: +0.0069 [+0.0053, +0.0087]. Weng-Lin won every half-year, and its lead grew from 0.003 to 0.010. Holdout (480 games): Weng-Lin -0.0024 [-0.019, +0.014], Elo +0.0079 [-0.010, +0.025].

### 8c: All logged-in games (168,128 test games; 20% of states sampled)

| Variant | Log Loss | Accuracy | dLL vs base [95% CI] |
|---|---|---|---|
| base | 0.5689 | 69.2% | |
| + online Elo logit | **0.5601** | **70.2%** | -0.0089 [-0.0097, -0.0082] |
| + Weng-Lin (all games) logit | 0.5602 | 70.1% | -0.0087 [-0.0094, -0.0081] |

Weng-Lin vs Elo: +0.0001 [-0.0004, +0.0007], a tie. Elo led 2023H1-2024H1 and Weng-Lin led 2024H2-2025H2. Holdout (604 games): Elo +0.0106 [-0.0039, +0.0260], Weng-Lin +0.0007 [-0.0113, +0.0122].

### Takeaways

1. **The rating gain is real and has no hindsight.** Rater settings and the win model are both chosen from earlier data only, yet the gain on KQTrueSkill-rated games is -0.025 log loss and +2.5 points of accuracy over 3 years.
2. **Where players are known, use KQTrueSkill's Weng-Lin directly.** On games with 5+ logins or inferred tournament lineups, it beats a homemade online Elo by 0.007. Its uncertainty-aware updates, inferred tournament lineups and pre-HiveMind history together are worth about 30% of the total gain.
3. **Across all logged-in games the gain shrinks to -0.009** because most of them have 1-4 logins. There the two raters tie overall: Elo learns from the low-login games and Weng-Lin is better on the rest.
4. **Late-tournament games still show no gain** with any rater (all CIs span 0). The pregame logit is not informative between evenly matched top teams.

### Next steps

- Combine the raters: Weng-Lin for games with 5+ logins or a tournament lineup, the online Elo otherwise. Or give the model both logits plus the login count.
- Production: the live model needs KQTrueSkill's current ratings at game start. The online Elo is a no-dependency fallback that keeps about 70% of the gain on fully rated games.

## Experiment 9: Rating vs. training data

**Date**: 2026-12-08
**Question**: How much training data is the pregame rating worth? How much smaller would the training set of the player-skill-agnostic model have to be to lose as much log loss as the rating gains?
**Setup** (`player_ratings/rating_vs_data_scaling.py`, plot `player_ratings/plot_rating_vs_data.py`):
- **Training pool**: random subsets of the 130,592 logged-in games before 2025, excluding late-tournament games.
- **Test sets**: the same 2025 games for every model. One is the 14,761 games KQTrueSkill rates; the other is all 51,273 logged-in games.
- **Variants**: base (52 in-game features) and base + progressive Weng-Lin logit (`pregame_ratings_wl_all.parquet`, so every logged-in game has one).
- **Model capacity** grows with data, using the repo's scaling schedule (15 leaves / 25 trees at 1-2K up to 100/100 at full).
- **States**: 80% dropped, train and test alike.
- **Seeds**: 3 per size, 2 at 50K and up. Mean +/- std shown.

![Log loss vs training games](player_ratings/rating_vs_data.png)

| Training games | Rated: base | Rated: + rating | All logged-in: base | All logged-in: + rating |
|---|---|---|---|---|
| 1,000 | 0.5941 | 0.5732 | 0.5991 | 0.5926 |
| 2,000 | 0.5951 | 0.5800 | 0.6002 | 0.5951 |
| 5,000 | 0.5785 | 0.5577 | 0.5843 | 0.5772 |
| 10,000 | 0.5704 | 0.5481 | 0.5767 | 0.5687 |
| 20,000 | 0.5696 | 0.5477 | 0.5758 | 0.5676 |
| 50,000 | 0.5651 | 0.5415 | 0.5717 | 0.5623 |
| 130,592 | 0.5637 | 0.5395 | 0.5702 | 0.5607 |

(1K and 2K use the same small model and are noisy; seed std is up to 0.004 there and 0.0001-0.0008 from 5K up.)

### Takeaways

1. **On rated games the rating is worth more than all the data we have.** With 5K training games, the model with the rating (0.5577) beats the base model trained on all 131K games (0.5637). That's 26x the data, and the comparison flatters base. A power-law fit to the base curve, L(N) = 0.553 + 0.43 N^-0.33, puts base at 0.5577 only around 1M games. The models with the rating at 10K+ games (0.548 and below) are under the fitted base asymptote (0.553): no amount of in-game data reaches them.
2. **Across all logged-in games the rating is worth about 13x the data.** + rating at 10K games (0.5687) beats base at 131K (0.5702). The fit (asymptote 0.560) says base needs about 130K games to match 10K + rating, and about 8M to match 50K + rating.
3. **The gain doesn't shrink with more data.** On rated games it's -0.021 at 1K, -0.022 at 10K and -0.024 at 131K. More games teach the model about game states; they can't tell it who is playing.
4. **For scale:** going from 5K to 131K games, 26x the data, gains base 0.015 on rated games. The rating alone gains 0.024 at 131K.

## Experiment 10: Game halves and hidden ratings

**Date**: 2026-12-09
**Questions**: Where in the game does the rating help? What happens when the rating is missing at evaluation time (no logins)?
**Setup** (`player_ratings/rating_ablation_halves.py`): the Experiment 7 split (train: rated games before 2025; test: 14,761 rated 2025 games; holdout: 525 late-tournament games), with progressive KQTrueSkill ratings. 100 leaves, 100 trees, 2 bagged seeds. A state is in the second half if its time is at least half the game's length.

Models:
- **base**: the 52 in-game features.
- **rating**: 52 + pregame logit.
- **dropout**: the logit hidden (NaN) on a random 50% of training games.

### Test (14,761 games): dLL vs base [95% CI]

| Eval | Whole game | First half | Second half |
|---|---|---|---|
| base (LL) | 0.5635 | 0.6669 | 0.4583 |
| rating | -0.0260 [-0.0296, -0.0225] | **-0.0363** [-0.0409, -0.0317] | -0.0156 [-0.0185, -0.0128] |
| dropout | -0.0251 [-0.0286, -0.0215] | -0.0363 [-0.0409, -0.0319] | -0.0137 [-0.0165, -0.0109] |
| rating, logit hidden | +0.0011 [+0.0005, +0.0016] | +0.0002 [-0.0005, +0.0009] | +0.0020 [+0.0014, +0.0027] |
| dropout, logit hidden | +0.0004 [+0.0001, +0.0008] | +0.0010 [+0.0007, +0.0013] | -0.0002 [-0.0006, +0.0003] |

"rating, logit hidden" is the same with logit=0 and logit=NaN. LightGBM treats NaN as 0 for a feature it never saw missing in training.

### Late-tournament holdout (525 games): dLL vs base [95% CI]

| Eval | Whole game | First half | Second half |
|---|---|---|---|
| rating | +0.0040 [-0.0116, +0.0210] | +0.0015 | +0.0065 |
| rating, logit=0 | **-0.0034 [-0.0060, -0.0007]** | -0.0056 [-0.0091, -0.0024] | -0.0011 |
| dropout, logit hidden | +0.0005 [-0.0013, +0.0022] | +0.0008 | +0.0002 |

### Takeaways

1. **The rating matters most early, but still helps late.** First-half gain -0.036, about 2.3x the second half (-0.016). Early on the board says little and the prior dominates; by the second half the game state has absorbed much of it, but not all.
2. **Hiding the rating costs almost nothing, and gives nothing extra.** Every rating-trained model with the rating hidden scores within 0.001 of base on test. Training with ratings doesn't make the in-game features better on their own, and it doesn't break them either.
3. **Masking buys robustness for about 0.001.** Dropout loses about 0.001 of the gain when the rating is present, all in the second half, and stays closest to base when it's hidden. One model can serve games with and without logins.
4. **Possible de-confounding on evenly matched games.** On the late-tournament holdout, the rating model told the teams are even (logit=0) beats base: -0.0034 [-0.0060, -0.0007], mostly in the first half. One reading: base partly learns "the team ahead early is the better team", and the rating model hands that to the rating feature. Told the teams are even, it reads early leads more cautiously, which suits evenly matched bracket games. This rests on 525 games and one seed set, so it needs confirmation with more seeds or tournament data before acting on it.

### Dropout vs paired symmetry masking (removed)

We also tried a **paired** variant: the logit shown on one of each game's two blue/gold copies and hidden on the other (a per-game coin flip picks which), so every game is seen with and without the rating on otherwise identical states. A 5-seed head-to-head against dropout (`player_ratings/dropout_vs_paired.py`, `player_ratings/results_dropout_vs_paired.json`) used the same coin flips for both and a decision rule fixed before running: keep paired only if it beats dropout on test with the rating present, with a 95% CI below 0.

| Eval | Dropout | Paired | Paired - dropout [95% CI over games] | Seeds paired better |
|---|---|---|---|---|
| Test, rating present | 0.53738 | 0.53730 | -0.00008 [-0.00042, +0.00023] | 3/5 |
| Test, rating hidden | 0.56365 | 0.56363 | -0.00003 [-0.00013, +0.00008] | 2/5 |
| Holdout, rating present | 0.57736 | 0.57667 | -0.00069 [-0.00284, +0.00140] | 3/5 |
| Holdout, rating hidden | 0.57139 | 0.57139 | -0.00001 [-0.00053, +0.00053] | 2/5 |

An exact tie, so paired was removed from `rating_ablation_halves.py` and the tables above; dropout is the default way to train a model that handles missing ratings.

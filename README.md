# KQuity

KQuity powers live win-probability predictions in [Hivemind](http://kqhivemind.com/) and provides game analysis for Killer Queen — a 10-player arcade strategy game where teams of five race to win by military dominance, economic victory (berries), or snail ride.

## Models

### Win-probability model

A CatBoost classifier that predicts P(blue wins) from 54 in-game state features (including berry counts and hole difficulty, snail position, kills, and warrior upgrades) extracted at each game event. A typical game produces 100–300 events, giving a real-time probability curve from start to finish. Trained on quality-filtered game data with symmetry augmentation.

### Game quality classifier

Not all recorded games are competitive — many are casual warm-ups, kids mashing buttons, or half-empty cabinets. The quality classifier separates real games from junk using 69 hand-crafted features computed over the full event stream. It achieves an AUC of ~0.908 using logged-in games as positive examples and the unfiltered population as negatives, with tournament games anchoring the decision threshold. Its primary role is curating clean training data for the win-probability model.

## Analysis

- [Piece Values](https://rrenaud.github.io/KQuity/military_values/piece_values.html) — What is each piece worth? The win probability a team loses when it dies, in percentage points, from travel tournament games: drone 1, speed drone 4, vanilla warrior 5, speed warrior 8, queen life 15. Warriors have diminishing returns; queen lives get dearer.
- [Periodic Table of Upgrades](https://rrenaud.github.io/KQuity/periodic_table_of_upgrades/) — All 35 mixes of speed and wings a team's four workers can have: how often each wins, how rare it is, what the next upgrade is worth, and what a death costs.
- [Upgrade Landscape](https://rrenaud.github.io/KQuity/upgrade_landscape/) — The same upgrades as a contour map of win rate, speed against warriors, in 2D or as 3D terrain you can turn: what one more warrior or speed is worth from each spot, and how much of the win rate is the workers rather than already being ahead.
- [Lineup Differences](https://rrenaud.github.io/KQuity/lineup_diffs/) — One team's workers against the other's, as surfaces you can turn: how many extra warriors make up for less speed, what it takes to beat each typical lineup, and how long teams spend in each one.
- [Snail vs Berries](https://rrenaud.github.io/KQuity/snail_vs_berries/) — One team on the snail, the other on berries, on Night: how far the snail has to be to match each berry, as a flat map or in 3D.
- [Lineup Values](https://rrenaud.github.io/KQuity/worker_state_values/worker_state_values.html) — How much does worker composition matter? Bradley-Terry linearization to isolate the effect of upgrades (warrior, speed drone, speed warrior) on win probability.
- [Lockout Analysis](lockout_analysis/writeup.md) — When do teams lockout, how long does it last, and does it matter?
- [Berry Slots](https://rrenaud.github.io/KQuity/berry_slot_analysis/berry_slots.html) — Which berry holes are hard to run? Per-hole maps of how often each hole is the last one open, how often the team loses then, how long it stays open, drone preference and kick-ins, with 95% intervals; Twilight and Dusk first. ([write-up](berry_slot_analysis/README.md))
- [Scene Ablation](https://rrenaud.github.io/KQuity/scene_ablation/writeup.html) — Which scenes' games make tournament predictions better? Retrain without each scene and see what happens (spoiler: FPKQL's volume, not its quality).

## Failed experiments

Ideas that were tested end to end and didn't pan out, kept so they aren't retried blind.

- [Win-prob leaf occupancy as a game-quality representation](leaf_game_rep/writeup.md) — Represent a game by the time it spends in each leaf of the win-probability model. It nearly matches the hand features and lowers the quality filter's pass rate, but the data it selects trains a win-prob model that is no better (top 20%) or worse (top 10%) on tournament play. ([interactive report](https://rrenaud.github.io/KQuity/leaf_game_rep/report.html))
- [Bump assists as game-quality features](bump_assists/writeup.md) — Credit a bump assist when a bumped enemy dies to the bumper's teammate (or the snail) within 1 s, by bumper role. Strong univariate signal (tournament games have ~4× the assists of unfiltered ones), but it's redundant with kill counts and game length: every arm is within seed noise of the 69 hand features.

## Documentation

- [Training Guide](docs/training_lightgbm_win_predictor.md) — How the win-probability model is trained end-to-end
- [Quality Classifier Report](game_quality_classifier/quality_classifier_report.md) — Design and evaluation of the game quality classifier
- [Experiment Log](experiment_log.md) — Chronological log of modeling experiments
- [Data Quality Report](model_experiments/data_quality_report.md) — Analysis of data filtering strategies
- [Combined Scaling Experiment](model_experiments/combined_li_qf/combined_scaling_report.md) — Scaling behavior across data sources
- [Symmetry Augmentation](model_experiments/symmetry_augmentation/report.md) — Gold/blue swap augmentation results
- [Data: Logged-In Games](logged_in_games/README.md) | [Data: Quality Filtered](quality_filtered/README.md) — Dataset documentation

The preferred model is `current_preferred_model.mdl`, which points to `models/catboost_nl90/model.cbm` (60 features: the CatBoost-54 inputs plus 6 game-history columns from `history_features.py`) and uses the exact berry weights stored next to it. Load it using `win_model.load_win_model` and supply the model's `berry_weights`, `berry_difficulty` and `history` to packed-game materialization. The exporter supports berry what-if ranges across currently open holes; `cr` contains the minimum and maximum change in P(blue wins), not a confidence interval.

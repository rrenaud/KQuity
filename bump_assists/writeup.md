# Failed experiment: bump assists as game-quality features

**Verdict: don't adopt.** Bump assists happen far more often in competitive games, but adding them to the game quality classifier changes nothing measurable. Each arm lands within seed noise of the 69 hand features, so the classifier stays as it is. The code was not merged to `main`. It lives in commit [`703e935`](https://github.com/rrenaud/KQuity/commit/703e935) on branch `claude/beautiful-darwin-fc5sje`.

[Summary](#summary) · [Idea](#idea) · [Definition](#definition) · [Features](#features) · [Results](#results) · [Why it failed](#why-it-failed) · [Lessons](#lessons) · [Reproducing](#reproducing)

## Summary

| Step | Finding |
|---|---|
| Bump → kill timing | Bumps between the victim and the killer's teammate pile up in the last ~1 s before kills; 9.6% of logged-in kills vs 6.4% of unfiltered have one within 1 s |
| Univariate signal | Strong: `total_glances` AUC 0.790, `bump_assists` 0.755; tournament > logged-in > unfiltered on every feature |
| + glances only (2 features) | Δ unf@95 −0.3 ± 1.0 pp (paired, 10 seeds) |
| + bump assists only (11 features) | Δ unf@95 +0.0 ± 0.8 pp |
| + all 13 bump features | Δ unf@95 −0.1 ± 0.7 pp, AUC −0.0001 |
| Feature importance | Best bump feature (`glance_rate`) ranks 20th by gain; the snail-rider and snail-eat features rank near the bottom |

## Idea

Good players set up kills by bumping. A drone or warrior knocks an enemy into a teammate's attack, or into the snail's mouth. Casual games, button checks and half-empty lobbies should have few of these coordinated plays. HiveMind logs every bump as a `glance` event, and the quality classifier ignored it, so bump assists looked like a cheap new signal about teamwork that the 69 hand features don't cover.

## Definition

A `glance` event is `{x, y, pid_a, pid_b}`. Every glance in the data is between opponents. The pair is unordered: the event doesn't say who bumped whom.

A **bump assist** is credited when player B bumps enemy V, and within 1.0 s V is either:

- killed by K, a teammate of B (K ≠ B), or
- eaten by the snail while K, a teammate of B, rides it.

Each kill or eat gets at most one assist, credited to the most recent qualifying bumper. The bumper's role is taken at bump time: queen, warrior (has used a wings gate since their last death), snail rider (on the snail), or otherwise drone (speed drones included). The `playerKill` that completes a snail eat is not counted as a second kill.

**Window.** Measured on 3 shards of each set. For each kill we found the most recent glance between the victim and a teammate of the killer. Those glances bunch up in the last ~1 s before the kill and fall to a flat background rate after that:

| Window | Logged-in kills with a glance | Unfiltered kills with a glance |
|---|---|---|
| 0.25 s | 3.2% | 2.0% |
| 0.5 s | 6.3% | 3.9% |
| 1 s | 9.6% | 6.4% |
| 2 s | 13.7% | 9.3% |
| 5 s | 21.7% | 15.7% |

## Features

13 opt-in columns, computed alongside the 69 defaults:

| Feature | Meaning |
|---|---|
| `total_glances`, `glance_rate` | all bumps, and bumps per second |
| `bump_assists`, `bump_assist_rate` | total assists, and assists per second |
| `bump_assist_kill_frac` | assists ÷ (kills + snail eats) |
| `bump_assist_players` | distinct players with an assist |
| `bump_assists_on_kill` / `_on_snail_eat` | outcome: a teammate's kill, or a bump into the snail |
| `bump_assists_on_queen` | the victim was a queen |
| `bump_assists_by_{queen,warrior,drone,snail_rider}` | the bumper's role |

The flag left the 69 default features unchanged; a unit test checked this. Glances were kept out of `total_event_count`.

## Results

Setup: 16k unfiltered + 16k logged-in training games (the standard single-run setup in `train_quality_classifier.py`), 10 seeds. Each seed uses the same train/validation split for every arm, so the deltas are paired. Thresholds are anchored on the 693 late tournament games. Lower unf@N is better.

| Arm | AUC | unf@99% | unf@95% | log@95% | Δ unf@95% (paired) |
|---|---|---|---|---|---|
| baseline (69) | 0.9280 ± 0.0034 | 28.1 ± 1.0% | 21.1 ± 0.9% | 88.6 ± 1.5% | — |
| + glances only | 0.9277 ± 0.0040 | 27.3 ± 0.8% | 20.8 ± 0.6% | 88.1 ± 1.1% | −0.3 ± 1.0 pp |
| + bump assists (no glances) | 0.9282 ± 0.0035 | 27.8 ± 0.7% | 21.1 ± 0.8% | 88.7 ± 1.3% | +0.0 ± 0.8 pp |
| + all 13 bump features | 0.9279 ± 0.0034 | 27.6 ± 0.4% | 21.0 ± 0.4% | 88.6 ± 0.5% | −0.1 ± 0.7 pp |

Every delta is smaller than one paired standard deviation. The unf@99 deltas (−0.2 to −0.7 pp) are just as noisy (± 0.8–1.1 pp). There was nothing worth carrying to the self-distilled ensemble or to a downstream win-probability test.

Mean gain importance in the + all arm (rank of 82):

| Rank | Feature |
|---|---|
| 20 | `glance_rate` |
| 32 | `total_glances` |
| 50 | `bump_assist_rate` |
| 51 | `bump_assist_kill_frac` |
| 65–74 | role and outcome counts (drone, warrior, on queen, on kill, by queen, total, players) |
| 77, 78 | `bump_assists_by_snail_rider`, `bump_assists_on_snail_eat` |

## Why it failed

The signal is real but redundant. On its own, each feature separates the classes:

| Feature | Univariate AUC | Unfiltered | Logged-in | Tournament |
|---|---|---|---|---|
| `total_glances` | 0.790 | 18.7 | 40.4 | 53.9 |
| `bump_assists` | 0.755 | 1.39 | 3.81 | 5.29 |
| `bump_assist_players` | 0.751 | 1.11 | 2.64 | 3.35 |
| `bump_assists_by_warrior` | 0.701 | 0.30 | 1.09 | 1.52 |
| `bump_assist_kill_frac` | 0.676 | 0.056 | 0.090 | 0.103 |
| `bump_assists_by_snail_rider` | 0.541 | 0.08 | 0.20 | 0.28 |
| `total_kills` (existing) | 0.782 | 20.1 | 38.4 | 47.3 |

- **Raw counts measure game length and activity.** `total_glances` and `bump_assists` rise with how long and how busy a game was. `total_kills`, `duration_seconds` and the event rates already capture that.
- **Normalized versions are weak.** Per-kill or per-second rates (`bump_assist_kill_frac`, `glance_rate`) remove length, and what's left has an AUC under 0.69.
- **The hard cases are decided elsewhere.** The games the classifier gets wrong sit near the tournament threshold. There, the timing features (`first_event_cab_*`, `time_to_6_carry`, `bot_count`) separate them, and bump counts don't add anything.
- **Snail assists are too rare.** About 0.2 per game, even in tournament play.
- **Bump direction is unknown.** Glances are unordered, so the bumper might be the victim's attacker or someone bumped by the victim. Each assist is attributed with that noise.

## Lessons

- **Check redundancy, not just univariate signal.** A feature that separates the classes well on its own (AUC 0.79 here) can add nothing when it tracks a quantity the model already has. Compare against the closest existing feature (`total_kills`, AUC 0.78) before building anything.
- **The quality classifier saturates on activity.** It already has many measures of how much happened in a game. New features need to capture something else, like who did what or when.
- **Paired multi-seed runs make null results fast.** Ten seeds per arm took about 6 minutes and settled it, in line with CLAUDE.md's ±0.4–0.6 pp seed-variance lesson.

## Reproducing

The code is in commit `703e935` on branch `claude/beautiful-darwin-fc5sje`, not on `main`:

```
git checkout 703e935
python -m game_quality_classifier.train_quality_classifier --bump-ablation --seeds 10
```

`compute_quality_features(csv, bump_assists=True)` parses glance events and adds the 13 columns. Features are cached as `quality_cache/{name}_bump.parquet`, and per-seed results go to `quality_cache/bump_ablation.csv`. The ablation needs `unfiltered_partitioned/`, `logged_in_games/` and `late_tournament_games/late_tournament_game_events.csv.gz` from KQ_hivemind_data.

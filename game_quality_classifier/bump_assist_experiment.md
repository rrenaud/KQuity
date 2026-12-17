# Bump assists as quality-classifier features

**Result: no improvement.** Bump-assist features carry real signal on their own but are redundant with the existing 69 features. Every arm is within seed noise of the baseline. They stay opt-in and off by default.

[Definition](#definition) · [Features](#features) · [Results](#results) · [Why it doesn't help](#why-it-doesnt-help) · [Reproducing](#reproducing)

## Definition

HiveMind logs a `glance` event (`{x, y, pid_a, pid_b}`) whenever two players bump. Every glance in the data is between opponents. Glances are not ordered, so the event doesn't say who bumped whom.

A **bump assist** is credited when player B bumps enemy V, and within 1.0 s V is either:

- killed by K, a teammate of B (K ≠ B), or
- eaten by the snail while K, a teammate of B, rides it.

Each kill or eat gets at most one assist, credited to the most recent qualifying bumper. The bumper's role is taken at bump time: queen, warrior (has used a wings gate since last death), snail rider (on the snail), or otherwise drone (speed drones included). The `playerKill` that completes a snail eat is not counted as a second kill.

Why 1.0 s: for each kill we found the most recent glance between the victim and a teammate of the killer. Those glances bunch up in the last ~1 s before the kill and fall to a flat background rate after that. Within 1 s, 9.6% of logged-in kills have one, against 6.4% of unfiltered kills.

## Features

`compute_quality_features(..., bump_assists=True)` adds 13 columns (`BUMP_FEATURE_COLUMNS`):

| Feature | Meaning |
|---|---|
| `total_glances`, `glance_rate` | all bumps, and bumps per second |
| `bump_assists`, `bump_assist_rate` | total assists, and assists per second |
| `bump_assist_kill_frac` | assists ÷ (kills + snail eats) |
| `bump_assist_players` | distinct players with an assist |
| `bump_assists_on_kill` / `_on_snail_eat` | outcome: a teammate's kill, or a bump into the snail |
| `bump_assists_on_queen` | the victim was a queen |
| `bump_assists_by_{queen,warrior,drone,snail_rider}` | the bumper's role |

The default 69 features are unchanged by the flag; a unit test checks this (`tests/test_bump_assists.py`).

## Results

Setup: 16k unfiltered + 16k logged-in training games, single model, 10 seeds. Each seed uses the same split for every arm, so the deltas are paired. Thresholds are anchored on 693 tournament games. Lower unf@N is better.

| Arm | AUC | unf@99% | unf@95% | Δ unf@95% (paired) |
|---|---|---|---|---|
| baseline (69) | 0.9280 ± 0.0034 | 28.1 ± 1.0% | 21.1 ± 0.9% | — |
| + glances only | 0.9277 ± 0.0040 | 27.3 ± 0.8% | 20.8 ± 0.6% | −0.3 ± 1.0pp |
| + bump assists (no glances) | 0.9282 ± 0.0035 | 27.8 ± 0.7% | 21.1 ± 0.8% | +0.0 ± 0.8pp |
| + all 13 bump features | 0.9279 ± 0.0034 | 27.6 ± 0.4% | 21.0 ± 0.4% | −0.1 ± 0.7pp |

All deltas are smaller than one paired standard deviation. In the +all arm, `glance_rate` is the most useful bump feature by gain, at rank 20. The assist features rank 50 and below. The role and snail features (by snail rider, on snail eat) are near the bottom.

## Why it doesn't help

On its own, each feature separates the classes, and tournament games score higher than logged-in games, which score higher than unfiltered games:

| Feature | Univariate AUC | Unfiltered | Logged-in | Tournament |
|---|---|---|---|---|
| `total_glances` | 0.790 | 18.7 | 40.4 | 53.9 |
| `bump_assists` | 0.755 | 1.39 | 3.81 | 5.29 |
| `bump_assist_kill_frac` | 0.676 | 0.056 | 0.090 | 0.103 |
| `bump_assists_by_warrior` | 0.701 | 0.30 | 1.09 | 1.52 |
| `bump_assists_by_snail_rider` | 0.541 | 0.08 | 0.20 | 0.28 |
| `total_kills` (existing) | 0.782 | 20.1 | 38.4 | 47.3 |

Raw counts mostly measure how long and how busy a game was, which `total_kills`, duration and the event rates already capture. The normalized versions (`bump_assist_kill_frac`, `glance_rate`) still carry some skill signal, but the hard cases the classifier gets wrong sit near the tournament threshold. There, the timing features (`first_event_cab_*`, `time_to_6_carry`, `bot_count`) are what separate them. Snail-rider and snail-eat assists are too rare (≈0.2 per game) to matter.

## Reproducing

```
python -m game_quality_classifier.train_quality_classifier --bump-ablation --seeds 10
python -m game_quality_classifier.train_quality_classifier --bump-assists   # single run with the 82 features
```

Features are cached as `quality_cache/{name}_bump.parquet`, and the per-seed results go to `quality_cache/bump_ablation.csv`. The Rust port (`kq-rs/src/quality.rs`) does not compute the bump features. Its default 69 are unaffected.

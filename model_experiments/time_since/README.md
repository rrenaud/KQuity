# Time since last event: do the clocks help the win-probability model?

[Summary](#summary) · [Features](#features) · [Setup](#setup) · [Results](#results) · [Why it does not help](#why-it-does-not-help) · [Reproduce](#reproduce)

## Summary

Twelve opt-in features (`--time-since` / `time_since=True`) give the seconds since each team's most recent queen death, warrior death, drone death, gate flip, snail push and berry. The question was whether the time since events that swing back and forth between the teams carries signal that the 52-feature state misses.

**It does not, at a level worth using.** On 20,000 held-out quality-filtered games the full set changes log loss by +0.00003 (seed 42) and +0.00011 (seed 7). Both 95% game-bootstrap intervals straddle zero. On the 693-game late tournament holdout it shows about -0.001 for both seeds, but both intervals include zero too. Ablations that add one kind at a time, and a control that adds only the game clock, look the same. Martingale R moves from 1.08 to 1.08 (1.079 → 1.075, 1.085 → 1.079), which is no change.

The features stay in the code as opt-in columns, like berry difficulty, so they cost nothing when they are off. There is no reason to switch the preferred model.

## Features

Per team, in the order of `fast_materialize.TIME_SINCE_KINDS` (blue 6, then gold 6):

| Kind | Marked when |
|---|---|
| `queen_death` | this team's queen dies |
| `warrior_death` | a warrior of this team dies (wings before the kill) |
| `drone_death` | a drone of this team dies |
| `gate_flip` | a gate changes to this team's color (re-tagging an own-color gate does not count) |
| `snail_push` | a rider of this team starts the snail (`getOnSnail`, `snailEat`) |
| `berry` | a berry goes into this team's hive (deposit or kick-in, by either team) |

A value is `event_ts - last_ts`, and a kind that has not happened yet counts from gamestart. As with every feature, the state is read before the current event is applied. The columns follow the 52 base features, or the berry difficulty pair when that is on as well (64 or 66 columns). `symmetry.swap_teams`, `kq --symmetry-augment` and the symmetry metric swap the blue and gold halves. Rust and Python agree bit for bit on both the CSV and codec paths (`kq-rs/parity_test.py::*time_since*`).

## Setup

- Train: the top 62,000 quality-filtered games, `--drop 0.5`, symmetry-augmented (about 13M states). Two drop seeds (42 and 7) give two training sets.
- Model: LightGBM, 100 leaves, 100 trees, defaults otherwise. That matches the preferred model's shape at a third of its data.
- Validation: the next 20,000 quality-filtered games (games 62,001 to 82,000, `--drop 0.8`, not augmented, about 690k states).
- Holdouts: `late_tournament_games` (693 games) and `late_tournament_games_2026` (141 games), symmetry-augmented, all states. Holdout games are removed from training.
- Noise: a 2,000-sample bootstrap over games of the per-game summed log-loss difference against the baseline from the same training set.

## Results

Log-loss change against the 52-feature baseline (negative is better), with the 95% game-bootstrap interval:

| Variant | Val 20k, seed 42 | Val 20k, seed 7 | Tournament, seed 42 | Tournament, seed 7 |
|---|---|---|---|---|
| all 12 time-since | +0.00003 [-0.00027, +0.00033] | +0.00011 [-0.00019, +0.00042] | -0.00089 [-0.00265, +0.00080] | -0.00128 [-0.00294, +0.00022] |
| queen death only | +0.00011 [-0.00010, +0.00033] | +0.00012 [-0.00011, +0.00037] | -0.00150 [-0.00324, +0.00012] | -0.00115 [-0.00241, +0.00013] |
| berry only | +0.00015 [-0.00006, +0.00035] | | -0.00069 [-0.00200, +0.00050] | |
| game clock only | -0.00004 [-0.00027, +0.00018] | | -0.00016 [-0.00174, +0.00133] | |
| all 12 + clock | +0.00003 [-0.00028, +0.00034] | | -0.00085 [-0.00229, +0.00050] | |

Baseline log loss is 0.5645 on validation and 0.5640 on the tournament holdout. Single-kind runs on the tournament holdout with seed 42 (warrior death +0.00044, drone death -0.00020, gate flip -0.00005, snail push +0.00024) are all inside their intervals as well. Full numbers, including AUC, Brier, log loss by game phase and split gain, are in `results.json`.

The small tournament-only gain could mean that the clocks help a little in high-level play. With 693 games it cannot be told apart from noise, and the 20k-game in-distribution set shows nothing.

## Why it does not help

On the validation set, the log-loss change stays within ±0.001 in every window right after each kind of event (0-3 s, 3-8 s and 8-20 s after the most recent event of either team). That includes the 0-3 s window after a queen death, where the respawn timer ought to matter most (-0.0005).

The base state already records what each of these events changed: eggs, worker upgrades lost on death, gate colors, snail position and velocity, and the berries in each hive. What a clock adds is hidden state, such as who is still respawning or how long a gate has stood. The model either learns that from the base features already or finds it too weak to use.

## Reproduce

```
cd kq-rs && cargo build --release --workspace && cd ..
K=kq-rs/target/release/kq; D=../KQ_hivemind_data; mkdir -p data
$K materialize --bin $D/late_tournament_games/encoded/all_games.kqg --time-since --symmetry-augment --out data/hold
$K materialize --bin $D/late_tournament_games_2026/encoded/all_games.kqg --time-since --symmetry-augment --out data/hold26
$K materialize --bin $D/quality_filtered/encoded/all_games.kqg --max-games 62000 --drop 0.5 --time-since --symmetry-augment --out data/train
$K materialize --bin $D/quality_filtered/encoded/all_games.kqg --max-games 62000 --drop 0.5 --seed 7 --time-since --symmetry-augment --out data/train2
# validation: games 62,001-82,000 (materialize --max-games 82000 --drop 0.8, keep the game ids not in train)
python model_experiments/time_since/train_ablations.py data base,ts,only_queen_death,only_berry,clock,ts_clock res_s1.json train
python model_experiments/time_since/analyze.py train ts,only_queen_death,only_berry,clock,ts_clock data
```

Each training run takes about 90 s on 4 cores and uses about 9 GB of RAM.

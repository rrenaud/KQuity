# Time since last event: do the clocks help the win-probability model?

[Summary](#summary) · [Features](#features) · [Setup](#setup) · [Results](#results) · [Why it does not help](#why-it-does-not-help) · [Thrashing](#thrashing) · [Gate age](#gate-age) · [Last known positions](#last-known-positions) · [Reproduce](#reproduce)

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

## Thrashing

How often does state flip back and forth quickly, and does the model handle it? The test used all states of 19,937 held-out QF games (games 62,001 to 82,000, 124 s on average) and a baseline trained with `kq train` (seed 42). A flip-back is the same thing reversing within 5 s (3 s for warrior trades). The reversal column is the slope of the prediction change over the next 10 s regressed on the jump at the event. A martingale gives 0, and -0.4 means 40% of the jump comes back.

| Event | Per game | Flip-backs per game | Mean abs jump | Reversal slope (ordinary / flip-back) | Share of prediction QV |
|---|---|---|---|---|---|
| Gate color change | 37.0 | 11.35 | 0.017 | -0.41 / -0.35 | 6.2% |
| Snail push | 15.7 | 3.53 | 0.005 | -0.09 / +0.15 | 0.6% |
| Queen death | 3.4 | 0.09 | 0.14 | +0.06 / +0.01 | 41.7% |
| Warrior death | 10.0 | 1.10 | 0.057 | +0.05 / +0.01 | 18.3% |

Thrashing is common only at gates, and there the model overreacts to every flip, not only to the flip-backs. Log loss in the 10 s after a flip-back is no worse than after an ordinary flip. Queen and warrior deaths, which carry most of the movement, slightly under-react.

## Gate age

The follow-up added 5 more opt-in features (`--gate-age` / `gate_age=True`): seconds since each gate last changed color, team-neutral and placed after the other opt-in columns. Baseline and gate-age models were trained with `kq train` on the same 62k games, two seeds, and evaluated on the 20k validation games and the tournament holdout (unaugmented):

| Set, seed | Log-loss change [95% CI] | Martingale R | Gate reversal slope | Mean abs gate jump |
|---|---|---|---|---|
| Val, 42 | +0.00004 [-0.00009, +0.00015] | 1.055 → 1.040 | -0.394 → -0.357 | 0.0171 → 0.0153 |
| Val, 7 | +0.00009 [-0.00002, +0.00020] | 1.059 → 1.045 | -0.391 → -0.358 | 0.0170 → 0.0154 |
| Tournament, 42 | -0.00086 [-0.00212, +0.00009] | 1.076 → 1.058 | -0.386 → -0.340 | 0.0176 → 0.0160 |
| Tournament, 7 | +0.00022 [-0.00048, +0.00088] | 1.084 → 1.065 | -0.392 → -0.348 | 0.0175 → 0.0160 |

Gate age makes the predictions a little calmer: R drops by 0.014 to 0.019 in all four runs, and gate jumps shrink by about 10%. It does not make them more accurate. Most of the gate overreaction (slope about -0.35) remains, probably because whether a gate flips back depends on where the queens are, which the state does not have.

## Last known positions

`--positions` (Rust CSV path only) adds 12 columns. Packed `.kqg` games keep no coordinates, so these features need the raw CSVs. Sightings come from every event that carries an x, y and a player: kills (killer and victim), glances (both players), gate tags (the queen of that color), gate reserves and uses, berry deposits, and snail mount, dismount, eat and escape. Glance and reserveMaiden events are read only for positions: they emit no rows and use no RNG draws, so the other columns are unchanged.

- Queens (6): per team, last known x in the snail frame, y / 1080, and seconds since that sighting. The median sighting is 2.3 s old.
- Warriors (6): per team, over its current warriors with a known position: the smallest distance to the enemy queen's last known spot (wrapping horizontally), the mean x and the mean sighting age (median about 6 s). These are NaN when the team has no warrior with a known position (18% of states).

The setup is the same as above, except for the data source. Two independent training sets came from logged-in games: A is shards 000-059 (55.8k games) and B is shards 100-159 (52.6k games), both `--drop 0.5` and symmetry-augmented. Validation is shards 060-079 (18.5k games, all states) plus the late tournament holdout (693 games). R and the gate reversal come from consecutive rows. This path vectorizes a few more events than the codec path, so its R values (about 1.19) are not comparable with the ones above. Only the differences within this table are.

| Train set, eval set | Queens: log-loss change [95% CI] | Queens + warriors: log-loss change | R (base → queens → all) | Gate reversal slope (base → queens → all) |
|---|---|---|---|---|
| A, val | -0.00003 [-0.00025, +0.00019] | -0.00024 [-0.00053, +0.00003] | 1.196 → 1.168 → 1.173 | -0.418 → -0.357 → -0.357 |
| A, tournament | +0.00033 [-0.00077, +0.00177] | +0.00042 [-0.00077, +0.00175] | 1.248 → 1.207 → 1.217 | -0.407 → -0.348 → -0.326 |
| B, val | +0.00012 [-0.00008, +0.00033] | +0.00005 [-0.00019, +0.00028] | 1.192 → 1.146 → 1.151 | -0.423 → -0.329 → -0.337 |
| B, tournament | -0.00030 [-0.00157, +0.00080] | -0.00035 [-0.00182, +0.00100] | 1.261 → 1.202 → 1.200 | -0.421 → -0.308 → -0.305 |

Positions do not improve accuracy. The new columns get 0.2 to 0.9% (queens) and 3 to 4% (queens + warriors) of the split gain. Like gate age, but more strongly, they calm the model: R drops by 0.03 to 0.06 and the gate overreaction shrinks by 15 to 27%. The queens give almost all of that. Queen position probably tells the model whether a fresh gate color will hold.

**Is a feasible-interaction graph worth building?** Not with this data, I think. The graph would need fresh positions, but sightings are a median of 2 s old for queens and 6 s for warriors. A queen crosses a large part of the map in that time, so "who can reach whom" would mostly be guessing. Positions that are this stale already add no accuracy as raw coordinates and distances. A graph built from them is unlikely to do better unless a denser position source turns up (per-frame positions or video).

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

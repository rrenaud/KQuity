---
search:
  exclude: true
---

# Modelling decision ablations

How much each modelling choice is worth to the Killer Queen win-probability model, measured on one common setup. Charts and the log of older experiments are on [the interactive sheet](index.html).

[The unit](#the-unit) · [The short version](#the-short-version) · [The sheet](#the-sheet) · [Who is playing](#who-is-playing) · [Feature ablations](#feature-ablations) · [Berries by map](#berries-by-map) · [Doublings and symmetry](#doublings-and-symmetry) · [How many games you need](#how-many-games-you-need) · [Setup](#setup) · [Caveats](#caveats) · [Files](#files) · [Reproduce](#reproduce)

## The unit

Everything is in milli-nats (mn): 0.001 nat of log loss, averaged within a game and then over games. Lower log loss is better, so a gain is a drop.

- A coin flip costs 1 bit, which is 693 mn.
- The reference model, LightGBM on 60 board features, costs 507 mn (0.731 bits) on 2026 tournament games.
- At today's data size, 1 mn is about what one more doubling of training games buys.

## The short version

- **Reading the board is most of it.** It takes a coin flip down by 186 mn.
- **Who is playing is the biggest thing the board leaves out.** TrueSkill is worth 61 mn when all ten players are known.
- **More games now buy little.** The last doubling, 91K to 182K games, was worth 1.0 mn.
- **Symmetry augmentation matters most when data is scarce.** It is worth 9.1 mn at 1,425 games and 0.8 at 182,447.
- **Feature and model tweaks are worth 1 to 3 mn each.** You need thousands of shared test games to see most of them.

## The sheet

Gain on 10,168 fresh 2026 tournament games, ± 95% interval. The two GRU rows are the exception: they come from 5-fold cross-validation on 211,896 mostly non-tournament games.

| Change | mn |
|---|---|
| Everything on the board: coin flip → full model (ln 2 = 693 mn down to 507) | 186 |
| TrueSkill, all ten players known (3,275 tournament games) | 61 ± 12 |
| TrueSkill, any rated tournament game (5,594 games, 5+ known seats or an inferred lineup) | 45 ± 7.3 |
| TrueSkill, averaged over every tournament game (a little under half have no rating) | 25 ± 5.2 |
| 128× the games: 1,425 → 182,447 (seven doublings) | 22 ± 3.3 |
| Memory of the last few games on the cabinet, no logins (from the log: GRU, 5-fold CV, per state) | 10 ± 0.7 |
| Symmetry augmentation at 1,425 games | 9.1 ± 1.2 |
| Doubling the games at 5,701 | 3.6 ± 0.5 |
| Averaging a GRU into CatBoost (5-fold CV on 211,896 mostly non-tournament games) | 2.6 ± 0.1 |
| Early-stopped LightGBM, not 100 leaves × 100 trees (learning rate 0.05, 43 leaves) | 2.6 ± 0.4 |
| Berry difficulty + game history, 52 → 60 features | 2.4 ± 1.1 |
| Quality filter, same number of games (tournament play only; it costs on casual games) | 1.5 ± 1.9 |
| Game history alone, 54 → 60 features | 1.5 ± 0.6 |
| CatBoost instead of LightGBM | 1.0 ± 0.5 |
| Doubling the games at 91,223 (the last doubling we have) | 1.0 ± 0.3 |
| Berry difficulty alone, 52 → 54 features | 0.9 ± 0.9 |
| Symmetry augmentation at 182,447 games | 0.8 ± 0.4 |
| Doubling states per game, 5% → 10% (half the rows, same games) | 0.4 ± 0.2 |
| Averaging 3 LightGBM seeds | 0.33 ± 0.08 |
| Doubling states per game, 10% → 20% | 0.2 ± 0.5 |
| Averaging P over the colour-swapped state at inference (model already trained with augmentation) | 0.11 ± 0.05 |

The quality filter's tournament gain is not clearly real, and on casual games the filter hurts: training on unfiltered data is 21 ± 2 mn better there.

## Who is playing

The rating enters as one number per game: the pregame blue-minus-gold skill logit, plus how many seats are known.

| 2026 games | Games | Board only | Board + rating | Worth |
|---|---|---|---|---|
| Tournament, all 10 known | 3,275 | 500 | 439 | 61 ± 12 |
| Tournament, 5–9 known | 2,319 | 511 | 489 | 23 ± 8.5 |
| Other competitive, 5–9 known | 2,387 | 543 | 534 | 9.1 ± 6.6 |

It helps most before the board has said much. By game clock, over all tournament games, rated or not, in mn per state:

| Game clock | States | Board only | Rating worth |
|---|---|---|---|
| 0–30 s | 21% | 646 | 41 ± 8.3 |
| 30–60 s | 21% | 558 | 26 ± 5.8 |
| 60–90 s | 18% | 507 | 18 ± 4.6 |
| 90–120 s | 13% | 493 | 15 ± 4.4 |
| 2–3 min | 15% | 504 | 12 ± 5.3 |
| 3–5 min | 9% | 524 | 8.5 ± 9.1 |
| 5 min + | 3% | 567 | 8.2 ± 23 |

Past 3 minutes there are too few states to tell the gain from zero.

By share of the game still to play, it fades steadily and stays above zero throughout. You only know this share after the game ends, so it describes games and can't be used live.

| Game left | Board only | Rating worth |
|---|---|---|
| 100–90% | 696 | 36 ± 8.6 |
| 90–80% | 690 | 36 ± 8.2 |
| 80–70% | 675 | 31 ± 7.6 |
| 70–60% | 644 | 28 ± 6.9 |
| 60–50% | 602 | 26 ± 6.3 |
| 50–40% | 557 | 21 ± 5.7 |
| 40–30% | 504 | 15 ± 4.6 |
| 30–20% | 444 | 12 ± 4.4 |
| 20–10% | 377 | 8.4 ± 3.4 |
| 10–0% | 278 | 4.8 ± 3.0 |

Outside tournaments the rating is worth less: 9.1 ± 6.6 mn with 5–9 players known, against 23 in tournaments. Only 10 of the 42,755 non-tournament games had all ten known.

When the rating is missing, a model trained this way loses 0.9 mn.

Late brackets are unsettled. On 525 late-tournament games from 2025 and earlier, ratings showed no gain, give or take 17 mn. On 1,238 late games from 2026 they gained 17 ± 9.

## Feature ablations

"Alone" is the gain over a coin flip with only that group. "Left out" is the loss when a retrained model lacks it.

| Group | Features | Alone | Left out |
|---|---|---|---|
| Berries in the hive | 4 | 40.9 ± 3.4 | 35.4 ± 3.4 |
| Workers (wings, speed, carried berries, bots) | 36 | 69.3 ± 4.0 | 19.4 ± 2.1 |
| Queen lives | 2 | 84.8 ± 4.2 | 18.3 ± 2.2 |
| Military: wings and speed | 20 | 68.9 ± 4.0 | 11.0 ± 1.4 |
| Snail position | 1 | 22.5 ± 2.6 | 10.5 ± 1.7 |
| Speed on workers | 10 | 59.3 ± 3.9 | 3.0 ± 0.8 |
| Gate control | 5 | 44.4 ± 3.1 | 2.9 ± 0.6 |
| Wings on workers | 12 | 62.9 ± 3.4 | 2.1 ± 0.4 |
| Recent history | 6 | 78.4 ± 3.2 | 1.5 ± 0.6 |
| Berry difficulty, given the raw count | 2 | 40.5 ± 3.4 | 1.0 ± 0.8 |
| Who carries a berry | 8 | 46.3 ± 2.6 | 0.9 ± 0.4 |
| Which map | 4 | 0.0 ± 0.0 | 0.4 ± 0.5 |
| Raw berry count, given the adjusted count | 2 | 38.5 ± 3.1 | 0.2 ± 0.3 |
| Snail velocity | 1 | 5.8 ± 0.7 | 0.0 ± 0.4 |
| Bot flags | 8 | −0.2 ± 0.7 | 0.0 ± 0.4 |
| Berries left on the map | 1 | 0.0 ± 0.0 | −0.1 ± 0.3 |

Berry counts are the hardest to replace, because nothing else says a hive is nearly full. Workers, gates and recent history are worth a lot alone and much less on top of the rest, because the other features carry most of the same information.

## Berries by map

Leaving out the berry features hurts four times as much on Twilight as on Day, in line with how often games there end on berries.

|  | Day | Night | Dusk | Twilight |
|---|---|---|---|---|
| Games that end on berries | 9% | 24% | 20% | 48% |
| mn lost without any berry count (4 features) | 17 ± 4.4 | 40 ± 5.7 | 32 ± 7.4 | 68 ± 9.9 |
| mn lost without berry difficulty, raw count kept (2 features) | −0.1 ± 0.4 | 0.1 ± 0.7 | 1.5 ± 2.7 | 4.3 ± 3.0 |

## Doublings and symmetry

| Games | Runs | Log loss | Cost of halving the games | Cost of no symmetry | Symmetry ÷ doubling | Same, other competitive |
|---|---|---|---|---|---|---|
| 1,425 | 113 | 529.2 | – | 9.1 ± 1.2 | – | – |
| 2,850 | 113 | 521.8 | 7.4 ± 1.2 | 6.9 ± 0.8 | 0.93 [0.78, 1.11] | 0.94 [0.82, 1.11] |
| 5,701 | 113 | 516.9 | 4.8 ± 0.7 | 4.9 ± 0.6 | 1.02 [0.88, 1.19] | 1.01 [0.89, 1.14] |
| 11,402 | 113 | 513.4 | 3.6 ± 0.5 | 3.5 ± 0.5 | 0.97 [0.84, 1.11] | 0.96 [0.87, 1.07] |
| 22,805 | 113 | 511.0 | 2.4 ± 0.4 | 2.5 ± 0.4 | 1.03 [0.86, 1.23] | 0.97 [0.84, 1.11] |
| 45,611 | 28 | 509.1 | 1.9 ± 0.4 | 1.7 ± 0.4 | 0.89 [0.68, 1.17] | 0.83 [0.67, 1.01] |
| 91,223 | 28 | 507.8 | 1.3 ± 0.2 | 1.2 ± 0.4 | 0.98 [0.69, 1.30] | 0.78 [0.57, 1.02] |
| 182,447 | 18 | 506.8 | 1.0 ± 0.3 | 0.8 ± 0.4 | 0.81 [0.43, 1.28] | 0.63 [0.37, 0.92] |

The ratio columns start from the full recipe at each size and compare two ablations: dropping symmetry augmentation, and dropping half the games.

- **Up to 23K games, symmetry is worth about one doubling.**
- **With more data it seems to be worth less.** At 182,447 games the ratio is 0.63 [0.37, 0.92] on other competitive games. On tournament games it is 0.81, and every interval includes 1.
- **More runs won't narrow the full-size interval much.** The number of test games is the limit there.

New games beat more states from the same games. With the same number of rows, all 182K games at 5% of states lose 0.4 mn, and half the games at 10% lose 1.0.

## How many games you need

One model's log loss on 10,168 games has a standard error of 2.7 mn, so always compare two models on the same games. Then two different questions need two different counts:

| Comparison | SD per game, mn | Actual effect, mn | Games to see it isn't zero | Games to measure it to ±1 mn |
|---|---|---|---|---|
| LightGBM → CatBoost | 18 | 1.0 | 1,200 | 1,300 |
| Drop the history columns | 30 | 1.5 | 1,600 | 3,400 |
| Drop berry difficulty | 43 | 1.0 | 6,600 | 7,100 |
| Add TrueSkill | 168 | 25 | 180 | 108,600 |

The counts are (1.96 × SD / effect)² and (1.96 × SD / 1 mn)². They treat games as independent. At the "isn't zero" count you detect the effect about half the time; double it for 80%.

**TrueSkill is the easiest to see and the hardest to measure exactly.** A strong feature moves predictions a lot, and each game has only one outcome. Suppose the board says 50% and the rating correctly moves it to 70%:

- The favourite wins 70% of the time, and you gain ln(0.7/0.5) = 336 mn.
- The other 30% is an upset, and you lose 511 mn.
- The average is +82 mn, with an SD of about 390.

Switching to CatBoost barely moves any prediction, so both its benefit and its noise are small.

Sessions matter for TrueSkill too. The same players stay for a whole session, so its gains are correlated between games, and it needs about 2.5 times as many games: roughly 450, not 180. The other three comparisons show little or no such effect.

## Setup

- Train: 182,447 quality-filtered games from before 2026-01-16. Test, all from after it: 10,168 tournament games, 42,755 other competitive games (every loadable non-tournament game passing the quality filter) and 10,000 casual ones.
- Reference: LightGBM, 60 features, 10% of states, symmetry augmentation, learning rate 0.05, leaves = 8·(n/5000)^0.47 (43 at full size), early stopping on 10% of games.
- 302 runs at 3 or more seeds per arm, plus 1,280 for the learning curve and symmetry (18 to 113 per size). Arms are paired by seed.
- Intervals combine a cabinet-day bootstrap with a t interval over seeds.

## Caveats

- The 2026 games were used in earlier experiments. Berry difficulty and history were partly chosen on them or on overlapping data, so those gains may be flattering.
- The full-size runs all train on the same 182,447 games, so their intervals don't cover having drawn a different pool.
- Effects don't add up: each is one change to the full recipe.
- Rows in the experiment log (`history.json`) use different holdouts and baselines, and many are per state, so compare them loosely.

## Files

- `prep.py`, `prep_wide.py`: build `cache/` (about 8 GB, git-ignored).
- `run.py`: the arms and the run queue. It writes one JSON and one per-game NPZ for each run to `runs*/` (not in the repo).
- `analyze.py`: writes `summary.json`.
- `gru_blend.py`: writes `gru_blend.json`.
- `history.json`: the older experiments, with sources.
- `build_page.py`, `build_doc.py`, `template.html`, `writeup_template.txt`: write `index.html` and this file.

## Reproduce

The TrueSkill arm also needs the pregame ratings file named in `run.py`, which is not in the repo.

From the repo root, with `~/envs/kquity/bin/python`. `run.py`'s docstring has the arm and seed options.

```
python model_experiments/numbers/prep.py
python model_experiments/numbers/run.py
python model_experiments/numbers/run.py --out runs_clock --only '^skill$'
python model_experiments/numbers/prep_wide.py
python model_experiments/numbers/run.py --out runs_wideskill --evals wide --lean --only '^(ref|skill)$'
python model_experiments/numbers/run.py --out runs_ratio --evals tourn,wide --lean --stride 3 --only '^(ref|nosym|n[1-7](_nosym)?)$' --seeds $(seq -s, 0 39)
python model_experiments/numbers/analyze.py
python model_experiments/numbers/build_page.py
```

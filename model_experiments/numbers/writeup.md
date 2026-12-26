---
search:
  exclude: true
---

# Numbers every Killer Queen modeller should know

How much each modelling choice is worth to the win-probability model, measured on one common setup. Charts and the log of older experiments are on [the interactive sheet](index.html).

[The unit](#the-unit) · [The short version](#the-short-version) · [The sheet](#the-sheet) · [Who is playing](#who-is-playing) · [Feature ablations](#feature-ablations) · [Berries by map](#berries-by-map) · [Doublings and symmetry](#doublings-and-symmetry) · [How many games you need](#how-many-games-you-need) · [Setup](#setup) · [Caveats](#caveats) · [Files](#files) · [Reproduce](#reproduce)

## The unit

Everything is in milli-nats (mn): 0.001 nat of log loss, averaged within a game and then over games. Lower log loss is better, so a gain is a drop.

- A coin flip costs 1 bit, which is 693 mn.
- The reference model, LightGBM on 60 board features, costs 507 mn (0.731 bits) on 2026 tournament games.
- At today's data size, 1 mn is about what one more doubling of training games buys.

## The short version

- **Reading the board is most of it.** It takes a coin flip down by 186 mn.
- **Who is playing is the biggest thing the board leaves out.** TrueSkill is worth 61 mn when all ten players are known.
- **More games now buy little.** The last doubling, 91K to 182K games, was worth 1.1 mn.
- **Symmetry augmentation matters most when data is scarce.** It is worth 13 mn at 1,425 games and 0.8 at 182,447.
- **Feature and model tweaks are worth 1 to 3 mn each.** You need thousands of shared test games to see most of them.

## The sheet

Gain on 10,168 fresh 2026 tournament games, ± 95% interval. The two GRU rows are the exception: they come from 5-fold cross-validation on 211,896 mostly non-tournament games.

| Change | mn |
|---|---|
| Everything on the board (693 → 507) | 186 |
| TrueSkill, all ten players known (3,275 games) | 61 ± 12 |
| TrueSkill, any rated game (5,594) | 45 ± 7 |
| TrueSkill, averaged over every game | 25 ± 5 |
| 128× the games (1,425 → 182,447) | 20 ± 4 |
| Symmetry augmentation at 1,425 games | 13 ± 7 |
| Memory of recent games on the cabinet, no logins (GRU, 5-fold CV, per state) | 10.3 ± 0.7 |
| Averaging a GRU into CatBoost (5-fold CV) | 2.6 ± 0.2 |
| Early-stopped LightGBM, not 100 leaves × 100 trees | 2.6 ± 0.4 |
| Berry difficulty + game history (52 → 60 features) | 2.4 ± 1.1 |
| Quality filter, same number of games | 1.5 ± 1.9 |
| Game history alone (54 → 60) | 1.5 ± 0.6 |
| Last doubling of games (91,223 → 182,447) | 1.1 ± 0.3 |
| CatBoost instead of LightGBM | 1.0 ± 0.5 |
| Berry difficulty alone (52 → 54) | 0.9 ± 0.9 |
| Symmetry augmentation at 182,447 games | 0.8 ± 0.4 |
| States per game, 5% → 10% | 0.4 ± 0.2 |
| Averaging 3 LightGBM seeds | 0.3 ± 0.1 |
| States per game, 10% → 20% | 0.2 ± 0.5 |
| Averaging over the colour-swapped state at inference | 0.1 ± 0.05 |

The quality filter's tournament gain is not clearly real, and on casual games the filter hurts: training on unfiltered data is 21 ± 2 mn better there.

## Who is playing

The rating enters as one number per game: the pregame blue-minus-gold skill logit, plus how many seats are known.

| 2026 games | Games | Board only | Board + rating | Worth |
|---|---|---|---|---|
| Tournament, all 10 known | 3,275 | 500 | 439 | 61 ± 12 |
| Tournament, 5–9 known | 2,319 | 511 | 489 | 23 ± 8 |
| Other competitive, all 10 known | 618 | 516 | 458 | 58 ± 24 |
| Other competitive, 5–9 known | 885 | 528 | 512 | 16 ± 12 |

It helps most before the board has said much: 41 mn in the first 30 seconds, 8 mn at 3–5 minutes. When the rating is missing, a model trained this way loses 0.9 mn.

Late brackets are unsettled. On 525 late-tournament games from 2025 and earlier, ratings showed no gain, give or take 17 mn. On 1,238 late games from 2026 they gained 17 ± 9.

## Feature ablations

"Alone" is the gain over a coin flip with only that group (one seed). "Left out" is the loss when a retrained model lacks it.

| Group | Alone | Left out |
|---|---|---|
| Berries in the hive | 41 | 35.4 ± 3.4 |
| Workers (wings, speed, carried berries, bots) | 69 | 19.4 ± 2.1 |
| Queen lives | 85 | 18.3 ± 2.2 |
| Military only (wings and speed) | 69 | 11.0 ± 1.4 |
| Snail position | 23 | 10.5 ± 1.7 |
| Speed on workers | 59 | 3.0 ± 0.8 |
| Gate control | 44 | 2.9 ± 0.6 |
| Wings on workers | 63 | 2.1 ± 0.4 |
| Recent history | 78 | 1.5 ± 0.6 |
| Berry difficulty, given the raw count | 40 | 1.0 ± 0.8 |
| Who carries a berry | 46 | 0.9 ± 0.4 |
| Which map | 0 | 0.4 ± 0.5 |
| Raw berry count, given the adjusted count | 39 | 0.2 ± 0.3 |
| Snail velocity | 6 | 0.0 ± 0.4 |
| Bot flags | 0 | 0.0 ± 0.4 |
| Berries left on the map | 0 | −0.1 ± 0.3 |

Berry counts are the hardest to replace, because nothing else says a hive is nearly full. Workers, gates and recent history are worth a lot alone and much less on top of the rest, because the other features carry most of the same information.

## Berries by map

Leaving out the berry features hurts four times as much on Twilight as on Day, in line with how often games there end on berries.

| | Day | Night | Dusk | Twilight |
|---|---|---|---|---|
| Games that end on berries | 9% | 24% | 20% | 48% |
| mn lost without berry features | 17 ± 4 | 40 ± 6 | 32 ± 7 | 68 ± 10 |

## Doublings and symmetry

| Games | Log loss | Next doubling | Symmetry |
|---|---|---|---|
| 1,425 | 526.6 | 6.5 ± 3.6 | 13.0 ± 6.6 |
| 2,850 | 520.1 | 4.1 ± 2.8 | 10.3 ± 5.3 |
| 5,701 | 516.0 | 3.2 ± 1.5 | 4.3 ± 1.3 |
| 11,402 | 512.8 | 2.3 ± 1.5 | 3.8 ± 1.2 |
| 22,805 | 510.5 | 1.6 ± 0.6 | 2.4 ± 0.6 |
| 45,611 | 509.0 | 1.2 ± 0.2 | 1.6 ± 0.5 |
| 91,223 | 507.8 | 1.1 ± 0.3 | 1.1 ± 0.5 |
| 182,447 | 506.7 | – | 0.8 ± 0.4 |

New games beat more states from the same games. With the same number of rows, all 182K games at 5% of states lose 0.4 mn, and half the games at 10% lose 1.1.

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

- Train: 182,447 quality-filtered games from before 2026-01-16. Test: 10,168 tournament, 10,000 other competitive and 10,000 casual games from after it.
- Reference: LightGBM, 60 features, 10% of states, symmetry augmentation, learning rate 0.05, leaves = 8·(n/5000)^0.47 (43 at full size), early stopping on 10% of games.
- 258 runs. Arms are paired by seed: 8 seeds for the learning curve and symmetry, 3 for the rest.
- Intervals combine a cabinet-day bootstrap with a t interval over seeds.

## Caveats

- The 2026 games were used in earlier experiments. Berry difficulty and history were partly chosen on them or on overlapping data, so those gains may be flattering.
- Effects don't add up: each is one change to the full recipe.
- Rows in the experiment log (`history.json`) use different holdouts and baselines, and many are per state, so compare them loosely.

## Files

- `prep.py`: builds `cache/` (6.7 GB, git-ignored).
- `run.py`: the arms and the run queue. It writes one JSON and one per-game NPZ for each run to `runs/` (34 MB, not in the repo).
- `analyze.py`: writes `summary.json`.
- `gru_blend.py`: writes `gru_blend.json`.
- `history.json`: the older experiments, with sources.
- `build_page.py`, `template.html`: write `index.html`.

## Reproduce

The TrueSkill arm also needs the pregame ratings file named in `run.py`, which is not in the repo.

From the repo root, with `~/envs/kquity/bin/python`. `run.py`'s docstring has the arm and seed options.

```
python model_experiments/numbers/prep.py
python model_experiments/numbers/run.py
python model_experiments/numbers/run.py --seeds 3,4,5,6,7 --only '^(ref|nosym|n[1-7](_nosym)?)$'
python model_experiments/numbers/analyze.py
python model_experiments/numbers/build_page.py
```

---
search:
  exclude: true
---

# Modelling decision ablations

How much each modelling choice is worth to the Killer Queen win-probability model, measured on one common setup. Charts and the log of older experiments are on [the interactive sheet](index.html).

[The unit](#the-unit) · [The short version](#the-short-version) · [The sheet](#the-sheet) · [Who is playing](#who-is-playing) · [Feature ablations](#feature-ablations) · [Doublings and symmetry](#doublings-and-symmetry) · [What depends on the map](#what-depends-on-the-map) · [How many games you need](#how-many-games-you-need) · [Setup](#setup) · [Caveats](#caveats) · [Files](#files) · [Reproduce](#reproduce)

## The unit

Everything is in milli-nats (mn): 0.001 nat of log loss, averaged within a game and then over games. Lower log loss is better, so a gain is a drop.

- A coin flip costs 1 bit, which is 693 mn.
- The reference model, LightGBM on 60 board features, costs 507 mn (0.731 bits) on 2026 tournament games.
- At today's data size, 1 mn is about what one more doubling of training games buys.

## The short version

- **Reading the board is most of it.** It takes a coin flip down by 186 mn.
- **Who is playing is the biggest thing the board leaves out.** TrueSkill is worth 61 mn when all ten players are known.
- **More games now buy little.** The last doubling, 91K to 182K games, was worth 1.1 mn.
- **Symmetry augmentation matters most when data is scarce.** It is worth 9.5 mn at 1,425 games and 0.8 at 182,447.
- **Feature and model tweaks are worth 1 to 3 mn each.** You need thousands of shared test games to see most of them.

## The sheet

Gain on 10,168 fresh 2026 tournament games, ± 95% interval. Negative means it costs. There are three exceptions. “Averaging a GRU into CatBoost” comes from 5-fold cross-validation on 211,896 mostly non-tournament games. Rows marked † are trained on games before 16 January 2026 and scored on 7,893 later tournament games, 3 runs each. The row marked ‡ compares the same 6,778 tournament games before and after on a random split, one training run each, and its interval leaves out run-to-run noise. TrueSkill is covered separately, under [Who is playing](#who-is-playing).

Indented rows are parts of the row above them, in the order they were added. The row marked ‡ is the exception: it is a separate comparison, and the gain above it already uses only the past.

| Change | mn |
|---|---|
| Everything on the board: coin flip → full model (ln 2 = 693 mn down to 507) | 186 |
| New GRU instead of CatBoost-60 (the GRU alone ties CatBoost; the three additions below, in this order, make the difference†) | 34 ± 7.1 |
| &emsp;↳ Memory of the last few games on the cabinet (first; no logins needed†) | 13 ± 3.5 |
| &emsp;↳ Ridge player strength (second, on top of memory†) | 16 ± 3.6 |
| &emsp;&emsp;↳ Each player’s past stats (from earlier games only†) | 15 ± 3.6 |
| &emsp;&emsp;↳ A fitted term per player (on top of past stats†) | 0.7 ± 0.7 |
| &emsp;↳ Attention across the ten seats’ stats (third, on top of both†) | 5.3 ± 3.2 |
| &emsp;↳ Making the GRU’s player and team inputs causal (a cost, not a fourth part: the 34 above already uses only the past‡) | −3.1 ± 1.9 |
| &emsp;↳ Auxiliary losses: next event, players’ next intents, how the game ends (already in the new GRU; 5-fold CV, 33,727 tournament games, 2 seeds) | 2.3 ± 1.8 |
| 128× the games: 1,425 → 182,447 (seven doublings) | 22 ± 2.8 |
| &emsp;↳ Doubling the games at 5,701 (the third of the seven) | 3.6 ± 0.5 |
| &emsp;↳ Doubling the games at 91,223 (the last of the seven) | 1.1 ± 0.2 |
| Symmetry augmentation at 1,425 games | 9.5 ± 1.2 |
| Averaging a GRU into CatBoost (5-fold CV on 211,896 mostly non-tournament games) | 2.6 ± 0.1 |
| Early-stopped LightGBM, not 100 leaves × 100 trees (learning rate 0.05, 43 leaves) | 2.6 ± 0.4 |
| Berry difficulty + game history, 52 → 60 features | 2.4 ± 1.1 |
| &emsp;↳ Berry difficulty alone, 52 → 54 features | 0.9 ± 0.9 |
| &emsp;↳ Game history alone, 54 → 60 features (on top of berry difficulty) | 1.5 ± 0.6 |
| Quality filter, same number of games (tournament play only; it costs on casual games) | 1.5 ± 1.9 |
| CatBoost instead of LightGBM | 1.0 ± 0.5 |
| Symmetry augmentation at 182,447 games | 0.8 ± 0.4 |
| Doubling states per game, 5% → 10% (half the rows, same games) | 0.4 ± 0.2 |
| Averaging 3 LightGBM seeds | 0.33 ± 0.08 |
| Doubling states per game, 10% → 20% | 0.2 ± 0.5 |
| Averaging P over the colour-swapped state at inference (model already trained with augmentation) | 0.11 ± 0.05 |

**The new GRU** is 34 mn better than CatBoost-60 on tournament games (505 → 471), and 18 better on other games. Without memory or player inputs, the GRU only ties CatBoost. Three additions make the difference, added in this order:

- **Session memory,** 13 mn: what each seat did in the last few games on the cabinet. No logins needed.
- **Ridge player strength,** 16 mn: one pregame number per game, from a penalized logistic regression on each player's past stats plus one term per player. The per-player terms account for only 0.7 ± 0.7 of it. Swapping in TrueSkill plus the same stats does slightly better, by 1.6 ± 0.8 mn.
- **Seat attention,** 5.3 mn: attention across the ten players' past stats.

The size of each step depends on that order, because the additions overlap. Retraining with and without each one, in mn:

| Addition | The other one | Without it | With it already in |
|---|---|---|---|
| Memory of the last few games | player strength | 13 ± 3.5 | 4.8 ± 2.5 |
| Player strength (TrueSkill + past stats) | memory | 25 ± 5.2 | 17 ± 3.8 |
| Ridge player strength | seat attention | 16 ± 3.6 | 2.2 ± 1.1 |
| Attention across the ten seats’ stats | ridge player strength | 19 ± 5.2 | 5.3 ± 3.2 |

Memory is worth much less once player strength is in. Ridge strength and seat attention read the same past stats and are mostly interchangeable. The last two rows both sit on top of memory.

Most of the gain is the new inputs, not the GRU itself: CatBoost given a pregame number built from earlier games, player stats and TrueSkill is only 3.8 ± 3.2 mn behind.

**Only the past is used.** The GRU and CatBoost are trained on games before 16 January 2026 and frozen. The pregame numbers are refitted every two months, using only games before that point, for training and test games alike. An earlier random split let the model train on games from the test nights and fit player terms on later games. It put the lead at 37 mn, and the per-player terms at 2.8. The design was still chosen on that random split, so some optimism may remain.

**Making the GRU’s player and team inputs causal costs 3.1 ± 1.9 mn** on tournament games (462 → 465), and 0.5 ± 0.7 on the rest. The old ridge inputs were fitted partly on each player’s later games, often from the same event, which a live model would not have. So this is an inflated score corrected, not a weaker model. Limiting the player ridge to earlier games costs 2.4 ± 1.4. Doing the same for the team inputs and stat averages costs 0.8 ± 1.8, which is not clear. Memory never used later games. All the player and team inputs together are still worth 24 ± 4.0 on top of memory. The 34 mn lead comes from a separate test that already uses only the past, so don’t subtract this from it. The change itself is described in [the state_seq write-up](https://github.com/rrenaud/KQuity/blob/main/state_seq/results_team_logit_overnight.md#fully-online-inputs).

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

### Which groups cover for each other

Leaving out one group can look cheap only because another carries the same information, so we also left out every pair of eight groups, three runs each. Read across a row: what that group costs to lose, in mn, once the column's group is already gone. Bold cells clearly differ from the first column, after correcting for checking 28 pairs.

| Cost to lose | Nothing else gone | Berries gone | Queen lives gone | Snail gone | Speed gone | Gates gone | Wings gone | History gone | Carried berries gone |
|---|---|---|---|---|---|---|---|---|---|
| Berries | 35 |  | 37 | **33** | 36 | 36 | 35 | **40** | 35 |
| Queen lives | 18 | 20 |  | **21** | **19** | **20** | 19 | **43** | 19 |
| Snail | 11 | **8.3** | **14** |  | 11 | **12** | **11** | 10 | 11 |
| Speed | 3.0 | 3.5 | **3.6** | 3.5 |  | 3.7 | **8.9** | 2.9 | **3.4** |
| Gates | 2.9 | 3.5 | **4.5** | **4.0** | 3.6 |  | 3.5 | **3.5** | 2.9 |
| Wings | 2.1 | 1.8 | 2.5 | **2.6** | **8.1** | 2.7 |  | 2.4 | **7.1** |
| History | 1.5 | **6.3** | **26** | 1.0 | 1.4 | **2.0** | 1.8 |  | 1.6 |
| Carried berries | 0.9 | 0.6 | 1.2 | 0.9 | **1.4** | 1.0 | **5.9** | 1.1 |  |

- **History is a backup for queen lives.** It costs 1.5 mn to lose normally, and 26 once queen lives are gone. It includes how long ago each queen was killed, so the model can partly work the lives back out.
- **Wings cover for speed and for carried berries,** and the reverse.
- **Berries and the snail go the other way.** Losing both costs 2.6 ± 1.3 mn less than the two losses added up.
- **Most other pairs are close to independent.** Their losses roughly add up.

## Doublings and symmetry

| Games | Runs | Log loss | Cost of halving the games | Cost of no symmetry | Symmetry ÷ doubling | Same, other competitive |
|---|---|---|---|---|---|---|
| 1,425 | 120 | 529.1 | – | 9.5 ± 1.2 | – | – |
| 2,850 | 120 | 521.8 | 7.4 ± 1.1 | 6.9 ± 0.8 | 0.93 [0.79, 1.11] | 0.95 [0.82, 1.10] |
| 5,701 | 120 | 517.0 | 4.8 ± 0.6 | 4.9 ± 0.5 | 1.02 [0.89, 1.18] | 1.01 [0.89, 1.14] |
| 11,402 | 120 | 513.4 | 3.6 ± 0.5 | 3.5 ± 0.5 | 0.98 [0.85, 1.12] | 0.97 [0.87, 1.07] |
| 22,805 | 120 | 511.0 | 2.4 ± 0.4 | 2.5 ± 0.4 | 1.04 [0.87, 1.24] | 0.96 [0.84, 1.11] |
| 45,611 | 32 | 509.1 | 1.9 ± 0.4 | 1.7 ± 0.4 | 0.93 [0.71, 1.20] | 0.86 [0.71, 1.04] |
| 91,223 | 32 | 507.9 | 1.3 ± 0.2 | 1.2 ± 0.4 | 0.96 [0.68, 1.27] | 0.78 [0.57, 1.01] |
| 182,447 | 23 | 506.8 | 1.1 ± 0.2 | 0.8 ± 0.4 | 0.80 [0.44, 1.21] | 0.62 [0.37, 0.89] |

The ratio columns start from the full recipe at each size and compare two ablations: dropping symmetry augmentation, and dropping half the games.

- **Up to 23K games, symmetry is worth about one doubling.**
- **With more data it seems to be worth less.** At 182,447 games the ratio is 0.62 [0.37, 0.89] on other competitive games. On tournament games it is 0.80, and every interval includes 1.
- **More runs won't narrow the full-size interval much.** The number of test games is the limit there.

New games beat more states from the same games. With the same number of rows, all 182K games at 5% of states lose 0.4 mn, and half the games at 10% lose 1.1.

## What depends on the map

Each number is what a decision is worth on that map in tournament games, in mn. ▲ and ▼ mark maps that differ from the four-map average with a 95% interval clear of zero; a few of those will be luck. **Bold** ones passed a stricter search and held up on 42,755 non-tournament games.

| Decision | Average map | Day | Night | Dusk | Twilight |
|---|---|---|---|---|---|
| All berry counts | 39.3 | **▼ 17.2** | 39.7 | ▼ 32.3 | **▲ 68.1** |
| Snail position | 9.8 | 9.3 | **▲ 14.0** | 12.9 | **▼ 3.1** |
| Queen lives | 17.8 | 19.8 | 17.5 | 20.6 | ▼ 13.1 |
| Berry difficulty | 1.4 | **▼ 0.0** | ▼ 0.1 | 1.5 | ▲ 4.3 |
| Workers | 19.2 | 21.1 | 19.7 | 16.9 | 19.1 |
| Speed on workers | 3.2 | 2.7 | 3.2 | ▼ 1.5 | **▲ 5.2** |
| Military: wings and speed | 10.9 | 12.1 | 10.8 | 9.9 | 10.8 |
| Gate control | 2.8 | 3.3 | ▼ 1.9 | ▲ 4.0 | 2.1 |
| Wings on workers | 2.0 | 1.8 | ▲ 2.8 | 1.9 | 1.5 |
| Recent history | 1.4 | 2.0 | 1.1 | 1.3 | 1.3 |
| Who carries a berry | 1.0 | ▼ 0.5 | 1.0 | 1.2 | 1.3 |
| Raw berry count | 0.2 | 0.0 | −0.1 | ▲ 0.7 | 0.2 |
| Which map | 0.4 | 0.3 | 0.5 | 0.3 | 0.3 |
| Snail velocity | 0.0 | 0.0 | 0.0 | 0.1 | 0.0 |
| TrueSkill | 24.5 | 22.1 | 29.2 | 23.8 | 22.9 |
| Berry difficulty + history | 2.7 | 1.7 | ▼ 1.1 | 2.5 | ▲ 5.6 |
| CatBoost, not LightGBM | 1.0 | 1.2 | ▼ 0.3 | **▲ 2.0** | 0.5 |
| Quality filter | 1.6 | 1.0 | 1.4 | 1.7 | 2.2 |
| Symmetry augmentation | 0.9 | 0.7 | 0.7 | 1.2 | 0.8 |
| Last doubling of games | 1.1 | 1.2 | 0.9 | 1.2 | 1.0 |
| *Games that end on berries* |  | 9% | 24% | 20% | 48% |
| *Games that end on the snail* |  | 8% | 10% | 6% | 1% |

- **Berries are the big one:** 68 mn on Twilight against 17 on Day, in line with how often games end on berries.
- **The snail hardly matters on Twilight.** Its position is worth 3.1 mn there and 14 on Night, against 9.8 on the average map.
- **Speed on workers matters most on Twilight:** 5.2 mn, against 3.2 on the average map. The dip on Dusk didn't hold up.
- **Berry difficulty does nothing on Day** (0.0 mn). It is the gain on top of the raw berry count. On Twilight it is worth 4.3. That narrowly missed the search, but the other games agree (+2.0 ± 1.0).
- **CatBoost's edge is largest on Dusk:** 2.0 mn, against 1.0 on the average map.

With 80 combinations, some will look special by luck. So the search used only tournament games (Benjamini-Hochberg, 5% false finds), and the other competitive games were the check. It found 10, and 7 held up:

| Decision | Map | Difference, tournament | Difference, other competitive | Held up |
|---|---|---|---|---|
| All berry counts | Twilight | +28.8 ± 7.8 | +25.1 ± 3.2 | yes |
| All berry counts | Day | −22.1 ± 4.4 | −15.6 ± 2.1 | yes |
| Snail position | Twilight | −6.7 ± 2.0 | −4.9 ± 1.1 | yes |
| Snail position | Night | +4.2 ± 2.9 | +3.1 ± 1.6 | yes |
| Speed on workers | Twilight | +2.1 ± 1.4 | +1.2 ± 0.7 | yes |
| Berry difficulty | Day | −1.5 ± 1.0 | −1.0 ± 0.5 | yes |
| CatBoost, not LightGBM | Dusk | +1.0 ± 0.6 | +0.5 ± 0.4 | yes |
| Speed on workers | Dusk | −1.7 ± 0.9 | −0.2 ± 0.5 | no |
| Gate control | Dusk | +1.2 ± 0.7 | +0.5 ± 0.5 | no |
| Gate control | Night | −1.0 ± 0.7 | −0.1 ± 0.4 | no |

No mark isn't proof of no difference. TrueSkill in particular is too noisy to split by map.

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
- 302 runs at 3 or more seeds per arm, plus 1,378 for the learning curve and symmetry (23 to 120 per size) and 84 for feature pairs. Arms are paired by seed.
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
- `interactions.py`: finds and checks the map differences, writes `interactions.json` (`--quick` uses the runs in `runs/`).
- `gru_blend.py`: writes `gru_blend.json`.
- `pairs.py`: reads the paired leave-outs (`run.py --only '^pair_' --out runs_pairs --evals tourn --lean`) and writes `pairs.json`.
- `online_cost.py`: scores the GRU before and after its player and team inputs were limited to earlier games, and writes `online_cost.json`.
- `time_split/`: sets up and runs the GRU and CatBoost on the time-ordered split. `new_gru_causal.py` scores them and writes `new_gru_causal.json`.
- `new_gru.py`: the same scoring for the older random split, in `new_gru.json`.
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
python model_experiments/numbers/run.py --out runs_maps --evals tourn,wide --lean --stride 3 --only '^(ref|loo_.*|feat52|catboost|unfiltered|skill)$'
python model_experiments/numbers/analyze.py
python model_experiments/numbers/interactions.py
python model_experiments/numbers/build_page.py
```

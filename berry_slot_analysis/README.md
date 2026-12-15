# How hard is each berry slot to run? (focus: Dusk and Twilight)

[Data](#data) · [Slot naming](#slot-naming) · [Map-level summary](#map-level-summary) · [Dusk](#dusk) · [Twilight](#twilight) · [Kick-ins: own team vs opponents](#kick-ins-own-team-vs-opponents) · [Do skilled drones choose differently?](#do-skilled-drones-choose-differently) · [A difficulty-adjusted berry count for win probability](#a-difficulty-adjusted-berry-count-for-win-probability) · [Learning the weights from win-model log loss](#learning-the-weights-from-win-model-log-loss) · [Reproducing](#reproducing)

**Interactive version:** [every metric for every map on one page](berry_slots.html).

Script: [`berry_slots.py`](berry_slots.py). Outputs: [`qf_results/`](qf_results/), with per-slot CSVs for all four maps, the map summary, every last-hole event, and one figure per map.

## Data

- **All 182,447 quality-filtered games** (`quality_filtered/encoded/all_games.bin` from `rrenaud/kq_hivemind_data`): Night 50,943, Day 49,185, Dusk 47,427, Twilight 34,892.
- 138,469 of these games (76%) have no bots on either team.
- Per-slot stats are stable across five equal slices of game id (2019–2026). The one trend is on Twilight: the top outer hole's share of first deposits rose from 15% to 27%, while the top inner hole's fell from 36% to 27%.
- An earlier draft used the 2,990 benchmark games in `tests/`. Those are mostly bot games, and bot drones follow scripted routes, so their slot patterns look quite different (for example, Dusk first deposits went to the bottom of `c2`). That draft is superseded.

## Slot naming

Slots are named in the **left-side team's view**. The right side is the mirror image, and both teams use the same canonical index. `cN` is the column, counted from the outermost column (c1) toward the map center. `rN` is the row within that column, counted from the top (r1 is the highest hole).

- **Twilight** (3 columns of 3/4/5 holes): c1 = 3 outer holes, c2 = 4 middle holes, c3 = 5 inner holes.
- **Dusk** (hex, 5 columns of 2/3/2/3/2 holes): c1 and c5 are the side pairs, c2 and c4 are the 3-hole columns, c3 is the center pair. The "top row" is the r1 hole of every column.

## Map-level summary

"Last hole" means a team has 11 of 12 slots filled. Wait time runs from the 11th fill to the 12th fill, and is censored at game end; medians are Kaplan–Meier estimates. Intervals are 95% bootstraps over games.

| map | econ wins | team reaches 11 | last hole: median open (s) | last hole: team loses | own-team kick-ins / game | opponent kick-ins / game | kick-ins as share of all fills |
|---|---|---|---|---|---|---|---|
| Day | 10% | 8% | 12.9 (12.6–13.4) | 16.4% (15.8–17.2) | 0.03 | 0.08 | 2.3% |
| Night | 20% | 15% | 13.7 (13.4–14.0) | 16.4% (16.0–16.9) | 0.19 | 0.25 | 4.5% |
| **Dusk** | 18% | 16% | **15.5 (15.1–16.0)** | **20.8% (20.3–21.3)** | **0.47** | **0.46** | **10.0%** |
| **Twilight** | 47% | 38% | 11.8 (11.6–12.0) | **21.8% (21.4–22.2)** | **0.96** | **1.04** | **11.6%** |

- **Dusk has the slowest last hole:** median 15.5 s, versus about 13 s on Day and Night.
- **Dusk and Twilight are the riskiest maps to sit at 11.** A team there loses about 21–22% of the time, versus 16.4% on Day and Night.
- **Twilight is the berry map:** 47% of its games end on berries. Its median last hole is the fastest, but a typical team reaches 11 there, and the variance across slots is large (below).
- **Kick-ins make up 10–12% of all berry fills on Dusk and Twilight,** versus 2% on Day. Workers do about two-thirds of the kicking and queens one-third (queens: 28–35% of kicks by map).

## Dusk

![Dusk slots](qf_results/slots_map_dusk.png)

- **The top row is where Dusk economic games stall.** Look at the five r1 holes (the top of each column). When one of them is the last hole, the median wait is 24–34 s, only 49% get filled before the game ends, and the team loses **33.7%** of the time (n = 3,852). For every other hole the median wait is 11–15 s and the team loses **16.4%** (n = 11,318).
- **The top of each 3-hole column (`c2r1`, `c4r1`) is filled first.** These two are 60% of first deposits, so they are almost never last (1% each). The top of the side pairs (`c1r1`, `c5r1`) and the center pair (`c3r1`) are not filled first, and they are the dangerous last holes. The top outer hole `c1r1` is last 15% of the time: median 34 s, 33% loss.
- **Most common last holes:** the middle of `c2` (`c2r2`, 16%), `c1r1` (15%) and `c1r2` (15%). The outer side pair `c1` accounts for 30% of last holes, the inner pair `c5` for 17%.
- **The middle of `c2` (`c2r2`) is the kick-in magnet.** It gets 53 own-team and 55 opponent kick-ins per 1,000 team-games, about 2× the next slot. Of the two outer holes, the top one (`c1r1`) is next at 31 own and 27 opponent.

## Twilight

![Twilight slots](qf_results/slots_map_twilight.png)

- **The outer column is the hard one, the inner column the easy one.** By column of the last hole:

  | last hole in | n | fills before game end | team loses |
  |---|---|---|---|
  | c1 (outer, 3 holes) | 8,992 | 61% | **27.4%** |
  | c2 (middle, 4 holes) | 11,406 | 68% | 21.8% |
  | c3 (inner, 5 holes) | 6,420 | 77% | **13.8%** |

- **Bottom outer (`c1r3`) and bottom middle (`c2r4`) are the usual last holes,** at 27% and 26% of 11-berry states. The bottom outer one is the costly one: median 15 s and 27% loss, versus 11 s and 20% for the bottom middle.
- **The single worst Twilight last hole is the top outer one (`c1r1`):** median 22 s, 32% loss. It is rarely last (3%), because it takes 22% of first deposits.
- **The bottom two inner holes are the easiest last holes:** `c3r5` 7 s and 10% loss; `c3r4` 8 s and 12% loss.
- **First deposits go along the top row:** top inner 29%, top middle 26%, top outer 22%.

## Kick-ins: own team vs opponents

Per 1,000 team-games, for each slot. Own-team means the kicker's team owns the hole; opponent means the berry went into the other team's hole and counted for them.

| Dusk slot | own | opp | | Twilight slot | own | opp |
|---|---|---|---|---|---|---|
| c2r2 (middle of c2) | **52.7** | **55.1** | | c3r3 (middle of inner) | **68.3** | **77.0** |
| c1r1 (top outer) | 30.8 | 27.2 | | c3r2 | 56.0 | 66.5 |
| c1r2 (low outer) | 19.2 | 19.7 | | c3r5 (bottom inner) | 51.4 | 46.9 |
| c2r1 (top of c2) | 18.3 | 15.3 | | c2r3 | 40.2 | 49.6 |
| c4r2 (middle of c4) | 17.3 | 17.3 | | c2r4 (bottom middle) | 42.8 | 45.8 |
| c3r2 (low center) | 15.6 | 14.6 | | c3r4 | 44.0 | 41.8 |
| c4r3, c2r3 (bottoms) | 15.2, 13.5 | 15.2, 14.6 | | c2r2 | 42.4 | 45.3 |
| c5r2, c5r1 (inner pair) | 14.2, 13.6 | 16.9, 13.4 | | c1r2, c1r3 (outer) | 35.2, 31.1 | 39.1, 38.0 |
| c3r1 (top center) | 11.8 | 11.9 | | c3r1, c1r1, c2r1 (tops) | 25.2, 20.3, 22.1 | 28.1, 21.4, 21.5 |
| c4r1 (top of c4) | 10.5 | 8.3 | | | | |

- **Own-team and opponent kick-ins happen at about the same rate on Dusk and Twilight,** both overall and slot by slot. On Day and Night opponent kicks outnumber own kicks 1.3–2.5×.
- **A kick fills the last hole in a few percent of 11-berry states.** On Twilight it is 2.3% by the own team and 2.7% by opponents. On Dusk it is 1.6% own and 2.3% opponent. Day is 0.9% and 1.9%.
- **The most-kicked hole on each map is the middle of a column:** `c2r2` on Dusk and `c3r3` on Twilight.

## Do skilled drones choose differently?

At each `berryDeposit`, the slots still open on that team are the drone's options. The **preference index** is the number of times a slot was chosen, divided by the number expected if the drone had picked uniformly among the open slots. An index of 1.0 means no preference.

| Dusk | all | runner (≥4 deps) | casual (≤2 deps) | | Twilight | all | runner | casual |
|---|---|---|---|---|---|---|---|---|
| c4r1 (top of c4) | 3.47 | 3.33 | 3.76 | | c2r1 (top middle) | 3.06 | 3.12 | 2.94 |
| c2r1 (top of c2) | 2.65 | 2.74 | 2.51 | | c3r1 (top inner) | 2.63 | 2.53 | 2.85 |
| c3r1 (top center) | 1.48 | 1.60 | 1.23 | | c1r1 (top outer) | 1.73 | 1.79 | 1.63 |
| c5r1 (top inner pair) | 1.16 | 1.24 | 1.01 | | c3r4 | 1.23 | 1.16 | 1.41 |
| c2r3, c4r3 (bottoms) | 1.02, 1.02 | 0.99, 0.96 | 1.08, 1.16 | | c3r5 (bottom inner) | 0.93 | 0.86 | 1.08 |
| c3r2 (low center) | 0.80 | 0.84 | 0.72 | | c2r3 | 0.50 | 0.55 | 0.40 |
| c1r1, c1r2 (outer pair) | 0.64, 0.65 | 0.72, 0.65 | 0.49, 0.65 | | c2r4 (bottom middle) | 0.47 | 0.49 | 0.42 |
| c2r2 (middle of c2) | 0.49 | 0.53 | 0.40 | | c1r3 (bottom outer) | 0.43 | 0.46 | 0.37 |

- **Everyone fills the top first.** On Dusk that means the tops of the 3-hole columns; on Twilight the whole top row. The bottom outer and middle holes on Twilight, and the outer pair and the middle of `c2` on Dusk, are avoided while alternatives exist.
- **Dedicated runners are slightly flatter than casual drones.** They take avoided holes (Dusk `c1r1`, `c2r2`; Twilight `c2r3`, `c1r3`) 1.2–1.5× as often relative to chance, which fits a player who has to finish the board. They don't pick a different set of holes.
- **The "no bots" split no longer means anything,** since 76% of these games qualify. A real skill comparison needs per-player ratings. The script takes `--skill-csv game_id,pid,skill` and adds top- and bottom-quartile preference columns.
- **The Dusk data suggests a risk worth testing with skill data.** Drones fill the tops of `c2`/`c4` early, but leave the top of the side pairs (`c1r1`, `c5r1`) and center pair (`c3r1`) for later, and those are the slowest and most-lost last holes. Do strong runners clear `c1r1` early to avoid that?

## A difficulty-adjusted berry count for win probability

Script: [`difficulty_feature.py`](difficulty_feature.py). Results: `difficulty_feature_results_3seeds.json`.

Each slot gets a difficulty weight `d_s` (mean 1 per map), fit on training games only. For each team:

`adj_count = 12 − Σ d_s over the team's empty slots`

This equals the raw berry count when all slots are equally hard. Three weightings were tried:

- **`lasthole`:** the slot's Kaplan–Meier median wait when it is the last hole, shrunk toward the map median. Weights run 0.7–1.5.
- **`pref`:** drone preference. A conditional logit on every deposit; a slot drones fill later counts as harder. Weights run 0.1–2.5.
- **`prefhalf`:** `pref` with the spread halved.

The protocol is the repo's standard one. Train on quality-filtered games minus the late-tournament holdout (163,597 games), drop 90% of states, add symmetry augmentation, and fit LightGBM with 100 leaves × 100 trees. Evaluate on the late-tournament holdout (693 games) and on a 10% random game split (18,192 games), using 3 seeds.

Change in log loss vs the 52-feature baseline, in thousandths (mean ± sd over 3 seeds; negative is better):

| variant | holdout | holdout, a team at 9+ berries | validation | Day | Night | Dusk | Twilight |
|---|---|---|---|---|---|---|---|
| **`lasthole` adjusted count, added** | **−1.68 ± 0.37** | **−10.1 ± 1.5** | **−1.14 ± 0.03** | −0.02 | −0.03 | **−2.20** | **−3.32** |
| per-slot filled bits (24 features) | −0.91 ± 0.40 | −4.3 ± 2.7 | −0.53 ± 0.12 | +0.43 | +0.37 | −2.00 | −1.33 |
| `pref` adjusted count, added | +0.05 ± 0.07 | +0.7 ± 1.2 | +0.06 ± 0.07 | +0.07 | +0.07 | +0.18 | −0.16 |
| `pref` + hardest empty slot | −0.05 ± 0.04 | +0.4 ± 1.0 | +0.04 ± 0.08 | +0.18 | +0.31 | −0.17 | −0.36 |
| `prefhalf` adjusted count, added | +0.03 ± 0.32 | +1.9 ± 2.4 | +0.14 ± 0.09 | +0.07 | +0.21 | +0.29 | −0.12 |
| `pref` replacing the raw count | +4.62 ± 0.41 | +19.1 ± 0.6 | +7.27 ± 0.16 | +5.60 | +6.81 | +7.65 | +10.33 |

- **The `lasthole` adjusted count is a real gain on every seed and both evaluation sets, and the gain is all on Dusk and Twilight.** Day and Night are unchanged. On states where a team has 9+ berries, holdout log loss falls by 0.010.
- **It beats giving the model all 24 slot bits.** One number per team built from last-hole wait times is easier for 100 trees to use than 24 separate bits.
- **Preference-based weights don't help, and they hurt badly as a replacement for the raw count.** Drones fill preferred slots first, so mid-game the empty slots are mostly the "hard" ones under `pref`. That drags the adjusted count below the raw count for nearly every team, so it shifts the count by habit rather than adding information.
- **Next steps:** a centered version that is a true drop-in for the raw count (raw count minus the excess difficulty of the empty set, relative to what's typical at that count); porting the feature to `kq-rs` for parity; and retraining the preferred model with it.

## Learning the weights from win-model log loss

Script: [`learn_weights.py`](learn_weights.py). Results: `learn_weights_results.json`.

The `lasthole` weights come from a proxy: how long a hole stays open when it is the last one. This test fits the weights to the win model's log loss instead.

Trees aren't differentiable in their inputs, so the weights are fit on top of frozen trees:

1. Split 160,000 training games into two halves. Train trees on the 52 base features on each half, and score the other half. Every state gets a tree margin `F` from trees that never saw its game.
2. Hold `F` fixed and fit `logit = F + h(z) − h(swap z)` by gradient descent. Here `z` is the two adjusted counts, the two raw counts, `F` and the map, and `h` is a small MLP. The weights are learned with it: positive, mean 1 per map, with an L2 pull toward `lasthole`.
3. Freeze the learned weights, rebuild the two adjusted counts, and run the standard 54-feature protocol (100 leaves × 100 trees, symmetry, 3 seeds).

On the frozen trees, the berry head confirms the signal is real. Log loss is 0.57052 for the trees alone, 0.57046 with unweighted counts, 0.56925 with `lasthole`, and 0.56906 with learned weights. Learning recovers only a sixth more than `lasthole` already gives.

Change in log loss vs the 52-feature baseline, in thousandths (mean ± sd over 3 seeds; negative is better). Training is now on 160,000 games of the rebuilt quality-filtered file, so the `lasthole` numbers differ a little from the table above:

| variant | holdout | holdout, a team at 9+ berries | validation | Day | Night | Dusk | Twilight |
|---|---|---|---|---|---|---|---|
| `lasthole` (shipped) | −1.61 ± 0.54 | **−11.6 ± 3.0** | −1.63 ± 0.14 | −0.09 | −0.17 | −3.66 | **−3.38** |
| learned, all maps | −1.70 ± 0.49 | −8.1 ± 3.9 | **−1.71 ± 0.07** | −0.37 | −0.37 | **−3.79** | −2.83 |
| learned, Dusk and Twilight only | −1.74 ± 0.32 | −11.1 ± 3.1 | −1.63 ± 0.09 | −0.09 | −0.30 | −3.69 | −3.07 |

- **Learned weights are no better than `lasthole`.** Every difference from `lasthole` is within seed noise, except two. Twilight validation is 0.3–0.55 thousandths worse. States where a team has 9+ berries are worse too.
- **The learned weights stay close to `lasthole`.** On Dusk the top-row holes remain the hard ones. The largest changes are a Dusk hole moving from 1.23 to 1.42 and a Twilight hole from 1.55 to 1.39.
- **What helps a smooth head doesn't carry over to trees.** The head gain over `lasthole` is 0.19 thousandths. The trees split the adjusted count on thresholds that the head never sees, so they don't pick it up.
- **Conclusion: keep the shipped `lasthole` weights.** The proxy already sits near the optimum for this one-number-per-team feature. Further gains need a different feature, not better weights.

## Reproducing

```
# from the public data repo
curl -L -o qf_all_games.kqg https://raw.githubusercontent.com/rrenaud/kq_hivemind_data/main/quality_filtered/encoded/all_games.kqg
python berry_slot_analysis/berry_slots.py --bin qf_all_games.kqg --out-dir berry_slot_analysis/qf_results --jobs 4   # ~50 s
```

`--csv '<glob>'` reads raw event CSVs instead, and `--skill-csv` adds the rated split.

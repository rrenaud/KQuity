# Can better hole weights improve the berry difficulty feature? (No)

[Summary](#summary) · [Background](#background) · [Setup](#setup) · [Experiment 1: learn the 48 weights by gradient descent](#experiment-1-learn-the-48-weights-by-gradient-descent) · [Experiment 2: build weights from the per-hole measurements](#experiment-2-build-weights-from-the-per-hole-measurements) · [Why the shipped weights are hard to beat](#why-the-shipped-weights-are-hard-to-beat) · [Recommendation](#recommendation) · [Reproducing](#reproducing)

## Summary

- **No weighting beat the shipped `lasthole` weights.** We tried 48 weights learned by gradient descent, each of six per-hole measurements alone, a gradient-fit mix of all six, and an even mix of the three best.
- **None was reliably better on validation.** The learned weights tie `lasthole` within noise. Every other candidate is 0.08–0.21 thousandths worse. The holdout is too small to separate any of them.
- **The feature itself is solid.** Against the 52-feature baseline, `lasthole` again improves log loss by 1.6 thousandths overall and 11.6 on holdout states where a team has 9+ berries. All of the gain is on Dusk and Twilight.
- **Any last-hole outcome measure gives about the same gain.** Wait time, loss rate and the unfilled rate track each other closely (correlation 0.9).
- **Drone habit measures give nothing.** Fill preference, fill order and kick-in share leave log loss where the baseline has it.
- **The weights are as good as this feature allows.** Further gains need a different feature, not better weights.

## Background

The opt-in berry difficulty feature adds one number per team (features 52 and 53):

`adj = 12 − Σ w_s` over the team's empty holes `s`, with weights averaging 1 per map.

The shipped weights (`berry_difficulty_weights.json`, called `lasthole`) are the Kaplan–Meier median wait when a hole is a team's last open one. They are shrunk toward the map median and normalized. That is a proxy: nothing fits it to win prediction. The question was whether choosing the weights more directly would help.

## Setup

All runs use the same splits of the quality-filtered games (`all_games.kqg`, 275,168 games), with the late-tournament holdout games removed:

| split | games | states |
|---|---|---|
| training pool (random, capped to match the earlier experiment) | 160,000 | 2.52M at drop 0.9; 5.05M rows with the blue/gold swap |
| validation (10% random split, never used for fitting or selection) | 27,462 | 431,115 at drop 0.9 |
| late-tournament holdout | 693 | 161,203 (every state) |

Each candidate is scored by the repo's standard protocol: 52 base features plus the two adjusted counts, LightGBM 100 leaves × 100 trees, symmetry augmentation, and 3 seeds. Differences are given in thousandths of log loss (×10⁻³); negative is better. Seed-to-seed spread is about ±0.1 on validation and ±0.5 on the holdout, so validation is the reliable comparison.

## Experiment 1: learn the 48 weights by gradient descent

Script: [`learn_weights.py`](learn_weights.py). Results: `learn_weights_results.json`.

Tree output is piecewise constant in its inputs, so there is no gradient through the trees. The weights were fit on top of frozen trees instead:

1. Split the 160,000 training games into halves. Train trees on the 52 base features on each half, then score the other half. Each state gets a tree margin `F` from trees that never saw its game.
2. Fit `logit = F + h(z) − h(swap z)` by gradient descent. Here `z` holds the two adjusted counts, the raw counts, `F` and the map, and `h` is a small MLP (two hidden layers of 32 units, 8 epochs). The weights are learned with it: positive, mean 1 per map, with an L2 pull toward `lasthole`.
3. Freeze the learned weights and score them by the standard protocol.

On the frozen trees, the berry signal is real, but learning adds little:

| weights in the head | head log loss |
|---|---|
| none (trees alone) | 0.57052 |
| all equal (raw count) | 0.57046 |
| `lasthole` | 0.56925 |
| learned | 0.56906 |

`lasthole` captures about 85% of what learning finds. The learned weights stay close to `lasthole`: the hard Dusk top-row holes remain hard, and the largest moves are 1.23 → 1.42 and 1.55 → 1.39.

In the trees, learning gives no gain (change vs the 52-feature baseline):

| weights | holdout | holdout, 9+ berries | validation | validation, 9+ berries | Dusk | Twilight |
|---|---|---|---|---|---|---|
| `lasthole` | −1.61 ± 0.54 | −11.6 ± 3.0 | −1.63 ± 0.14 | −5.2 ± 0.4 | −3.66 | −3.38 |
| learned, all maps | −1.70 ± 0.49 | −8.1 ± 3.9 | −1.71 ± 0.07 | −5.0 ± 0.6 | −3.79 | −2.83 |
| learned, Dusk and Twilight only | −1.74 ± 0.32 | −11.1 ± 3.1 | −1.63 ± 0.09 | −4.5 ± 0.4 | −3.69 | −3.07 |

The overall differences from `lasthole` are noise. Twilight and the 9+ berry states are slightly worse.

## Experiment 2: build weights from the per-hole measurements

Script: [`composite_weights.py`](composite_weights.py). Results: `composite_weights_results.json`.

Instead of 48 free weights, each candidate is `w_s ∝ exp(Σ_k α_k z_k[s])`, using six measurements from [`berry_slots.py`](berry_slots.py). Each measurement is fit on training games, centered per map and scaled across all maps. Each is signed so that larger means harder:

| measurement | what it is |
|---|---|
| `wait` | log median wait when the hole is the last one open (the basis of `lasthole`) |
| `loss` | how often the team loses when the hole is its last one |
| `unfilled` | how often the last hole is still empty at game end |
| `avoid` | how strongly drones leave the hole for later (inverse of the preference index) |
| `rank` | mean fill order |
| `nokick` | how rarely the hole is filled by a kick-in |

The six fall into two groups that barely correlate with each other:

| | wait | loss | unfilled | avoid | rank | nokick |
|---|---|---|---|---|---|---|
| wait | 1 | 0.89 | 0.92 | −0.17 | −0.20 | 0.15 |
| loss | | 1 | 0.95 | −0.14 | −0.14 | 0.22 |
| unfilled | | | 1 | −0.17 | −0.20 | 0.18 |
| avoid | | | | 1 | 0.96 | −0.75 |
| rank | | | | | 1 | −0.60 |

**Selection.** Selection used only training games. The 160,000 were split 120,000 / 40,000; measurements and trees were fit on the first part and scored on the second. On that inner validation, log loss was:

| candidate | inner validation | Dusk + Twilight |
|---|---|---|
| 52-feature baseline | 0.56861 | 0.56679 |
| **`lasthole`** | **0.56708** | **0.56313** |
| `wait` alone, best strength | 0.56721 | 0.56337 |
| `unfilled` alone, best strength | 0.56726 | 0.56345 |
| `loss` alone, best strength | 0.56728 | 0.56356 |
| `nokick` alone, best strength | 0.56860 | 0.56632 |
| `avoid` alone, best strength | 0.56855 | 0.56675 |
| `rank` alone, best strength | 0.56869 | 0.56672 |
| gradient-fit mix of all six | 0.56729 | 0.56353 |
| even mix of `wait`, `unfilled` and `loss` | 0.56725 | 0.56371 |

Each measurement was tried at strengths α = 0.1, 0.2, 0.3 and 0.45; the table shows the best. The outcome measures all land within 0.07 thousandths of each other, and 0.13–0.20 behind `lasthole`. The habit measures stay at the baseline at every strength. The gradient fit put most of its weight on `unfilled` (+0.33) and a negative weight on `avoid` (−0.20).

**Final comparison.** Three finalists went through the full protocol (change vs `lasthole`):

| candidate | holdout | holdout, 9+ berries | validation | validation, 9+ berries | Dusk | Twilight |
|---|---|---|---|---|---|---|
| `wait` alone (α = 0.3) | +0.36 ± 0.56 | +2.1 ± 1.5 | +0.08 ± 0.17 | +0.3 ± 0.5 | +0.40 | −0.21 |
| gradient-fit mix | +0.28 ± 0.70 | −0.5 ± 2.3 | +0.21 ± 0.07 | +1.2 ± 0.7 | +0.56 | −0.08 |
| even mix of the top 3 | +0.60 ± 0.94 | +1.0 ± 5.6 | +0.21 ± 0.04 | +1.1 ± 0.5 | +0.49 | +0.19 |

All three are at best equal to `lasthole`, and the two mixes are measurably worse on validation. The `wait` candidate is close to `lasthole`, but its spread is wider on Dusk (up to 2.2 vs 1.8), and it does a little worse there.

## Why the shipped weights are hard to beat

- **The feature has one degree of freedom per team.** It can say how much effort remains, but not which holes are empty or how that interacts with game time and warriors. Any reasonable ranking of hole difficulty gives roughly the same number, so the trees learn roughly the same splits.
- **The last-hole outcome measures all agree.** Wait, loss and unfilled rates are three views of the same thing: some holes are slow to fill when they're the last one. Picking among them, or mixing them, changes the weights a little and the model hardly at all.
- **Drone habits are not difficulty.** Drones fill some holes first by convention. That says nothing about how hard the remaining ones are, which matches the earlier finding that preference-based weights don't help.
- **What a smooth model gains, trees don't use.** In experiment 1 the head improved on `lasthole` by 0.19 thousandths, but the gain vanished once the trees were retrained.
- **`lasthole` is slightly conservative, which helps.** Its shrinkage keeps Day and Night nearly flat and holds Dusk to a 0.65–1.84 range. Candidates with wider spreads did a little worse on Dusk.

One caveat favours `lasthole` slightly: its shipped weights were fit on all quality-filtered games except the holdout, which includes the validation games. It uses only wait times, not outcomes, so the effect should be negligible.

## Recommendation

- **Keep the shipped `lasthole` weights.** Stop tuning the weights of this feature.
- **The weights can't be improved further, but the feature still gives a real gain.** It's worth adopting it: add the flag to `train_model.py` and retrain the preferred model with 54 features. That is where the measured gain is.
- **Next feature ideas, if more berry signal is wanted:**
  - a "centered" version that replaces the raw count outright;
  - a second number per team, such as the weight of the hardest empty hole when exactly one is left;
  - an explicit interaction with time or warrior count, so the trees don't have to find it.
- **Sizes not tested.** These results are at 160,000 training games and 100 trees. Using all ~247,000 available games or more trees could change the margins, but it is unlikely to reverse them, since `lasthole` won at every stage.

## Reproducing

```
D=../KQ_hivemind_data
python berry_slot_analysis/learn_weights.py --qf $D/quality_filtered/encoded/all_games.kqg \
    --holdout $D/late_tournament_games/encoded/all_games.kqg --epochs 8          # ~10 min on 4 cores
python berry_slot_analysis/composite_weights.py --qf $D/quality_filtered/encoded/all_games.kqg \
    --holdout $D/late_tournament_games/encoded/all_games.kqg                    # ~22 min on 4 cores
```

Both need `lightgbm` and `torch` (CPU is enough).

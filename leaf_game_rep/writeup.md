# Failed experiment: win-prob leaf occupancy as a game-quality representation

**Verdict: don't adopt.** A retry with tree subsets and a decay floor (below) didn't change it. The idea is to represent each game by how much of its time it spends in each leaf of the
win-probability model, and use that in the game quality classifier. That rep alone nearly matches the 69 hand
features. The best version (square-rooted, early-weighted) lowers the classifier's unfiltered pass rate by about
0.5–0.8 pp. But the training data it selects produces a win-probability model that is no better on tournament
play at the current selection size, and measurably worse at a tighter one. The hand-feature classifier stays.

[Summary](#summary) · [Idea](#idea) · [Setup](#setup) · [Results](#results) · [Downstream test](#downstream-test) · [Retry: tree subsets and decay floor](#retry-tree-subsets-and-decay-floor) · [What the SVD components mean](#what-the-svd-components-mean) · [Why it failed](#why-it-failed) · [Lessons](#lessons) · [Reproducing](#reproducing)

Interactive version with charts: [report.html](report.html). Full tables and per-step notes: [README.md](README.md).

## Summary

| step | finding |
|---|---|
| Leaf rep alone (10,000 dims) | Unf@95 21.5% vs 20.8% for the hand features: nearly as good with no hand-made features |
| SVD-32/64 of the leaf rep | Loses 1.5–2 pp alone; adds nothing to the hand features with uniform time weighting |
| Early weighting (exp(−t/60s)) | Best standalone weighting; the only kind of leaf feature that helps when combined |
| Fresh 2026 holdout | Gain shrinks to −0.2 to −0.6 pp at Unf@95; bootstrap intervals include 0 |
| Leakage control | Same gains with a win-prob model that never saw a logged-in game: not leakage |
| Internal nodes | Worse than leaves (+0.37 pp at Unf@95 alone) |
| Square root before SVD | Best version: −0.76 / −0.48 pp at Unf@95 (preferred / leak-control model), consistent |
| **Downstream win-prob log loss** | **Top 20%: +0.04 milli-nats on 2026 tournament games (tie). Top 10%: +1.23, worse** |
| Retry: first n trees, linear decay to floor x | All 100 trees and decay to 0 are best; sqrt-SVD alone then nearly matches the hand features (+0.8 pp Unf@95) |
| **Retry downstream** | **SVD alone: +0.38 (top 20%), +1.68 (top 10%). Hand + SVD: +0.28, +0.46. No arm beats the hand features** |

## Idea

The win-probability model already summarizes every game state: each of its 100 trees routes a state to one of 100
leaves. A game is a path through those leaves over time. The working guess was that junk games (button checks, half
lobbies, AFK sides, warmups) wander through different leaves than competitive ones. A per-game histogram of leaf
occupancy would then be a learned, game-agnostic quality representation, instead of 69 hand-written heuristics.

## Setup

**Representation.** Every materialized state of a game goes through `current_preferred_model.mdl` with
`pred_leaf=True`. For each tree, the game's weighted share of states in each leaf gives 10,000 sparse dims, about
1,400 nonzero per game. Each tree's block sums to 1, so game length is factored out. Weightings:

- uniform time: a state weighs how long it lasts;
- event: every state counts once;
- early: time × exp(−t/30s), exp(−t/60s), or a linear ramp-down to 0 at game end.

Variants: SVD-32 of the shares (fit on training games only); square root before the SVD (Hellinger); internal-node
shares (sum of the leaf shares beneath each node, 9,900 dims); 11 win-probability trajectory summaries (lead
changes, closeness, total variation).

**Classifier protocol.** As in `game_quality_classifier/train_quality_classifier.py`: 16K unfiltered vs 16K
logged-in games, 80/20 split per seed, LightGBM with early stopping. The metric is Unf@p: the share of held-out
unfiltered games scoring at or above the threshold that keeps p% of late-tournament games. Lower is better.
Arms are compared with 10 paired seeds.

**Evaluation sets.** Original: X02/X03 unfiltered shards anchored on the 693 late-tournament games. Fresh: 19,797
unfiltered 2026 games anchored on the 1,231-game 2026 late-tournament holdout. Neither fresh set took part in
choosing arms.

## Results

**Alone, the rep holds most of the quality signal.** Unf@95, 5 seeds:

| features | dims | Unf@99 | Unf@95 |
|---|---:|---:|---:|
| hand features | 69 | 27.9% | 20.8% |
| leaf shares, time-weighted | 10,000 | 30.4% | 21.5% |
| leaf shares, event-weighted | 10,000 | 30.1% | 22.0% |
| SVD-64 of leaf shares | 64 | 29.1% | 23.0% |
| trajectory summaries | 11 | 56.6% | 41.5% |

**Combined with the hand features, it helped by fractions of a point.** On the fresh holdout, Δ Unf@95 vs the
hand features, 10-seed mean ± paired SE. The leak-control win-prob model was trained on 155K games with no
logins, no tournament games, and none of the classifier's shards.

| added to the hand features | preferred model | leak-control model |
|---|---:|---:|
| SVD-32, exp60 leaves | −0.21 ± 0.17 | −0.16 ± 0.14 |
| SVD-32, √ exp60 leaves | **−0.76 ± 0.18** | **−0.48 ± 0.15** |
| SVD-32, exp60 internal nodes | +0.32 ± 0.13 | +0.30 ± 0.20 |
| SVD-32, √ exp60 internal nodes | +0.29 ± 0.21 | −0.36 ± 0.16 |
| trajectory + SVD-32, exp60 leaves | −0.21 ± 0.12 | −0.40 ± 0.13 |

These gains were consistent across both win-prob models, both recall levels and both eval sets, so they looked
real. The bootstrap over eval games still couldn't confirm them individually: seed-averaged, √ exp60 leaves were
−1.00 pp [−2.09, +0.25] at Unf@95.

## Downstream test

This is what decides the recipe: does the classifier pick better win-probability training data? `downstream.py`
uses a time split at 2026-01-16:

1. Two 5-bag quality classifiers (80% bootstrap): hand features (Q), and hand + SVD-32 of √ exp60 leaf shares (QH).
2. Both score all 924,215 games in unfiltered shards 000–925, all before the cutoff, with holdout games excluded.
3. The top 20% (184,843 games, close to the current recipe's size) or top 10% train a win-probability model with
   the preferred recipe (90% state drop, symmetry augmentation, 100 leaves / 100 trees), 3 seeds.
4. Log loss over all states of three eval sets, with a paired game bootstrap on seed-averaged per-game loss.

Milli-nats per state; Δ = QH − Q, positive = QH worse; seed SD ≈ 0.25:

| eval set | top 20%: Δ [95% CI] | top 10%: Δ [95% CI] |
|---|---|---|
| 2026 tournament (1,231 games) | +0.04 [−0.51, +0.58] | **+1.23 [+0.13, +2.29]** |
| old tournament (693 games) | −0.13 [−0.80, +0.54] | +1.09 [−0.36, +2.53] |
| 2026 unfiltered (5,000 games) | **+0.59 [+0.16, +1.04]** | **+1.93 [+1.15, +2.75]** |

The two selections share 92.3% of their games at 20% and 82.9% at 10%. The harm grows as they diverge, so the
games QH swaps in train worse than the ones it swaps out. QH's selections hold about 1% fewer states, far too
little to explain the gap: 60K → 180K games is worth about 1.6 milli-nats.

## Retry: tree subsets and decay floor

Two knobs, swept on the sqrt-SVD leaf features alone (H) and on top of the hand features (QH)
(`sweep_trees_floor.py`, fresh-holdout protocol, 10 paired seeds):

- **Trees:** keep only the first n of the win-prob model's 100 trees (n = 10, 25, 50, 100). Early trees make the
  coarse splits.
- **Floor:** weight = time × (1 − (1 − x)·t / game length), so the end of the game keeps weight x
  (x = 0 is the linear ramp-down, x = 1 uniform time).

Δ Unf@95 on the fresh holdout vs the hand features, pp (SE ≈ 0.15–0.25):

| floor x | H, 10 trees | H, 25 | H, 50 | H, 100 | QH, 10 trees | QH, 25 | QH, 50 | QH, 100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | +6.00 | +4.96 | +4.41 | **+0.81** | +0.01 | +0.36 | +0.41 | **−0.63** |
| 0.25 | +4.98 | +4.49 | +4.37 | +1.88 | +0.11 | +0.45 | +0.38 | −0.22 |
| 0.5 | +4.80 | +4.70 | +4.52 | +2.29 | +0.05 | +0.13 | +0.33 | −0.18 |
| 0.75 | +5.28 | +5.50 | +4.41 | +2.40 | +0.27 | +0.38 | +0.38 | +0.24 |
| 1 (uniform) | +5.31 | +5.54 | +4.41 | +2.18 | +0.22 | +0.42 | +0.66 | +0.20 |

- **More trees is better, with a jump from 50 to 100.** The coarse early trees lose 4–6 pp. The late, fine-grained
  trees carry most of the quality signal.
- **Steeper decay is better.** Decay to 0 beats every floor at 100 trees. With it, the sqrt-SVD features alone are
  within 0.8 pp of the hand features at Unf@95 and 0.2 pp at Unf@99: a learned representation that nearly
  replaces 69 hand-made features.

Downstream (`DS_ARMS=Q,H:lin0,QH:lin0 DS_TAG=downstream_lin python leaf_game_rep/downstream.py all`), same
protocol as above; Δ vs the hand features, milli-nats (`results_downstream_lin.txt`):

| arm | eval set | top 20%: Δ [95% CI] | top 10%: Δ [95% CI] |
|---|---|---|---|
| H (sqrt-SVD alone) | 2026 tournament | +0.38 [−0.30, +1.05] | **+1.68 [+0.25, +3.15]** |
| | old tournament | +0.42 [−0.44, +1.35] | **+1.93 [+0.06, +3.89]** |
| | 2026 unfiltered | +0.17 [−0.36, +0.69] | **+2.05 [+1.04, +3.05]** |
| QH (hand + sqrt-SVD) | 2026 tournament | +0.28 [−0.20, +0.74] | +0.46 [−0.48, +1.40] |
| | old tournament | −0.22 [−0.97, +0.57] | +1.10 [−0.12, +2.38] |
| | 2026 unfiltered | **+0.57 [+0.15, +0.97]** | **+1.48 [+0.75, +2.22]** |

Overlap with the hand-feature selection: H 84.8% (top 20%) and 66.7% (top 10%); QH 92.4% and 83.1%.

- **No arm beats the hand features.** At the current size (top 20%) both are within noise on tournament play;
  at top 10% the SVD-only classifier is worse on every set.
- **Same pattern as the first test.** The more a selection departs from the hand-feature one, the worse it trains.
  That holds even though the SVD-only classifier nearly matches the hand features on pass rate, and selects 15%
  different games at top 20% for only +0.38 milli-nats.

## What the SVD components mean

`interp_svd.py` takes the best variant: sqrt leaf shares, all 100 trees, linear decay to 0, SVD-32 fit on the
classifier's 32K training games. Each component is read three ways:

- **Game level:** Spearman correlation with the 69 hand features and the trajectory summaries.
- **State level:** for each state, the sum over trees of the component's loading on the leaf the state lands in,
  correlated with readable state quantities. The states come from 4 re-materialized shards.
- **Extremes:** the 300 highest- and lowest-scoring games.

Signs are oriented so + leans logged-in. In the win-prob features, label 1 = **blue** wins
(`fast_materialize.py:319`).

| # | variance | AUC logged-in vs unfiltered | reading | evidence |
|---|---:|---:|---|---|
| 1 | 0.4%* | 0.63 | **Long, unresolved games** | Game: gate uses +0.47, kills +0.40, distinct leaves visited +0.45, lead changes +0.38. State: both queens on spare lives (+0.63), empty hives (−0.63), early clock (−0.62), neutral gates (+0.51). Top games: 218 s median, 61 kills, 16 lead changes; bottom: 70 s, 27% economic wins |
| 2 | 11.9% | **0.88** | **Upgraded play vs bots and no gates** | Game: gate uses +0.87, first gate use by each drone (earlier = higher, −0.8). State: speed upgrades held +0.72, warriors on the map +0.71, bots −0.48. Top: 91% logged-in, 35 gate uses, 0.3 bots. Bottom: 0% logged-in, no gate uses, 7.7 bots on average, 44% economic wins |
| 3 | 4.1% | 0.58 | **Berry race** | Game: deposits +0.80, economic win +0.49, Day map −0.40. State: berries in hives +0.86, berries left on map −0.71, berry gap +0.58. Top: 76% economic wins; bottom: 92% military, no deposits |
| 4 | 3.1% | 0.50 | **Who leads the fight** (blue ↔ gold) | State: P(blue wins) +0.64, gold-minus-blue warriors −0.60, queen lives −0.54, gates −0.51, while gold has more berries (+0.41). Top: blue wins 93% |
| 5 | 2.4% | 0.50 | **Who leads on lives and berries** (gold ↔ blue) | State: gold-minus-blue queen lives +0.61, hive berries +0.54, P(blue) −0.44. Top: blue wins 17% |

\* The first component of an uncentered SVD mostly carries the mean, so its share of the variance around the
mean is small even though it holds most of the norm. On √ shares it also tracks how spread out a game's leaf
distribution is, since Σ√p is largest when time is spread over many leaves.

- **Component 2 is the quality axis.** It alone separates logged-in from unfiltered at AUC 0.88. It says what
  the hand features say about gates and drones (first gate use per drone, gate-use rate), and adds a state-level
  view: competitive games spend their time in states with warriors and speed drones on the map and no bots.
- **Components 4 and 5 are spent on which side is winning**, which has nothing to do with quality
  (AUC 0.50). The leaves are color-specific, and "blue ahead" vs "gold ahead" is a large source of variance.
  Symmetrizing the representation, by adding each state's color-swapped twin (`symmetry.swap_teams`) before
  taking leaf shares, would free those components for game-type structure.
- **Time with warriors and speed drones on the map is not one of the 69 features, but they cover it.** They predict
  component 2 with cross-validated R² 0.977. On a 5,828-game sample, time-averaged warriors on the map correlate
  +0.83 with component 2 but only +0.11 with what the hand features leave unexplained; adding four such
  time averages to the hand features raises R² from 0.960 to 0.976.
- **Side check: where speed drones die doesn't help** (`death_features.py`, `results_death_features.txt`). For
  speed-drone and plain-drone deaths, the mean distance to the nearest gate, the nearest wings gate, the own
  hive and the enemy hive are nearly the same in unfiltered, logged-in and tournament games (median about 205 px
  to a gate and 680 px to the own hive). The only difference is whether speed drones die at all (39% of
  unfiltered games vs 83% of logged-in), which gate-use counts already capture. Added to the hand features:
  +0.02 ± 0.16 pp at Unf@95 (no change).
- **Side check: gridded event-location histograms don't help either** (`grid_features.py`,
  `results_grid_features.txt`). Per-game share of each event type (drone, warrior and queen kills, glances,
  kick-ins, gate uses; snail mount, eat and escape along x) in each cell of a 4×2, 8×4 or 16×8 grid, mirrored
  into the acting team's frame. Added to the hand features: +0.38, +0.40, +0.31 pp at Unf@95 on fresh 2026
  games (slightly worse). Alone (8×4): AUC 0.892, Unf@95 35.3%. Pooling all event types into one grid
  (`results_grid_pooled.txt`) splits the two cutoffs: raw counts on 8×4 are +0.22 ± 0.14 pp at Unf@95 but
  −0.59 ± 0.18 at Unf@99; shares and per-minute rates do the same, smaller. With the 95% cutoff worse every
  time, this isn't a gain. Because the shipped filter uses the 99% threshold, this was re-checked with 20 seeds
  (`grid_confirm.py`, `results_grid_confirm.txt`): per seed, pooled counts are −0.46 ± 0.12 pp at Unf@99 on fresh
  games and −0.42 ± 0.11 on the older eval set, but with the 20 seeds averaged into one score (as the bagged
  production ensemble does) the change is −0.10 pp, 95% CI [−1.18, +0.84] when the tournament anchor is
  resampled too. The per-seed gain mostly averages away, and the 99% cutoff rests on about 12 tournament
  games, so sub-1 pp changes there can't be resolved. The clearest difference is where drones die:
  25% of drone kills happen in the killer's own half in unfiltered games vs 31–34% in logged-in and tournament
  games, and snail eats are more one-sided in unfiltered games (67% vs 53–55%).
- **Component 3 is economic vs military games**, mostly a property of how the game was won, which may be why
  the leaf features shift the selection toward a different mix of games without making it better.

## Why it failed

- **Pass rate is not the target.** Unf@p rewards separating logged-in from unfiltered games at fixed tournament
  recall. The leaf features improved that and still chose worse training data. A classifier can get better at the
  proxy while getting worse at the downstream goal.
- **A plausible mechanism (untested).** The leaf features describe each game as the current win-probability model
  sees it. A classifier using them may favor games the current model already fits well, which add less new
  information to the next model. That would also explain why the leak-control model's leaves, which don't share
  the preferred model's view, looked as good or better on pass rate.
- **Small pass-rate gains were never going to show downstream as gains.** A 0.5 pp change in Unf@95 moves a few
  thousand games at the margin of a 185K selection. Even if they were better games, the effect would be near the
  0.25 milli-nat seed noise. A harm can show, because the swapped-in games are systematically different.

## Lessons

- **Judge quality-classifier changes by downstream log loss from the start.** Pass rate at fixed tournament recall
  is a cheap screen, not evidence. This adds to the existing lesson that more data only helps if it is clean:
  "clean" has to be measured downstream.
- **Paired seeds plus an eval-game bootstrap are both needed.** Paired SE covered training noise only. The 693- and
  1,231-game tournament anchors made Unf@99 move with a handful of games, and 2–3 SE "wins" among 16 arms were
  expected by chance.
- **Leakage checks are cheap insurance.** The suspicion that leaves encoded "seen in training" was wrong, and a
  model trained on disjoint data showed it in under an hour.
- **Uncentered SVD on proportions needs a square root.** Raw shares let the leaves that every game visits dominate
  the components. √ (Hellinger) fixed that for leaves; nested internal-node shares stayed poor.

## Reproducing

All code is in `leaf_game_rep/` (data directories symlinked as in `CLAUDE.md`; caches are gitignored, about 5 GB in
total):

```
python leaf_game_rep/extract.py                        # Q, trajectory, uniform/event leaf shares
python leaf_game_rep/build_fresh_tournament.py         # 2026 holdout CSV from unfiltered shards
python leaf_game_rep/extract.py                        # again, for the fresh sets
python leaf_game_rep/extract_early.py                  # early-weighted leaf shares
python leaf_game_rep/experiment.py                     # first pass (5 seeds)
python leaf_game_rep/combos.py 32                      # combinations, original eval
python leaf_game_rep/fresh_check.py                    # fresh holdout
python leaf_game_rep/train_leak_model.py               # leakage-control win-prob model
LEAF_MODEL=leaf_game_rep/leak_model.mdl LEAF_OUT=leaf_game_rep/cache_leak python leaf_game_rep/extract_early.py
python leaf_game_rep/fresh_check.py cache_leak leak
NODE_W=exp60 SQRT_W=exp60,lin ARMS=Q,Q+Hexp60,Q+HNexp60 python leaf_game_rep/fresh_check.py cache_early sqrt_pref
python leaf_game_rep/downstream.py all                 # downstream log loss (~1 h on 4 cores)
LEAF_FLOORS=0.25,0.5,0.75 LEAF_OUT=leaf_game_rep/cache_floor python leaf_game_rep/extract_early.py
python leaf_game_rep/sweep_trees_floor.py               # first-n-trees x decay-floor sweep
python leaf_game_rep/interp_svd.py 5                    # interpret the first 5 SVD components
DS_ARMS=Q,H:lin0,QH:lin0 DS_TAG=downstream_lin python leaf_game_rep/downstream.py all
```

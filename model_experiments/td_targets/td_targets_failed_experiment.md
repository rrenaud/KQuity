# TD(λ) targets for the win-probability model: a failed experiment

[Summary](#summary) · [Idea](#idea) · [Setup](#setup) · [Results](#results) · [Why it failed](#why-it-failed) · [What went wrong in the process](#what-went-wrong-in-the-process) · [Salvage](#salvage) · [Lessons](#lessons) · [Reproduce](#reproduce) · [Files](#files)

Ran 2026-12-08/09. Conclusion: **don't use TD targets for the preferred model.** With a baseline whose capacity is scaled to the data, TD's gain is gone by 20–40k training games, and it is slightly harmful at 80k–160k. The preferred model is trained at 200k.

## Summary

| Training games | TD(n) − base(n), per-game log loss | Equivalent data multiplier |
|---|---|---|
| 5k | **−0.0020 ± 0.0006** | 2.7× |
| 10k | −0.0011 ± 0.0005 | 1.3× |
| 20k | −0.0004 ± 0.0005 | – |
| 40k | −0.0003 ± 0.0004 | – |
| 80k (1 seed) | +0.0001 ± 0.0004 | – |
| 160k (1 seed) | +0.0005 ± 0.0003 | – |

Negative means TD is better. Combined holdout (time + tournament, equal weight), 3 bagged seeds where shown.

- **Early result was inflated.** The first headline result, −0.0022 at 20k games with 3 seeds, came from a fixed 100-leaf / 100-tree baseline that was mis-sized for 20k games, plus a training/holdout split that later changed.
- **Scaled-baseline result.** Against a capacity-scaled baseline on the final data, the same setting gives −0.0004.
- **The theory held; the gain didn't.** TD behaved exactly as theory predicts for a variance reducer: large gain at small n, fading to zero. It was not worth enough to matter at production scale.

## Idea

Train on λ-returns instead of the final outcome y. The usual target is the hard 0/1 result of the game. A λ-return instead mixes in a value model's predictions for upcoming states:

- G_T = y at the last state;
- G_t = (1 − w)·V(s_{t+1}) + w·G_{t+1};
- w = 0.5^(Δt / half-life), where Δt is game seconds between states.

A half-life of ∞ is plain Monte Carlo, which is the baseline.

**Motivation:** an early-game state is close to a coin flip, but the hard label pulls each one to 0 or 1. Bootstrapping from V replaces most of that coin-flip noise with V's estimate. This lowers target variance at the cost of inheriting V's bias. Background explainers:

- [delta weights](https://claude.ai/artifact/ADWFNFk7hRUSrnD9E9LKzq)
- [martingale physics](https://claude.ai/artifact/HX37RLsEfPz7KSexQCapzZ)
- [plain vs recalibrated V](https://claude.ai/artifact/5D8b2ZMC8vyubttYqrcD5h)
- [quiz](https://claude.ai/artifact/H7cJrUCtwtrxizuCadknaY)

## Setup

- **Data:** the QF + LI pool (`quality_filtered` and `logged_in_games` `.bin` files), interleaved; the 52 standard features.
- **Value model V:**
  - cross-fitted with 2 folds split by game, so each game's targets come from a V that never saw it;
  - symmetrized: V = ½(p(s) + 1 − p(swap s));
  - fitted value iteration, 2 rounds;
  - optional **Platt recalibration** of V against training outcomes before bootstrapping.
- **Learner:** LightGBM `cross_entropy` objective (accepts soft labels), symmetry augmentation (swapped row gets 1 − target), 0.8 bagging so seeds differ.
- **Holdouts, weighted equally:**
  - *time*: newest 10% of the pool by game_id, 5,000 games sampled;
  - *tourn*: the 693 late-tournament games.
- **Unit of evidence:** paired per-game log-loss difference, TD minus baseline on the same games. Combined SE = √(se₁² + se₂²)/2.
- **Capacity:** for the final ladder, leaves and trees came from a per-size search (`capacity_vs_data.py`).
  - Best leaves grow as ≈ n^0.47: 8 at 5k, up to 40 at 160k.
  - Trees stay flat at about 240.
  - The split between leaves and trees is poorly identified (a flat ridge).

## Results

### 1. Small-scale exploration (5k, 35 leaves / 35 trees, old data, tournament holdout)

- **Plain V:** worse than the baseline at every half-life (best +0.003). A second round of value iteration made it worse.
- **Cause:** V was **underconfident** (Platt slope 1.19 → 1.25 across rounds). Bootstrapping from an underconfident V shrinks the targets toward 0.5, and each round compounds the shrinkage.
- **Recalibrated V:** about neutral (−0.0002 ± 0.0011).

### 2. 20k, fixed 100L/100T, 3 bagged seeds (old data)

| V | Half-life | Tournament holdout | Time + tourn combined |
|---|---|---|---|
| plain | 15 s | −0.0008 | −0.0011 |
| plain | 45 s | −0.0010 | −0.0014 |
| **recalibrated** | **15 s** | **−0.0020** | **−0.0022** (time −0.0024, tourn −0.0019) |
| recalibrated | 45 s | – | −0.0019 |

All seeds and both holdouts were negative, so this passed the multi-seed gate. The gain was concentrated after 30 s of game time, with about 0 before that. At 20k, V was well calibrated (round 1 slope 0.98, round 2 1.04–1.06), so recalibration mattered less than at 5k.

### 3. Doubling ladder with scaled capacity (final data)

Recalibrated V, 15 s half-life, 2 rounds. Each rung compares TD(n), base(n) and base(2n) on identical holdout games.

| n | seeds | TD(n) − base(n) | base(2n) − base(n) | TD(n) − base(2n) | data × |
|---|---|---|---|---|---|
| 5k | 3 | −0.0020 ± 0.0006 | −0.0014 | −0.0006 | 2.7 |
| 10k | 3 | −0.0011 ± 0.0005 | −0.0031 | +0.0020 | 1.3 |
| 20k | 3 | −0.0004 ± 0.0005 | −0.0006 | +0.0001 | 1.7 |
| 40k | 3 | −0.0003 ± 0.0004 | −0.0017 | +0.0014 | 1.1 |
| 80k | 1 | +0.0001 ± 0.0004 | −0.0007 | +0.0009 | – |
| 160k | 1 | +0.0005 ± 0.0003 | – | – | – |

"Data ×" = 2^(Δ_TD / Δ_doubling), i.e. how many times more baseline data TD is worth. Plot: `ladder_v2/ladder_scaling.png`.

**Control:** 20k on the final data with the old fixed 100L/100T gives −0.0010, against −0.0022 on the old data and −0.0004 with scaled capacity. So the data change and the capacity tuning each removed about half of the remaining gain.

**Trend fit:** Δ(n) = −a·n^(−b) + c gives b ≈ 0.39 ± 0.14 and an asymptote c ≈ +0.0012 ± 0.0006. The fitted curve crosses zero around 60k and predicts about +0.0005 at 200k. The floor is poorly determined, but the direction is robust.

### 4. Blending TD and hard labels (post hoc, on saved ladder predictions)

Logit-space average with weight α on TD, ×10⁻⁴ vs the baseline:

| n | α=0.25 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|
| 5k | −10.2 | −16.9 | −20.3 | −20.2 |
| 20k | −4.2 | −6.4 | −6.4 | −4.5 |
| 40k | −3.2 | −4.8 | −4.7 | −3.0 |
| 80k (1 seed) | −2.0 | −2.4 | −1.3 | +1.3 |
| 160k (1 seed) | −0.9 | −0.4 | +1.4 | +4.6 |

Averaging any two models gains something by itself, so I compared against a fair control. All seeds train on the same games, so averaging two baseline seeds isolates the gain from averaging alone. At 20k–40k, base + TD (−6.4, −4.8) beats base + base (−2.2, −2.0): the TD model's errors are partly independent of the baseline's. The blend gain also shrinks with n, and the 80k and 160k rungs have no seed control.

### 5. Drift test (side result, 20k, time holdout)

D = p(t + 15 s) − p(t), using the outcome if the game ends first. For a calibrated model, D should have mean 0 in every slice.

- **Warrior leads are overvalued:** up 2 warriors, D = −0.017 (t = −6.6); down 2, +0.020.
- **Egg leads are undervalued:** +2 eggs, D = +0.016 (t = +6.5).
- TD reduced the egg and probability-band drift but **not** the warrior drift.
- A GBDT predicting D from the features gets out-of-fold R² ≈ 0. The bias is small and spread out, not a pattern that's easy to learn.

## Why it failed

1. **It is a variance reducer, and variance falls with n anyway.** TD swaps outcome noise for V's bias. The outcome noise averages out as data grows, but V's bias does not, so the trade turns bad as n grows. The ladder traces exactly this.
2. **The early win was partly a regularization artifact.** A fixed 100-leaf / 100-tree model at 20k is oversized, and soft targets regularize it. Once the baseline's capacity was tuned, most of the "TD gain" disappeared. Any target trick should be judged against a tuned baseline.
3. **The bootstrap amplifies V's miscalibration.** An underconfident V shrinks the targets, and value iteration compounds it. Recalibration fixes the worst of this, but it is another source of error that the baseline doesn't have.
4. **The real bias isn't label noise.** The warrior-lead overvaluation holds with or without TD. It looks like missing information, most likely player skill, and target smoothing can't supply that.

## What went wrong in the process

- **The shared data changed mid-experiment.** Another session rewrote the QF and LI `all_games.bin` files at 1:26–1:35 AM PST on 2026-12-09, appending new games. The time cutoff is derived from the pool, so it moved from game_id 1,616,978 to 1,809,023, which changed both the training sets and the time holdout. This was only caught because absolute log losses stopped matching between runs. **Pin the time cutoff** (and ideally record a data hash in the results) for any future experiment that uses the time holdout.
- **The baseline wasn't tuned first.** The first scale-up compared TD against a fixed-capacity baseline. The capacity search should have come before any TD claim.
- **Seeds were spent on the wrong rungs.** The ladder used 3 seeds at 5k–40k and 1 at 80k–160k. The large-n effects are about 10⁻⁴ and needed the seeds most.
- **Only one half-life (15 s) was carried into the ladder.** The best half-life should grow with n, toward ∞ (the baseline), so the ladder slightly understates the best possible TD. Given the trend fit and the blend results, a longer half-life would at most approach the baseline at 160k, not beat it meaningfully.

## Salvage

- **Capacity schedule:** leaves ∝ n^0.47 with about 240 trees is a better baseline than fixed 100L/100T at every size we tested. It was tuned on the pre-rewrite data; re-check it on the current data before relying on it.
- **Logit blend of base + TD:** a small, real-looking gain at 20k–40k beyond the gain from averaging alone. It's probably not worth it at 200k, where a bagged baseline ensemble gives similar gains with less machinery.
- **Small data:** TD is worth about 2.7× data at 5k. If a model is ever trained on a small slice (one map, one cabinet, tournament-only, a new season), TD targets with recalibrated V are a reasonable option.
- **Drift test:** a cheap calibration-in-time diagnostic. The warrior/egg findings point at player-skill features as the next experiment.
- **Untested:** boosting from TD (TD trees as the start, then hard-label correction trees, concatenable into one `.mdl`). Since it's another variance reducer, expect any gain to fade with n like the others. A 20k–40k run would only rule it out (if it fails there, it fails at 200k); a win there would still need confirming at 200k.

## Lessons

1. **Tune the baseline's capacity at each data size before claiming a gain from a target or regularization trick.**
2. **Measure a trend across data sizes, not a single point.** For variance-reduction ideas, the small-scale gain is roughly a *ceiling* on the large-scale gain. Small experiments can kill such ideas cheaply, but can't confirm them.
3. **Put the seeds where the effect is smallest.**
4. **Freeze the data:** pin holdout cutoffs, and record data file hashes and mtimes in result JSONs.
5. **Report gains as "data multipliers" (2^(Δ/Δ_doubling)).** They extrapolate across n more sensibly than raw log-loss gaps.

## Reproduce

All runs use `~/envs/kquity/bin/python`, from `model_experiments/td_targets/`:

```bash
# single 20k run, recalibrated V, both holdouts
python td_experiment.py --n-games 20000 --half-lives 15 45 --rounds 2 \
    --num-leaves 100 --num-trees 100 --bagging --recal-v --seed 0
# capacity search, then the doubling ladder (launched under cw-job)
python capacity_vs_data.py --search smart --sizes 5000 10000 20000 40000 80000 160000
OUT=ladder_v2 bash run_ladder.sh main
KQ_LADDER=ladder_v2 python3 ladder_report.py
# drift test
python drift_test.py --n-games 20000 --k 15 --recal-v
```

## Files

- `td_experiment.py`: λ-returns, cross-fitted and symmetrized V, recalibration, paired evaluation on both holdouts.
- `capacity_vs_data.py`, `capacity_vs_data.json`: per-size leaves/trees search and the fitted schedule.
- `run_ladder.sh`, `ladder_report.py`, `ladder_v2/`: doubling ladder, per-run JSONs, saved predictions, report and plot.
- `ladder_v2_ctrl/`: the 20k fixed-capacity control on the final data.
- `results_tt_n20000_*`: 20k results on the old data, both holdouts. `results_n20000_*`: tournament holdout only.
- `drift_test.py`, `drift_n20000_k15_recal.json`: drift test.
- `overnight_plan.md`: the original plan and running log.

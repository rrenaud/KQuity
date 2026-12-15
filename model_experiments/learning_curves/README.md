# Learning curves, old and new

[New curves](#new-curves-fresh-2026) · [What changes](#what-changes) · [Old curves](#old-curves) · [Reproduce](#reproduce)

## New curves (fresh 2026)

![New learning curves](new_curves.png)

Run 2026-12-15 (`run.py`, results in `results.json`).

- **Setup:** the future_recipe split.
  - Training games are random subsets of the pinned pre-2026 pool: 182K quality-ranked games before 2026-01-16.
  - Each game keeps 10% of its states, and every training set is Blue/Gold swap augmented.
  - Evaluation uses the fresh 2026 tournament (10,168 games), competitive (10,000) and casual (10,000) sets.
  - Scores are mean per-game log loss in nats, with 2 seeds.
- **Arms:**
  - **LightGBM-52 and LightGBM-54 (berry):** the repo's fixed scaling schedule, from 15 leaves / 25 trees up to 100 / 100.
  - **Tuned LightGBM-54:** leaves ≈ 8·(n/5000)^0.47, the capacity search from td_targets; learning rate 0.05; 40-round early stopping on 10% of the training games.
  - **CatBoost-54:** depth 7, learning rate 0.05, up to 1,200 rounds, early stopping on the same validation games.

Mean per-game log loss on tournament games:

| training games | LGB-52 | LGB-54 | LGB-54 tuned | CatBoost-54 |
|---:|---:|---:|---:|---:|
| 2,500 | 0.5602 | 0.5579 | 0.5195 | 0.5192 |
| 10,000 | 0.5229 | 0.5219 | 0.5154 | 0.5136 |
| 40,000 | 0.5142 | 0.5130 | 0.5107 | 0.5096 |
| 182K (all) | 0.5109 | 0.5098 | 0.5086 | 0.5076 |

**At full data,** here is each arm's Δ against LGB-52 in milli-nats (± SE over games), with seeds 0 / 1:

| holdout | LGB-54 | LGB-54 tuned | CatBoost-54 |
|---|---|---|---|
| tournament | −1.08 / −1.07 (±0.41) | −2.33 / −2.31 (±0.42) | −3.19 / −3.38 (±0.41) |
| competitive | −1.67 / −1.73 (±0.42) | −2.79 / −2.76 (±0.45) | −3.15 / −3.15 (±0.46) |
| casual | −1.69 / −1.99 (±0.36) | −1.90 / −2.05 (±0.37) | −3.15 / −2.66 (±0.54) |

## What changes

1. **The fixed schedule badly underfits small data.** With only 25 trees at a learning rate of 0.1, LGB-52 at 2,500 games is 40 milli-nats worse than the tuned model. Tuned LightGBM trained on 2,500 games beats the fixed schedule trained on 20,000.
   - The true learning curve is much flatter than the old plots suggest. The tuned tournament loss falls only 11 milli-nats across a 73× increase in data.
   - "LGB plateaus quickly" holds even more strongly than the old curves show.
2. **The rating's data multiplier is overstated; its absolute gain is not.** `ratings_experiments.md` Experiment 9 claimed "5K games plus the rating beat 131K without it" and "≈26× data." Both rest on the fixed-schedule base curve, which is steep at small n mostly because of underfitting.
   - The rating's gain at 131K games (−0.024), where the schedule is close to adequate, is unaffected.
   - The multiplier needs redoing with a tuned baseline.
3. **About half of CatBoost's edge is tuning.** At full data on tournament games, the gains over LGB-52 break down as:
   - berry features: −1.1 milli-nats;
   - tuning LightGBM (smaller leaves, more trees, early stopping): another −1.2;
   - switching to CatBoost: a further −0.9 to −1.1. Over tuned LightGBM, CatBoost's gain is −0.9 to −1.1 on tournament games, −0.4 on competitive and −0.6 to −1.3 on casual. It is negative on both seeds and all three holdouts, but the paired SE of this particular difference was not computed. The competitive gap is small.
4. **Casual games are noisy at small n.** The 10K tuned arms are non-monotone there, and the band shows the spread.

**Caveats:**
- Two seeds only.
- The fresh 2026 sets have been inspected in earlier experiments, so this is not an untouched test.
- The berry weights were fit on the whole pre-cutoff pool, not separately per training subset. This adds a small leak of pool-level information into the small-n arms.

## Old curves

![Old learning curves](old_curves.png)

**Left: rating vs data.** `player_ratings/results_rating_vs_data.json` (Experiment 9). Fixed schedule, 2025 rated test games, mean ± std over seeds. The 1K and 2K points are dropped because they are noisy. See point 2 above for the multiplier caveat.

**Right: TD(λ) targets.** Measured against a capacity-tuned baseline, from `KQuity-td/model_experiments/td_targets/ladder_v2/ladder_report.json`. Combined time + tournament holdouts, 95% CI.

## Reproduce

Needs `/tmp/kquity_future` from `model_experiments/future_recipe/experiment.py`: its `train.bin`, and the `kq` binary built with the pre-cutoff berry weights. It also needs the KQuity-tq eval caches. Input hashes are recorded in `results.json`.

```bash
cw-job run --name "KQuity learning curves" --total 14 -- env OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1 \
  ~/envs/kquity/bin/python model_experiments/learning_curves/run.py     # ~14 min on 16 threads
~/envs/kquity/bin/python model_experiments/learning_curves/plot.py
```

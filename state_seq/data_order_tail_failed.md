# Failed experiment: finishing GRU training on tournament or high-quality games

[Summary](#summary) · [Question](#question) · [Setup](#setup) · [Results](#results) · [Curves](#curves) · [Why it failed](#why-it-failed) · [Caveats](#caveats) · [Not tried](#not-tried) · [Files and reproduction](#files-and-reproduction)

Run on 2026-12-30, 3:37 PM to 4:17 PM (Pacific): gpuq `run-20261230T225619Z-03e6aa9c83`. The code is based on commit a04dee4 (branch `t3/gru-win-prob-log-loss`). The branch `gru-wpll-data-order` used for the experiment was deleted; its full diff is kept here as [`data_order_tail_failed.patch`](data_order_tail_failed.patch).

## Summary

We tried spending the end of the GRU win-probability model's training on the most tournament-like games: either tournament games or the top 22% of games by quality score. **It doesn't help, and it hurts overall.**

| last part of training drawn from | all games | tournament | casual | top 22% by quality |
|---|---|---|---|---|
| tournament games, last 25% of steps | **+1.19** [+0.52, +1.80] | −0.16 [−1.63, +1.24] | +1.73 [+1.08, +2.38] | +1.80 [+0.36, +3.21] |
| top-quality games, last 25% | **+2.00** [+1.38, +2.58] | +1.13 [−0.14, +2.32] | +2.35 [+1.71, +3.00] | +1.09 [−0.12, +2.41] |
| top-quality games, last 50% | **+6.83** [+5.41, +8.22] | +2.79 [−0.38, +6.03] | +8.45 [+7.01, +10.02] | +3.14 [−0.09, +6.19] |

How to read the table:
- **Units:** the change in held-out log loss in mn/state (lower is better) against the same recipe trained in random order.
- **Data:** fold 0, with the logits of seeds 0 and 1 averaged.
- **Intervals:** paired game-bootstrap 95%.
- **Baseline:** random order scores 541.57 overall, 516.12 on tournament games, 551.74 on casual games and 550.69 on the top-quality 22%.

The best arm, a tournament tail, only ties on tournament games and costs 1.7 mn/state on casual ones. Top-quality tails don't even help the top-quality games they train on.

## Question

The questions, and what we found:
1. **Does the trainer put tournament-like data first, or worse data at the end of each epoch?** No. `batches()` shuffles the games, sorts them by length within pools, then shuffles the batches. Quality and tournament status are spread evenly over every epoch.
2. **Does finishing training on the best data help, like the annealing phase in LLM pretraining?** Tested here. It doesn't.

## Setup

- **Recipe:** the current online GRU.
  - `--memory seat --rates attn --pregame oridge` with role seats.
  - Aux losses at ×1: next_event 0.3 + intent_next 1 + game_end 0.3.
  - 2 epochs, cosine learning rate.
  - Strict online holdout on fold 0 (`game_id % 5 == 0`, 30,766 test games).
- **Baseline:** the `aux1` arm of the aux-weight sweep (`runs/mem_aux_scale`). It used random order, and its last snapshot was also its best.
- **`--tail <set><frac>`:**
  - Total steps, epochs and the learning-rate schedule are unchanged.
  - The last `frac` of the steps are replaced with batches drawn only from the subset, using the same batching rules and a separate RNG.
  - Everything before the tail is identical to the baseline with the same seed: the early-stop curves match eval for eval up to step 1065.
- **`--select last`:** keep the final weights, not the best early-stop snapshot, so the tail's effect isn't undone by early stopping.
- **Subsets:**
  - `tourn`: tournament games (`team.npz` `tournament >= 0`): 33,727 games, 21.9% of the cache, 24,258 of them in training.
  - `qual`: quality rank under 0.22, where the rank is a game's position in `quality_filtered/encoded/all_games.kqg`, best first, as a fraction (`build_quality_rank.py` writes `qf_rank.npy`). 23,394 training games. The top 22% by quality is 53% tournament games.
    - 70.4% of cache games are ranked; logged-in-only games have no rank.
- **Passes over the subset:** a 25% tail covers each subset game about 1.7–1.8 times; a 50% tail about 3.4 times.

## Results

Test log loss for each seed, in mn/state:

| arm | seed 0 | seed 1 | 2-seed mean logit |
|---|---|---|---|
| random order (baseline) | 542.31 | 542.13 | 541.57 |
| tourn 0.25 | 544.89 | 543.02 | 542.76 |
| qual 0.25 | 545.20 | 544.24 | 543.57 |
| qual 0.5 | 550.09 | 550.44 | 548.40 |

Single seeds lose more than the two-seed means suggest: +0.9 to +2.9 for the 25% tails, and about +8 for the 50% tail. The tail arms vary more from seed to seed, so averaging their logits recovers part of the loss.

## Curves

Early-stop log loss at each eval, in mn/state. The early-stop set is 12,190 training-fold games held out from fitting. Evals are every quarter epoch:

| arm, seed | 0.25 | 0.5 | 0.75 | 1.0 | 1.25 | 1.5 | 1.75 | 2.0 |
|---|---|---|---|---|---|---|---|---|
| random, s0 | 569.29 | 551.72 | 554.69 | 550.84 | 548.14 | 544.88 | 542.75 | 541.76 |
| tourn 0.25, s0 | = | = | = | = | = | 544.40 | 543.60 | 543.97 |
| qual 0.25, s0 | = | = | = | = | = | 544.59 | 543.71 | 543.85 |
| qual 0.5, s0 | = | = | = | 550.33 | 551.29 | 547.58 | 549.13 | 549.29 |
| random, s1 | 554.29 | 552.84 | 546.21 | 553.82 | 544.55 | 542.78 | 540.40 | 540.11 |
| tourn 0.25, s1 | = | = | = | = | = | 543.04 | 541.80 | 541.44 |
| qual 0.25, s1 | = | = | = | = | = | 543.44 | 543.01 | 541.93 |
| qual 0.5, s1 | = | = | = | 549.50 | 552.82 | 546.33 | 547.55 | 547.09 |

"=" means identical to the baseline, because the tail hadn't started yet.

- **Tail improvement stalls.** At first the tail tracks the baseline, slightly ahead on seed 0. Then its improvement stalls while random order keeps improving through the last half epoch, when the learning rate is low.
- **The 50% tail stops improving after it starts:** 549 at the end against 550 at 1 epoch, while the baseline goes on to 541.

## Why it failed

- **The test set is mostly casual games (78%),** and the tail moves the model away from them. Casual games lose the most in every arm.
- **Annealing on the target distribution helps when the distributions differ a lot.** Here they mostly don't: tournament and top-quality games are the same game played by people from the same scene. The broad data gives better gradients than a narrow repeat.
- **Repetition overfits.** At 3.4 passes the 50% tail overfits the subset, and even the subset's own test games get worse (+3.1 on top-quality, +2.8 on tournament).
- **The quality rank doesn't mark the easy-to-predict games.** The top-quality slice (550.69) is about as hard as casual games overall (551.74), so focusing on it doesn't buy calibration on tournament games.

## Caveats

- One fold and two seeds. The interval for tourn 0.25 on tournament games (−0.16 [−1.63, +1.24]) can't rule out a small gain or a small loss there.
- Only end-of-training tails were tried, at the full schedule's learning rate. A tiny tail at a reduced learning rate, or upweighting the subset throughout training, wasn't tested.
- `--select last` against a baseline whose last snapshot was also its best is a fair comparison here. With `--select best` the tail arms would have reverted to their eval-6 snapshots, which aren't better than the baseline either.

## Not tried

These are cheap if someone wants them, but none look promising given the results above:
- a 5–10% tail;
- tournament games upweighted 2–3× in every epoch;
- weight averaging over late training (EMA or SWA). It might also help the mid-training snapshot noise in the [GRU auxiliary losses artifact](https://claude.ai/artifact/NyPnitYEUz5AD69LU8PqF4).

## Files and reproduction

- [`data_order_tail_failed.patch`](data_order_tail_failed.patch) applies to commit a04dee4 (branch `t3/gru-win-prob-log-loss`, on origin).
  - It adds `--tail` and `--select` to `state_seq/train_gru_fast.py`, plus the scripts `state_seq/build_quality_rank.py` and `state_seq/scripts/mem_tail_f0.sh`.
  - To reproduce: `git checkout a04dee4 && git apply state_seq/data_order_tail_failed.patch`, then run `~/envs/kquity/bin/python state_seq/build_quality_rank.py`, then submit `state_seq/scripts/mem_tail_f0.sh` through gpuq.
- [`results_tail_f0.txt`](results_tail_f0.txt): the summary table above.
- Per-state test logits (`.npz`), configs, curves and weights (`.json`, `.pt`) are on beast in `state_seq/runs/mem_tail/` (not in git). The baseline is in `state_seq/runs/mem_aux_scale/`.
- The gpuq log is `~/gpuq-runs/state-seq-mem-pre/run-20261230T225619Z-03e6aa9c83/logs/stdout.log`.

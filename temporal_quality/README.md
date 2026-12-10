# temporal_quality/

Can the time structure of play (sessions, cabinets, weekly league nights) pick better
win-probability training data than the per-game quality score alone?

[Findings](#findings) · [Fresh 2026 holdout](#fresh-2026-holdout) · [Temporal structure](#temporal-structure) · [Selection experiments](#selection-experiments) · [Next steps](#next-steps) · [Files](#files) · [Rebuilding the cache](#rebuilding-the-cache)

## Findings

**Update 2026-12-09: the late-tournament selection results below do not generalize.** On genuinely new data
(see [Fresh 2026 holdout](#fresh-2026-holdout)) no selection, weighting or tournament feature beats the current
recipe on tournament play by more than ±0.4 milli-nats. "Smaller is better" was overfit to the 693-game holdout:
on 10K fresh tournament games, own-score 180K beats 60K by 1.6 milli-nats. Don't rank arms on small late-tournament
sets; their 95% game-bootstrap intervals are 6–10 milli-nats wide.

The original findings, which hold for the temporal structure but not for the size and selection claims:

- **Quality comes in blocks.** On a cabinet, P(next game passes | this one passed) = 0.84 vs 0.05 after a
  failing game. Sessions (no game started for more than 20 minutes) explain 74% of the variance in logit quality score; the cabinet alone explains 32%.
- **Weekly league nights are obvious.** SF Monday 8–10 PM passes 96% of the time vs 47% on Tuesday evenings. A
  cabinet × weekday × 2-hour-slot prior, built only from *other* weeks, explains 52% of the variance.
- **Both of your hypotheses are real but small.** In strong sessions, 4.7% of 10-player games fail the filter. They are
  short (median 78s vs 106s) military wins, i.e. blowouts. In near-empty sessions, 3.9% of passing
  games pass. They are casual: 0.66 logins vs 2.06 for passers overall.
- **The context priors drop fpkql on their own.** With no scene labels, session context and especially the
  time-of-week prior cut fpkql's share from 15% to as low as 0.7%. They shift data toward sf/nyc/kqpdx/chi,
  which matches the [scene ablation](../scene_ablation/README.md).
- **Training-set size matters more than the selection rule.** On the late-tournament holdout, top-60K beats top-120K, which beats
  top-180K, which beats top-250K, by about 0.5 milli-nats per step. The current recipe (about 180K) probably uses too much data.
- **Temporal context gives small gains that aren't yet reliable.** The best arms beat own-score-only by
  0.4–0.7 milli-nats (light session context at 120K; context + time-of-week at 60K). The same rules
  are neutral or worse at other sizes. Seed noise is about ±0.2–0.3.
- **Keep partial lobbies.** Restricting to 10-player games costs +0.3.

## Fresh 2026 holdout

`generalization.py --split time --cutoff 2026-01-16`: train only on games before the 2026-01-16 HiveMind refresh and
evaluate on 164K games after it. The current preferred model never saw them. Eval sets: all fresh tournament games
(10,168), a fresh late-tournament corpus (`late_tournament_games/build_fresh_holdout.py`: 141 games with the original rule,
1,238 with >7 teams / last 10 matches), 10K competitive and 10K casual. Deltas below are vs the current recipe
reproduced on the same split (`qf_old_200k`, within 0.4 of the real current model everywhere), milli-nats, with 95%
game-bootstrap intervals; negative = better.

| change | tourn (10K) | late wide (1.2K) | casual |
|---|---:|---:|---:|
| own score, 60K (small, tournament-tuned) | +1.97 | +1.13 | +2.94 |
| ctx+tow, 60K (`ctxtow_60k`) | +0.97 [+0.46, +1.46] | +0.79 | +4.24 |
| own score, 180K | +0.40 [+0.15, +0.65] | +0.72 | −0.18 |
| session context, 180K vs own 180K | +0.03 [−0.16, +0.21] | +0.15 | −0.24 |
| weight by old-QF rank, top 120K + 60K tail (3 seeds) | −0.02 [−0.14, +0.11] | −0.06 | −1.32 |
| weight by old-QF rank, all QF + 150K tail (3 seeds) | +0.05 [−0.19, +0.28] | +0.12 | −4.14 |
| is_tournament feature | +0.14 [−0.15, +0.44] | +1.27 | −0.46 |
| + all past tournament games, + feature | −0.12 [−0.41, +0.16] | +1.07 | −1.65 |

Rating-based positive labels (`rating_labels.py`; Weng-Lin pregame ratings; same features and recipe; top 200K by
score; no old-holdout exclusion; 3 seeds; vs a control classifier with >= 7-login positives): `skill` (>= 8 rated seats,
above-median mean mu) +0.16 [+0.02, +0.30] on fresh tournament games; `qrelax` (>= 7 logins OR both queens rated
above the median queen) +0.22 [+0.09, +0.35], and +1.23 on casual. Ratings as labels make the selection slightly
worse, which matches `model_experiments/rating_based_quality_experiments.md`.

Takeaways: on tournament play, size matters (60K → 180K is worth 1.6) and nothing else does. Session context helps
only for small selections. Weighting a decaying tail of lower-quality games is free for tournament play and
improves casual games by 1–4.

An earlier split (train before 2025-07-01) agreed. There, the current model, which had trained on the eval period, led
the past-only reproduction by 1.7. Recency weighting (`exp(-age/1y)`) gave −0.3 on that split but did not carry over
to 2026.

## Temporal structure

`explore.py`, `time_of_week.py`. Pass rate (the classifier's 99%-tournament-recall threshold) at lag k on the same cabinet:

| lag | P(pass \| pass) | P(pass \| fail) | corr |
|---:|---:|---:|---:|
| 1 | 0.844 | 0.049 | 0.79 |
| 10 | 0.731 | 0.085 | 0.65 |
| 50 | 0.546 | 0.142 | 0.40 |
| 200 | 0.467 | 0.162 | 0.30 |

Tournament share (a label the classifier never trained on), by own score × pass rate of the rest of the session:
for own score 0.8–1.0 it is 5% in junk sessions vs 26% in strong ones. For games just below the threshold (0.30–0.46)
it is 1% vs 3.5%.

## Selection experiments

`selection_experiment.py`. Each arm takes the top-N games of the full 917K unfiltered pool by its
selection score, then trains the preferred recipe (drop 0.9, symmetry augmentation, 100 leaves / 100 trees) and scores
log loss on `late_tournament_games`. Holdout games and every game on the same cabinet and day as a holdout game are
excluded from all arms. Arms in one run share one materialization per seed (paired). Absolute losses
differ between runs because the union pool differs.

Scores, with z = logit(quality score):
- `own` = z.
- `bβ` = z + β·ctx, where ctx = mean z of the other games in the session, shrunk toward the cabinet mean (k=5).
- `cab` adds 0.5 × the cabinet mean.
- `towγ` adds γ × the time-of-week slot prior.

Run 2 (`results_selection_scaling.json`, 5 seeds, Δ vs own@180K, milli-nats):

| arm | 120K | 180K | 250K |
|---|---:|---:|---:|
| own | −0.57 ± 0.22 | 0 | +0.25 ± 0.18 |
| b05 | **−0.74 ± 0.15** | −0.13 ± 0.22 | +0.16 ± 0.14 |
| b05 + cab | −0.46 ± 0.10 | −0.13 ± 0.14 | +0.13 ± 0.12 |
| b05, 10-player only | | +0.28 ± 0.16 | +0.35 ± 0.06 |
| qf_old (current preferred data) | | −0.04 ± 0.22 | |

Run 3 (`results_selection_small.json`, 5 seeds, Δ vs own@60K):

| arm | 60K | 90K | 120K |
|---|---:|---:|---:|
| own | 0 | +0.60 ± 0.14 | +0.53 ± 0.19 |
| b025 | +0.07 ± 0.19 | +0.61 ± 0.18 | +0.59 ± 0.26 |
| b05 | +0.26 ± 0.17 | +0.50 ± 0.25 | +0.21 ± 0.25 |
| b1 | +0.49 ± 0.15 | +0.78 ± 0.19 | +0.25 ± 0.25 |
| tow05 | +0.17 ± 0.14 | +0.34 ± 0.22 | +0.40 ± 0.27 |
| b05 + tow05 | −0.22 ± 0.11 | +0.29 ± 0.28 | +0.84 ± 0.26 |
| b05 + tow1 | **−0.38 ± 0.21** | +0.13 ± 0.23 | +0.65 ± 0.20 |

Run 1 (`results_selection.json`, 3 seeds, 180K): b05 −0.35 ± 0.07 and cab −0.27 ± 0.11 vs own. b1/b2/whole-session
blocks were neutral or worse because they pull in warmup and partial-lobby games.

## Next steps

- Push N lower (15–60K) to find where the size curve turns; tune trees and leaves for small N.
- Replace hand-set β/γ: fit a small model that predicts the tournament label from own score, lagged neighbor scores,
  slot prior and cabinet, then rank by it.
- The 693-game holdout limits resolution. Add a paired bootstrap over holdout games, or a second holdout
  (e.g. early tournaments, excluded from training), before acting on effects under 0.5 milli-nats.

## Files

- `generalization.py`: held-out evaluation of selection/weighting arms. `--split days` holds out 10% of cabinet-days;
  `--split time --cutoff D` trains before D and evaluates after it. `--extra-eval name=bin` adds eval sets. Arm suffixes
  `_tf` (is_tournament feature) and `_plus_tourn` (add all past tournament games). Per-game losses are saved for bootstraps.
- `skill_breakdown.py`: cuts `results_generalization.json` by eval set and pregame skill quartile.

- `build_table.py`: joins scores with game.csv, logins and holdout flags, and assigns sessions, writing `cache/games.parquet`.
- `explore.py`: autocorrelation, variance decomposition and cross-tabs, writing `cache/games_feat.parquet`.
- `time_of_week.py`: local-time slot prior from other weeks only (adds `tow`).
- `selection_experiment.py`: paired selection-arm training. Uses `kq materialize` (Rust).
- `cache/` (untracked): classifier (`kq train-quality --bags 5`, AUC 0.924, threshold 0.456), scores for all 925K games
  (`kq quality-score`), `unfiltered_all.kqg` (`kq encode`; older caches may be `unfiltered_all.bin`, still read), `games_feat.parquet`. `cache/pre_refresh_20261208/` keeps
  the pre-refresh tables.
- `models/` and the per-game result JSONs (`results_generalization.json`, `results_time*.json`, ~10 MB each) are
  gitignored and regenerable.

## Rebuilding the cache

After a new HiveMind export has been merged into `unfiltered_partitioned/`:

```
K=kq-rs/target/release/kq
$K encode --csv 'unfiltered_partitioned/gameevents_*.csv.gz' --out temporal_quality/cache/unfiltered_all.kqg
$K quality-score --model temporal_quality/cache/quality_model_bag*.mdl \
   --csv 'unfiltered_partitioned/gameevents_*.csv.gz' --out temporal_quality/cache/scores.csv
# qf_rank (the current recipe's ranking) comes from the old QF set, which the refresh overwrote:
python temporal_quality/build_table.py --qf-rank-from temporal_quality/cache/pre_refresh_20261208/games.parquet
python temporal_quality/explore.py && python temporal_quality/time_of_week.py   # needs the tzdata package
python late_tournament_games/build_fresh_holdout.py --encoded temporal_quality/cache/unfiltered_all.kqg \
   --out-dir ~/projects/KQ_hivemind_data/late_tournament_games_2026
```

Quality classifier rebuilt on the refreshed data (2026-12-09, `cache/qc_20261209/`, 13 min):

```
$K train-quality --unfiltered 'unfiltered_partitioned/gameevents_*0.csv.gz' \
   --unfiltered-eval 'unfiltered_partitioned/gameevents_*5.csv.gz' --logged-in 'logged_in_games/gameevents_*.csv.gz' \
   --tournament 'late_tournament_games/late_tournament_game_events.csv.gz' --bags 5 --out-dir temporal_quality/cache/qc_20261209
```

Validation AUC 0.908 and threshold_99 0.281 (vs 0.924 and 0.456 for the cached pre-refresh model; the validation sets
differ). On all 1.09M games it agrees with the old model on pass/fail for 97.4% of games (Spearman 0.90). The pass
sets are about the same size (283K vs 275K) and composition (tournament share 15.1% vs 15.4%). It is not used by the
experiments above.

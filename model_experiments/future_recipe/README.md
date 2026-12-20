# Fresh-game model comparison and player profiles

[Recommendation](#recommendation) · [Future-game test](#future-game-test) · [Other recent work](#other-recent-work) · [Player profiles](#player-profiles) · [Reproduce](#reproduce)

## Recommendation

The strongest single-model candidate tested here is LightGBM with the existing 52 features **plus the two last-hole difficulty-adjusted berry counts**, keeping the raw counts. Use the existing 100 leaves / 100 trees, 90% state dropping, hard outcome labels, and team-swap training augmentation. Fit the slot weights on training games only. The fixed seed-0 historical candidate is `candidate_seed0.mdl`; its exact weights are `weights_pre2026.json`. It is a test artifact, not a model trained on all available games.

The difficulty features are `12 − sum(difficulty of empty holes)` for each team, where per-map weights are the Kaplan–Meier median remaining wait when a hole is last, shrunk toward the map median with a 200-observation prior and normalized to mean 1. The prior berry experiment found that adding these counts helped, while replacing the raw counts and using ordinary slot preference did not. This test refits the weights before the time cutoff.

**Historical note:** this report predates the user-requested switch to CatBoost. At the time, the recommendation was not to change `current_preferred_model.mdl`. The candidate requires 54-column feature materialization and identical training weights at inference; this checkout's standard inference uses 52 columns. A deployment also needs a final training run on current data, feature-parity tests, and an untouched later evaluation. The historical result establishes a promising recipe, not the score of that future retraining.

## Future-game test

The existing `temporal_quality` 2026 split uses games before 2026-01-16 for fitting and later games for evaluation. The actual preferred model predates the fresh games. We select the 182,447 pre-cutoff games with an old quality-filter rank, fit the berry weights on those games, sample 10% of event states independently for each seed, and train the symmetry-augmented model. Both the candidate and a matching 52-feature retrain use the same selected games and states. The holdouts are the existing fresh tournament (10,168 games), competitive (10,000), and casual (10,000) sets; their selection and caveats are documented in the sibling `KQuity-tq/temporal_quality/README.md`. They are not necessarily mutually exclusive.

Each score below is mean **per-game** log loss in nats, averaging event losses within each game before averaging games. Deltas are against the actual preferred model on the same games, not against a reproduction. Negative is better. The three seeds share holdout games; they measure training randomness, not independent evidence.

| Model | Fresh tournament | Fresh competitive | Fresh casual |
|---|---:|---:|---:|
| Preferred | 0.511107 | 0.539065 | 0.538244 |
| 52-feature retrain, seeds 0 / 1 / 2 Δ | −0.000297 / −0.000161 / −0.000068 | −0.000047 / +0.000061 / +0.000171 | −0.000175 / −0.000942 / −0.002130 |
| **54-feature berry, seeds 0 / 1 / 2 Δ** | **−0.001380 / −0.001235 / −0.001011** | **−0.001716 / −0.001674 / −0.001469** | **−0.001868 / −0.002930 / −0.002912** |

For the preselected seed 0, paired bootstrap intervals resampling cabinet-days (2,000 draws) are tournament **[−0.002205, −0.000549]**, competitive **[−0.002587, −0.000882]**, and casual **[−0.002583, −0.001149]**. Respectively there are 327, 1,131 and 2,551 cabinet-days. These intervals account for clustering within a cabinet-day, not for tuning and repeated use of the holdouts. Seed 0 was selected before seeing the results, not selected as the best seed.

The berry model beats the paired 52-feature retrain on each seed and set. On seed 0 and games reaching at least nine berries, its average loss on those high-berry states falls by 0.00376 on tournament and 0.00603 on competitive games versus preferred. The casual high-berry slice is essentially flat (+0.00030); overall casual gains should not be attributed exclusively to berry difficulty. Slice games differ from the full sample, and the slice is not a causal attribution.

Inputs and hashes, individual seed scores, and game-level standard errors are in `results.json`; the cluster bootstrap and slice results are in `diagnostics_seed0.json`. The quality selection uses a classifier and ranking constructed previously; the fresh period has been used in other explorations, so it is not an untouched final benchmark. The new experiment and preprocessing themselves use no fresh games to fit weights or models. Training counts reported by the materializer vary slightly by seed because a few short games have no sampled state.

## Other recent work

- **TD targets:** the capacity-scaled study finds the small-data advantage fading by 20–40k games, with a slight disadvantage at 80–160k. It does not support using TD at this scale. See `model_experiments/td_targets/td_targets_failed_experiment.md`.
- **KQTrueSkill:** its forward stat model already uses role, opponents' ratings, game duration and uncertainty. Its validation finds stat-derived form useful for estimating later ratings, but a trailing form term has not convincingly improved future-game predictions. Its production rater also found no clear benefit from updating on the full prediction rather than the skill term. Ratings could still be tested as **pregame, time-correct** features, but the Weng–Lin studies are not evidence that plugging them into this in-game model will help. Never use ratings updated by the target game or later games.
- **Slower interpretable model:** an existing 12-million-row explainable boosting machine with 64 interactions and eight bags took about 10,951 seconds and scored 0.56847 versus the preferred LightGBM's 0.56705 on its old tournament test (row-weighted). That is a useful interpretability baseline, not a fresh-game win and not a test of EBM with these new berry features. CatBoost and XGBoost were not installed in the project environment; neither was tested in this experiment. A fair next package comparison should use this same pinned time split, training selection, 54 features, and game-level scoring.

## Player profiles

Use a separate interpretable, partially pooled player-by-role event-rate model rather than interpreting tree feature importance as individual skill. The existing KQTrueSkill performance models are a starting point: fit per-stat Poisson/negative-binomial or suitable continuous models with exposure offsets, player random effects, map, role, state, scene, pregame opponent and teammate strength; account for recurring nights and correlated stats. Keep style measures separate from effectiveness and show uncertainty and exposure. Test stability and future-period prediction by player and cabinet-day.

Suggested components:

- **Combat and aggression:** kills and deaths per warrior minute, targets and trades. Initiation is not directly observed by a kill event, so name these combat-rate proxies unless richer position data supports initiation.
- **Defense:** objective-area defensive events only where event coordinates establish the location; otherwise use explicitly labeled proxies.
- **Gate control:** queen tags per opportunity and team gate-control time. A `blessMaiden` event identifies team and gate, not an arbitrary individual; a `useMaiden` is a worker upgrade, not a gate tag.
- **Objectives:** deposits, kicks, snail distance and time, and upgrades per relevant opportunity, split by role and map.
- **Collaboration:** show explicit sequences such as a teammate kill followed by a deposit within a specified window, alongside comparable unassisted sequences and opportunity counts. Event order alone does not establish proximity, intent, or a causal assist.

The `kq_stream_highlights` viewer already links player positions, event timestamps, win-probability swings and video clips; use it to drill down from a profile to examples. Build profile rates from the full event stream: the viewer's exported player events filter out probability changes of one percentage point or less. Verify snail attribution first: the highlights code and KQuity's `GetOffSnailEvent` appear to use different value indices. WPA is a descriptive change in a team's model probability, not causal individual credit. Show role/map filters, sample sizes, exposure and intervals, and disclose that logged-in and video-covered games are selected populations.

## Reproduce

Requires sibling `KQuity-encoding` and `KQuity-tq` checkouts and their temporal-quality cache, the `~/envs/kquity` environment, and an offline Cargo cache. Run from this repo:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=12 ~/envs/kquity/bin/python model_experiments/future_recipe/experiment.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=12 ~/envs/kquity/bin/python model_experiments/future_recipe/diagnostics.py
```

The script copies the Rust feature materializer to `/tmp/kquity_future`, fits and embeds pre-cutoff weights, and saves the seed-0 candidate and JSON results here. It records input file hashes; verify those before comparing reruns. Cached eval sets are inputs, not rebuilt here.

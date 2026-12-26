# Failure report: mixture-model game quality (2026-12-21)

**Result: negative.** Replacing the keep/drop quality filter with a latent-class posterior P(competitive) did not improve win-probability predictions on tournament games. The code was discarded; this report is the record.

[Goal](#goal) · [What was tried](#what-was-tried) · [Results](#results) · [Why it didn't help](#why-it-didnt-help) · [Worth keeping](#worth-keeping) · [When to revisit](#when-to-revisit)

## Goal

The current recipe trains the quality classifier on logged-in games (positives) vs unfiltered games (negatives), keeps games scoring ≥ 0.4557, and trains the win model on them with equal weights. The proposal was to model a hidden competitive/junk label per game and fit it jointly from:

- gameplay
- login count
- the tournament flag
- session and time-of-week context

The win model would then train on the posterior w = P(competitive) instead of the 0/1 cliff. The target was better tournament predictions.

## What was tried

All runs used the fresh-2026 split from [temporal_quality](../temporal_quality/README.md#fresh-2026-holdout): fit on games before 2026-01-16 (925K games), evaluate after it. The win-model recipe was LightGBM-52 (drop 0.9, symmetry augmentation, 100 leaves × 100 trees), with 5 paired seeds. Deltas are against the current recipe reproduced on the same split (`qf_old_200k`), in milli-nats; negative is better. Brackets are 95% intervals from a paired game bootstrap.

1. **The cheap test: isotonic weights.** Isotonic regression of (tournament OR ≥ 9 logins) on the existing quality score, used as sample weights.
2. **Mixture model, fit by EM.** The hidden label z ∈ {comp, junk} had conditionally independent evidence:
   - Gameplay: the out-of-fold logit of a gameplay-only classifier for the *tournament* flag (the PU-learning assumption), as a 30-bin histogram per class.
   - Logins: a categorical distribution per class.
   - Tournament flag: Bernoulli per class.
   - Prior: logistic on fixed context covariates (leave-one-out session means of gameplay and logins, the time-of-week slot prior, session length).

   EM converged monotonically in 30 iterations.
3. **Uses of the posterior in the win model:**
   - as soft sample weights;
   - as a hard filter (w ≥ 0.5, 317K games);
   - as a top-200K ranking;
   - as a two-component model, a·P_comp + (1 − a)·P_junk, where a is a pregame posterior (context, logins, tournament flag).
4. **A weaker session prior.** A robust prior, ε·base rate + (1 − ε)·σ(context), with ε = 0.02 and 0.2, so gameplay could override a strong session.

**A design that failed outright:** refitting a flexible discriminative gameplay model on the posteriors inside EM. Nothing anchors it. Each iteration it relearns the previous posteriors, which already include logins and context, so everything sharpens without a fixed point. The spread of gameplay log-odds went from 2.3 to 5.4 in 8 iterations, and building context from the neighbours' evidence instead of their posteriors didn't stop it. A generative model of a fixed one-dimensional gameplay summary was needed.

## Results

| win-model training | tournament (10,168 games) | competitive (10K) | casual (10K) |
|---|---:|---:|---:|
| isotonic weights | **+0.91** [+0.55, +1.27] | +0.20 | +0.29 |
| posterior as weights | +0.11 [−0.11, +0.35] | −0.27 | −4.75 |
| posterior ≥ 0.5 as a filter | +0.06 [−0.17, +0.30] | −0.11 | −4.22 |
| top 200K by posterior | +0.04 [−0.13, +0.24] | +0.07 | −1.41 |
| two-component model | +0.11 [−0.11, +0.34] | −0.20 | −13.84 |
| two-component, ε = 0.2 prior | +0.11 [−0.11, +0.36] | −0.12 | −12.66 |

- The fresh late-tournament sets (141 and 1,238 games) were flat for every arm.
- SF Monday league night (2,450 fresh games) was also flat: the two-component model scored +0.07 [−0.55, +0.69].
- On ECC 2026's 321 match games, loss was 0.534 for the current recipe vs 0.533 with the posterior.

**Casual games** improved, but mostly because the model also trains on casual games. The reference trains only on filtered games. A junk-only component with a *constant* mixing weight already gets −12.3 of the two-component model's −13.8. The posterior's only contribution there is keeping that component away from tournament games: the constant weight costs +2.9 on tournaments.

**Weakening the prior** didn't work. On average the prior isn't overconfident: scaling its logit below 1 lowers the likelihood of each game's own gameplay, and in the strongest sessions gameplay already looks about 100% competitive. When ε is inside the fit, EM compensates with larger context coefficients. Weaker priors only eroded the casual gain.

## Why it didn't help

- **Tournament loss doesn't depend on which games are added.** Every arm already contains nearly all the tournament-like games, and what changes is borderline games. This is the second independent confirmation, after temporal_quality, that no data-selection rule moves tournament loss by more than about ±0.4 milli-nats.
- **The cheap test fails for its own reason.** Calibrating against tournament OR ≥ 9 logins (3.9% of games) gives weights so steep that a game at the old threshold weighs 1/12 of a 0.95 game. The training set effectively shrinks, and size matters.

## Worth keeping

- **`player_count` in `unfiltered_partitioned/game.csv` is not the number of players.** About 55% of games with `player_count` 0–6 have 10 active players, while 99% of those with 10 do. Logins never exceed it, so it may count identified seats. Use `active_player_count` from the quality features. This misled an analysis here, which first read fast 10-player queen-kill wins as "16-second 2-player games". It is recorded in CLAUDE.md.
- **What the posterior said about the pools** (pre-2026, estimated junk share):

  | pool | junk share |
  |---|---:|
  | all games | 65% |
  | anonymous games | 80% |
  | logged-in games | 4.9% |
  | games ≥ 5 logins | ~0% |
  | current pass set | 1.3% |
  | tournament games | 0.4% |

- **The current filter's errors are mostly in what it drops.** About 100K failing games come out competitive: fast queen-kill blowouts (median 67 s, 3–5 queen kills) in strong sessions. At ECC 2026, 190 side games were dropped by the filter and kept by the posterior; 78% had 10 active players. Short games with 3 queen kills are tournament-tagged at 6.0% vs a 3.7% base rate. Adding them back doesn't help tournament loss.
- **Finding tournaments without the tournament flag:**
  - The posterior found fresh tournament games with AUC 0.960, vs 0.913 for the quality score.
  - The gameplay-only tournament classifier alone reached 0.945.
  - To catch 95% of tournament games, it keeps 16% of other games vs 25% for the current score.
- **Logged-in junk is invisible to a two-class model.** The junk class learns P(≥ 2 logins | junk) ≈ 0.001, so logins override gameplay. Logged-in games with ≤ 4 active players under 60 s still got w ≈ 1.0. A third latent class for logged-in casual play would be needed.

## When to revisit

Only if casual or pickup-game predictions become a product need, for example overlays for non-tournament play. Then the two-component model is the thing to rebuild: a competitive component, a junk component, and a pregame mixing weight from the session/time-of-week context and logins. A logins-only mixing weight misreads anonymous league nights as casual: it scores +2.2 on SF Mondays. Rebuild it with the preferred CatBoost-54 model rather than the LightGBM-52 test recipe used here.

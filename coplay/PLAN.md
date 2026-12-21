# Co-play factorization → familiar, balanced tournaments → metas

Plan, 2026-12-20. Status: not started.

**Contents:** [Core idea](#core-idea) · [Phase 0: Team-game table](#phase-0-team-game-table) · [Phase 1: Pairwise familiarity](#phase-1-pairwise-familiarity) · [Phase 2: Team-incidence factorization](#phase-2-team-incidence-factorization) · [Phase 3: Does familiarity win games?](#phase-3-does-familiarity-win-games) · [Phase 4: Strategy vectors and metas](#phase-4-strategy-vectors-and-metas) · [Phase 5: Tournament generator](#phase-5-tournament-generator) · [Stretch](#stretch) · [Layout](#layout)

## Core idea

Factorize the **player × team-game** incidence matrix, not the projected pairwise co-play graph. Projecting a 5-player team into 10 pairwise edges loses the fact that they came from one lineup.

The structure we want: **familiar within a team, balanced between matched teams, diverse across the tournament.**

Critical path: Phases 0–2 show within about a week whether the factors are real crews or just geography. Everything after depends on that answer.

## Phase 0: Team-game table

~1 evening.

- One row per (game, side): 5 `user_id`s with role (queens at positions 1/2; blue = even, gold = odd), time, cabinet, scene (`scene_ablation/cabinet_scene_map.json`), opponent lineup, result, quality score q. Source: `unfiltered_partitioned/usergame.csv` + `game.csv`.
- Start with **9–10-login games only**. With per-seat login probability q you observe about q² of true co-plays, so a pair's error becomes about 1/(q√n), and login propensity varies by scene (`scene_ablation/group_quality.py` has `logins_mean`).
- Temporal split, as in the rating work: fit 2022–23, hold out 2024+.

## Phase 1: Pairwise familiarity

~1 day.

- **Excess** same-team rate: `S_ij = max(0, log((C_ij + ε) / (E[C_ij] + ε)))`, where `E` comes from per-player activity and scene/quarter overlap. Raw counts mostly measure how much each player plays.
- Teammate-vs-opponent lift `log(T_ij / O_ij)`: at pickup nights T ≈ O; chosen teammates have T ≫ O.
- Shrink toward the community-level value (empirical Bayes). Lift SE ≈ 1/√n: about ±20% at 25 co-plays and ±10% at 100. The long tail is noise.
- Output: a familiarity score for any proposed 5-player team.

## Phase 2: Team-incidence factorization

~2–3 days.

- Poisson/NMF `X ≈ U Vᵀ` with K ∈ {8, 16, 32, 64}. `U[p,k]` = player p's membership in crew k; `V[h,k]` = which crews assembled team h. Overlapping membership is the point (local regulars, tournament teammates, old vs new scene); mixed-membership SBM is the probabilistic version if needed.
- **Choose K by held-out lineup prediction:** hide one member of a held-out team and rank the true player among candidates (log-likelihood, recall@10). Don't choose by reconstruction error.
- Fit (a) raw and (b) conditioned on scene + cabinet + quarter. Expect (a)'s leading factors to be geography; check with NMI against scene. Crews live in (b).
- Cheap cross-check: symmetric NMF of the Phase 1 `S` matrix. Agreement is reassuring.
- Print the top 15 players per component and eyeball them.
- **Gate:** factors must predict held-out teammates better than {scene, cabinet, activity} alone.

## Phase 3: Does familiarity win games?

~1 day.

- Familiarity prior `F(T) = mean_{i<j∈T} z_iᵀ z_j`. It's smooth, so it covers lineups that never literally occurred.
- Add `F(blue) − F(gold)` to the pregame logit from `player_ratings/online_rater.py`; measure Δ bits on tournament games with the paired session-level bootstrap.
- Positive: synergy beyond separate queen/drone ratings. Null: the factors are social structure, not strength. Both answers are useful.

## Phase 4: Strategy vectors and metas

~3–5 days.

- Per team-game behavior vector `y_h`, using process rather than outcome features: early berry rate, time to first warrior, warrior-time integral, speed vs wings, gate control fraction, snail pressure integral, queen aggression, plus `bump_assists` / `combat_value` style features.
- **Residualize** on map, era/game version, cabinet, own skill, opponent skill (and opponent crew). Otherwise a "meta" is "this scene plays Night more" or "this team was winning".
- Step A: predict residual `y` from crew mixture `V`; report held-out R² per feature.
- Step B: **coupled factorization** `X ≈ U Vᵀ`, `Y ≈ W Vᵀ` with shared `V`, so each component has both people and play style. Compare against cluster-then-average on held-out `Y`.
- Side check: classify scene from the `leaf_game_rep` sqrt-SVD representation, controlling for map. High AUC means scene metas are measurable. (`scene_ablation` already suggests fpkql plays differently despite ~47th-percentile quality.)

## Phase 5: Tournament generator

~2–3 days.

- **Teams:** beam search / MCMC with swap moves maximizing
  `S(T) = λ_f·familiarity(T) + λ_r·rolePlausibility(T) − λ_s·skillExtremeness(T)`.
  Role plausibility = one real queen + four drones from historical role use. Never sample players independently from factors.
- **Matches:** pair teams by small |pregame logit| (additive per-(user, role) ratings; try all 5 queen choices per team).
- **Field:** M disjoint teams maximizing `Σ S(T) + γ·log det(K_field)`, greedy k-DPP over team embeddings. Diversity is across teams, not inside them.
- **Validate:** held-out real tournament rosters (rebuilt via `tournament_match_id` / `late_tournament_games/tournament_clustering.py`; team names are free text, so watch for reused names) should beat random within-pool swaps on familiarity (AUC). Generated fields should span several scenes.
- With Phase 4: each generated team inherits a predicted style profile from `W`.

## Stretch

- **Temporal `U_t`:** crews forming, merging, splitting; players migrating between scenes.
- **Meta distance vs social distance:** do socially distant crews play differently after controls? That would quantify strategy diffusion across the community.
- **Rating identifiability:** the weakest directions of Σ p(1−p)·x·xᵀ should align with scene contrasts, showing where cross-scene ratings are barely identified.
- **Style-vs-style matchups (blade-chest):** deferred. A 3-pp effect needs ~1,100 games per style-pair cell (SE ≈ √(0.25/n)), so only feasible with a few coarse styles plus a low-rank term.

## Layout

```
coplay/
  build_teamgames.py      # Phase 0
  pair_familiarity.py     # Phase 1
  factorize.py            # Phase 2: K sweep, raw vs conditioned, held-out eval
  familiarity_in_rater.py # Phase 3
  strategy_vectors.py     # Phase 4
  coupled_nmf.py          # Phase 4
  gen_tournament.py       # Phase 5
```

Everything runs on CPU in minutes at a few thousand players.

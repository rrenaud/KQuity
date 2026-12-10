# TD targets: overnight scale-up plan (with player-skill features)

[Status](#status) · [Phase 0: seed gate](#phase-0-seed-gate-running) · [Phase 1: learning curve](#phase-1-learning-curve) · [Phase 2: 200k scale](#phase-2-200k-scale) · [Phase 3: player-skill features](#phase-3-player-skill-features) · [Decision rules](#decision-rules) · [Risks](#risks)

## Status

Written 2026-12-08, 11:40 PM PST. Explainer: https://claude.ai/artifact/ADWFNFk7hRUSrnD9E9LKzq. Quiz: https://claude.ai/artifact/H7cJrUCtwtrxizuCadknaY.

Results so far (Δ = paired per-game holdout log loss vs baseline; negative = TD better):

| Setting | Best Δ ± SE | Notes |
|---|---|---|
| 5k games, 35 leaves / 35 trees, plain | +0.003 ± 0.001 (half-life 90 s) | All half-lives worse. Underconfident V shrinks targets; round 2 worse. |
| 5k, 35L/35T, V recalibrated | −0.0002 ± 0.0011 (20 s, 2 rounds) | Hurts at 30–60 s, helps after 180 s. |
| 20k games, 100L/100T, plain, 1 seed | −0.0010 ± 0.0009 (45 s) | Per-snapshot log loss 0.5699 → 0.5673, AUC +0.0024, ECE 0.0106 → 0.0073; −0.011 after 300 s. |
| 20k, bagged, 3 seeds, plain V | −0.0010 (45 s), seeds −0.0008/−0.0011/−0.0012 | Per-snapshot −0.0025. |
| **20k, bagged, 3 seeds, recalibrated V** | **−0.0020 (15 s), seeds −0.0016/−0.0019/−0.0024** | Per-snapshot −0.0033. Every bin ≤ 0; −0.015 after 300 s; ~0 in 5–30 s. **Phase-0 gate passed.** |
| **20k, 3 seeds, time + tourn holdouts, recalibrated V** | **combined −0.0022 (15 s); time −0.0024, tourn −0.0019; seeds −0.0022/−0.0020/−0.0023, SE ~0.0005** | Every seed and both holdouts negative; time-holdout bins −0.002 to −0.005 from 30 s on, ~0 before 30 s. Plain V: −0.0011 (15 s), −0.0014 (45 s). |

## Phase 0: seed gate (passed)

Two cw-jobs launched at 11:35 PM PST: 20k games, half-lives 15 and 45 s, 2 rounds, bagging, seeds 0–2, one job with plain V and one with recalibrated V. Results go to `results_n20000_s{0,1,2}_bag[_recal].json`.

**Result (12:00 AM PST, 2026-12-09):** passed. Recalibrated V at a 15 s half-life gives a mean per-game Δ of −0.0020; all 3 seeds are negative with a seed SD of 0.0004, and the holdout SE is about 0.0009 per run. Carry recalibrated V and half-lives {15, 45} forward.

Gate: average the per-game Δ over the 3 seeds. Continue if the best (V variant, half-life) has mean Δ < 0 in at least 2 of 3 seeds, **or** shows a consistent late-game gain (the 180–300 s and 300+ s bins negative in all 3 seeds) without early-game harm. Pick the V variant and half-life to scale from this.

## Phase 1: learning curve

Does TD's edge shrink as data grows (variance reduction, the theory) or stay constant (a modeling effect)?

- n_games ∈ {2k, 5k, 10k, 20k, 50k}, using the scaling-schedule capacity for each n (from `combined_scaling_experiment.py`: 15/25, 35/35, 50/50, 50/50, 75/75 leaves/trees).
- Best V variant from phase 0, half-lives {15, 45}, 2 rounds, 3 bagged seeds.
- About 2 h on 16 threads; the small points are minutes each.
- Plot Δ vs n_games with `fill_between` seed bands (CLAUDE.md plot preference).

## Phase 2: 200k scale

The preferred-model setting: 200k QF+LI interleaved games, 100 leaves / 100 trees (also 150/150), symmetry augmentation.

- **Memory check first.** 200k games ≈ 43M states; X is 9 GB, and peak during a fit (X + fold copy + swap-augmented copy + LightGBM bins) is about 27 GB, with about 34 GB free. Smoke test with `--n-games 200000 --num-trees 1 --half-lives 45 --rounds 1` and watch RSS. If it's too tight: add a `--drop-states 0.5` option for the cross-fit V models only (V needs coverage, not every snapshot), or fit V on 100k games.
- 2 seeds, best half-life only. Each run: baseline + 2 folds × rounds + finals, about 6–8 fits at roughly 6 min each on 16 threads, so about 1 h per seed.
- Save the TD model (`--save-models`) as a candidate replacement for `current_preferred_model.mdl` only if it passes the decision rules below.

## Phase 3: player-skill features

Why it could combine with TD: ratings matter most **early** in a game, where outcome labels are noisiest and the snapshot features carry the least information. `ratings_experiments.md` found per-player OpenSkill ratings gain +1.4% accuracy but **cost** +0.012 to +0.024 log loss, which looks like overconfidence. The same rating is copied onto ~215 snapshots, all sharing one 0/1 label, so a 200-leaf model can memorize "this lineup won". TD's soft targets plus recalibration attack exactly that.

Steps:
1. **Build ratings.** `compute_ratings.py` gives pre-game mu per position (`{game_id: array(10)}`), processed chronologically, so no future leakage. Check which games it covers (it reads `logged_in_games/` CSVs plus `usergame.csv`), and that the holdout tournament games are covered with ratings computed only from earlier games.
2. **Features.** The codec path (`event_codec.materialize_entries`) has no rating support, so append per-game columns after materialization, joined on game id. Use team-level rather than per-slot features: queen mu, mean, max and min worker mu, and number of logged-in players per team. Order them so blue/gold blocks swap cleanly, and extend `SWAP_PERM`. Per-slot worker mu was keyed to seat position, not identity, which is noisy.
3. **Arms**, all at 20k then the best at 200k, 3 seeds: baseline-52 · ratings · TD · ratings + TD (each with and without recalibrated V).
4. **Readouts:** per-game Δ, Δ by time bin (expect ratings' gain in 5–60 s), calibration slope (should fall back toward 1 if TD fixes the overconfidence), and Δ split by how many players are logged in (where ratings are meaningful).
5. **Evaluation note:** the tournament holdout is mostly well-known players, so ratings should help there more than on average. Also report on a random chronological slice of QF games so we don't overclaim.

## Decision rules

- **Holdout (from 2026-12-09):** two holdouts, weighted equally. (1) *time*: game ids are auto-increment, so the newest 10% of the QF+LI pool (game_id ≥ ~1,616,978, ~25.7k games) is held out, and 5,000 of them are sampled with a fixed seed. Training only uses older games, so nothing from the future leaks in. (2) *tourn*: the 693 late-tournament games, which are spread over all of time and excluded from training. Combined Δ = mean of the two paired Δs; SE = √(se₁² + se₂²)/2. Results before this change used the tournament holdout only and aren't directly comparable (files without the `tt_` prefix).
- Unit of evidence: paired per-game log-loss difference. Snapshots within a game are correlated.
- A claim needs a mean Δ below −0.001 across ≥3 seeds, with the seed spread not crossing 0 (CLAUDE.md: gains under ~1 pp need multi-seed confirmation).
- Always report the calibration slope and ECE alongside log loss; TD's failure mode is calibration, not ranking.
- Replace the preferred model only on a 200k result that passes the above, plus no regression in any time bin beyond 1 SE.

## Risks

- **Bootstrap feedback** (seen at 5k): watch the V Platt slope across rounds. If it grows each round, stop iterating or recalibrate.
- **Memory at 200k** (see phase 2).
- **Rating leakage:** any rating computed with the target game's result would inflate everything. Verify pre-game timing on a few games by hand.
- **Run time:** phases 1–3 total roughly 6–8 h on 16 threads. Run phases 1 and 3 (20k) in parallel at 16 threads each, then phase 2 at 32.

## Ladder v2 result (2026-12-09, 2:40 AM PST)

**Data changed mid-session.** Another job rewrote `quality_filtered/encoded/all_games.bin` and `logged_in_games/encoded/all_games.bin` at 1:26–1:35 AM PST (new games appended). The time cutoff moved from game_id 1,616,978 to 1,809,023, so the time holdout and every training set changed. Results before 1:26 AM and ladder v2 aren't comparable. All ladder v2 runs share cutoff 1,809,023. To make future runs immune, pin the cutoff instead of deriving it from the pool.

Ladder v2: capacity scaled per `capacity_vs_data.json` (leaves 8 → 40, ~240 trees; tuned on the *old* data), recalibrated V, 15 s half-life, 2 rounds. Paired per-game Δ, time + tourn combined:

| n games | seeds | TD(n) − base(n) | base(2n) − base(n) | TD(n) − base(2n) | data × |
|---|---|---|---|---|---|
| 5k | 3 | −0.0020 ± 0.0006 | −0.0014 | −0.0006 | 2.7 |
| 10k | 3 | −0.0011 ± 0.0005 | −0.0031 | +0.0020 | 1.3 |
| 20k | 3 | −0.0004 ± 0.0005 | −0.0006 | +0.0001 | 1.7 |
| 40k | 3 | −0.0003 ± 0.0004 | −0.0017 | +0.0014 | 1.1 |
| 80k | 1 | +0.0001 ± 0.0004 | −0.0007 | +0.0009 | |
| 160k | 1 | +0.0005 ± 0.0003 (time +0.0007) | | | |

Control at 20k (new data, old 100L/100T): −0.0010 (time −0.0004, tourn −0.0016) vs −0.0022 on old data. So the data change roughly halved the gain, and tuning capacity cut it further.

**Conclusion:** with a properly sized baseline, TD behaves like a small-data variance reducer, as the theory says. It's worth about a doubling of data at 5k, fades by 20–40k, and is neutral to slightly harmful at 80k–160k. It is not a win at the preferred-model scale (200k). Phase 2 (200k) is cancelled.

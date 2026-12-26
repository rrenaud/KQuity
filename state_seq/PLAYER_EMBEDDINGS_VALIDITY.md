# Keeping the player-style work honest

How we check that a per-player model result is real, and that a style map means something, before we believe it or show it to anyone. Distilled from the queen and worker embedding work (December 2026, `player_style.py`, `worker_map.py`, `worker_stability.py`; the queen-only model `queen_style.py` was removed on 2026-12-26 and is in git history). Each rule names the check that enforces it and the time it caught something.

[The short version](#the-short-version) · [1. Measure the right thing](#1-measure-the-right-thing) · [2. Rule out leaks before celebrating](#2-rule-out-leaks-before-celebrating) · [3. Credit identity only on top of the strongest non-identity model](#3-credit-identity-only-on-top-of-the-strongest-non-identity-model) · [4. Treat embeddings as unidentified until shown otherwise](#4-treat-embeddings-as-unidentified-until-shown-otherwise) · [5. Name what an axis or group really is](#5-name-what-an-axis-or-group-really-is) · [6. Show only what survives](#6-show-only-what-survives) · [7. Run hygiene](#7-run-hygiene) · [Applying this to per-role embeddings](#applying-this-to-per-role-embeddings) · [Red flags](#red-flags) · [Tools](#tools)

## The short version

A result counts when all of these hold:

1. It is a held-out improvement in normalized cross-entropy, by role, with a paired game-bootstrap interval that excludes zero.
2. The inputs provably describe the state before the predicted event (leak check passed, sanity differences that should be exactly zero are zero).
3. The identity gain is measured on top of the best model that knows everything except who the player is.
4. Anything read off the embeddings (axes, neighbours, groups) reproduces across fits trained on **disjoint** games, measured with rotation-free statistics and compared against a noise reference.
5. Each named axis or group has been checked against the obvious explanations (skill, warrior time, seat, scene) and still means something after they are regressed out.

## 1. Measure the right thing

- **Metric: normalized cross-entropy (NCE)** = held-out CE / entropy of that role's base-rate action mix. 1.0 means no better than base rates. Report queens and workers separately, and for workers both "known" (has an embedding) and "all" slots. Pooled numbers hide which role a change helps.
- **Folds by `game_id % 5`.** Everything that touches a fold's games (the pretrained GRU `ne+in+end_f{k}`, the vocabulary) must come from the same fold's training games.
- **Differences as paired game-bootstrap 95% intervals**, in points of NCE (× 100). A difference whose interval crosses zero is not a result, however consistent the sign looks.
- **Check fold-to-fold spread before trusting one fold.** The OOF run (players_v2, folds 0–4) put known-worker NCE at 0.5420–0.5437 and queens at 0.7456–0.7485: fold 0 was representative, so single-fold comparisons are fine for loss, but not for anything read off embeddings (section 4).
- **Know the size of the effect you are chasing.** Worker identity is worth −0.44 points on known workers; the worker head is worth −19.6 and seat state −1.8 to −3.0. A capacity change worth 0.03 points is noise for practical purposes even when its interval excludes zero (the embedding-size sweep 4–64 and the ladder were all within ±0.06: stop tuning).

## 2. Rule out leaks before celebrating

A large gain from a new input is a leak until proven otherwise.

- **Alignment.** For every per-state input, check that row t describes the state *before* event t, because the target `int_next` includes event t. `seat_leak_check.py` does this for the seat flags: sorted by power they match feature row t 100% and row t+1 only 72%, so they are pre-event. Write the same check for any new per-state input (forms, positions, timers).
- **Lookup baselines.** Predict the target from the new input alone with a count table (seat class only: NCE .983; class + flags: .688). If the model's gain is no larger than what the table gets, the model learned the input, not the player.
- **Exact-zero sanity differences.** Two configs that should be identical on some slice must differ by exactly 0.000 there (adding a worker embedding must not change queen loss beyond noise). A non-zero value means a wiring or data bug.
- **Symmetry and mirroring.** Team-swap augmentation must mirror worker seats inside ↔ outside, not roll them (see the killer-queen skill, "Seats mirror across teams"). Any per-seat or per-form quantity must move with the player under the swap.
- **Known past leaks:** the snail feature leaking the event timestamp (next-event work); the seat mirror bug. Assume there is another one.

## 3. Credit identity only on top of the strongest non-identity model

Identity soaks up whatever the model can't otherwise see, so its gain shrinks as the model learns more about the situation. Measure it last.

- The worker identity gain was −1.26 points with no seat state, −0.67 with the worker head, and −0.44 with seat state too. Only the last number is the player; the rest was the player's usual upgrades standing in for the missing state.
- So the order is: base-rate → anonymous model → add every situational input you have (context, time, head, seat, forms) → **then** add identity, and report the identity gain at that point.
- Also check what identity carries that cheap covariates already would: rating, home scene, era. The queen rating was dropped as an input because it identified queens almost as well as the embedding (too much context).

## 4. Treat embeddings as unidentified until shown otherwise

The vectors enter through a linear layer, so any rotation (and some rescaling) of all of them gives the same model. Coordinates mean nothing by themselves, and one training run is one sample.

- **Compare fits with rotation-free statistics** (`worker_stability.py`):
  - RSA: rank correlation of the player × player cosine matrices;
  - linear CKA;
  - re-identification after orthogonal Procrustes alignment (chance 1/n), and each player's self cosine;
  - k-nearest-neighbour overlap (chance k/(n−1));
  - per-axis rank agreement (PC1, PC2, ...; low values may be axes mixing, not noise);
  - k-means adjusted Rand index, **against the same fit with another k-means seed** as the reference.
- **Use disjoint data.** The five CV fits share 75% of each other's games and overstated everything. Disjoint 40% halves (`split_fit.py`, `scripts/players_halves.sh`) cut RSA from 0.72 to 0.46 and re-identification from 76% to 26%; a half-overlapping pair at the same size sat in between (0.56, 44%), which separates the overlap effect from the data-size effect. Always include the matched-size overlapping pair.
- **Remove the obvious axes and look again.** With drone rating and warrior time regressed out, disjoint RSA fell to 0.31. Most of what is stable is skill; style beyond skill is the fragile part.
- **Look per player, not just on average.** Self cosine rose only from 0.38 (50–100 games per half) to about 0.65 (800+). More games help slowly; identity's small share of the loss is the limit.
- **Average fits when you can.** Averaging the five Procrustes-aligned CV fits agreed better with each disjoint half than any single fit did (RSA 0.63 vs 0.54–0.57). Report the spread of each player's fold vectors (`avg_embeddings.py` writes `w_disp`).
- **Prefer behaviour space for comparisons.** Directions the network ignores still add distance between vectors. Distances between players' predicted action distributions on shared states (Jensen–Shannon) count only directions that change decisions. Still to do.

## 5. Name what an axis or group really is

- **Correlate every axis with the known quantities** (rating, warrior/speed time, inner seat, games played) and with action shares, and say what it is in those terms. Axis 1 of the worker map is skill and warrior time (Spearman +0.74 with rating); calling it a "style" would mislead.
- **Predict the known quantities from the embedding** with cross-validated R² (rating 0.61, warrior time 0.77), and predict home scene against a shuffled-label baseline (at chance: good, the vectors don't encode the cabinet).
- **Clusters must earn their names.** Report the silhouette (0.08 at k = 5 on the old map: no gaps, a continuum) and the across-fit ARI next to the seed reference. Keep k at the largest value that reproduces across disjoint fits (on the worker map that is 2–3, not 5).
- **Check the obvious confounds before attributing a difference to style:** skill, seat position, team and teammates, era and game version, scene or cabinet, and the state features we don't have (no on-screen positions, so position-driven choices look like temperament).

## 6. Show only what survives

- Display threshold above the training threshold. Train embeddings for players with ≥ 50 games (lowering that to 20 cost a little, raising it buys nothing), but show only players whose position is stable: the map now uses ≥ 400 seat-games, where disjoint RSA was 0.53 and re-identification 40%.
- Say on the page which numbers are upper bounds and what was fitted on what. Neighbour lists: trust the top two or three. Groups: reading aids, not types.
- When a later check weakens an earlier claim, update every place the old number appears (pages, podcast notes, skill files), or mark them as superseded.

## 7. Run hygiene

- Smoke-test every new config on CPU with `--limit-games 150 --epochs 1` under a `_limit<N>` tag; delete its outputs after. Check that step-0 losses match between configs that should start identical.
- Never edit code a running gpuq job imports; if a run needs a variant, use a wrapper (as `split_fit.py` patches the fold split) or swap files atomically after a compile check, and snapshot the scripts into the run directory.
- Save per-game and per-player evaluation sums, embeddings for every fit, the exact command, git commit and Pacific start and end times (AGENTS.md, "Keep data from GPU runs"). Every check above was run later from saved embeddings without retraining.
- Report each claim with its interval and its caveat in the same sentence. If only one fold or one pair exists, say so.

## Applying this to per-role embeddings

`+forms` gives each worker three vectors (drone, warrior, speed warrior), chosen per state from the seat flags. On fold 0 it beat the single embedding by −0.14 points on known workers [−0.16, −0.13] and −0.08 on queens. Before reading anything off the per-form vectors:

1. **Leak check the form selector.** The form at row t must come from the state before event t. Events that change form (taking a warrior or speed gate, dying) are exactly where a post-event form would leak the target. Count, per form, how often the selected form disagrees with row t+1's, and confirm the selector matches `seat_state` at t.
2. **Lookup baseline per form**: P(action | seat class, form) from counts, next to the model.
3. **Equal-capacity control.** Three 16-d vectors per player is three times the parameters. Compare against a single 48-d embedding (and `+forms+wd8` against `+wd16`/`+wd8`, as players_forms began to); otherwise "forms help" may just be "more parameters help".
4. **Per-form data thresholds.** Most drone mains have little warrior time. Count states per player per form (`w_form_states`) and set per-form display thresholds from per-form stability, not from total games.
5. **Stability per form, on disjoint halves.** Run `split_fit.py` with `+forms` on {0,1}, {2,3}, {1,2} and compute each form's RSA, re-identification and neighbour overlap separately. Expect the drone form of warrior mains to be the least stable.
6. **Does skill dominate each form's map too?** Regress rating out per form. If the warrior-form axis 1 is still rating, the per-form map is the pooled map again.
7. **Cross-form consistency as a check, not an assumption.** Is a player's drone vector related to their warrior vector (CCA or Procrustes between the two forms' spaces)? If it is, per-form maps can share a frame; if not, that is a finding.
8. **OOF before averaging.** Only fold 0 exists. Train folds 1–4 before building the averaged per-form maps.

## Red flags

- A new input gives a gain much larger than the lookup table on that input.
- A difference that should be exactly zero isn't.
- A result checked on overlapping fits only, or on one fold, presented without saying so.
- An axis or cluster named after a style without its rating and warrior-time correlations next to it.
- k-means groups reported without the seed reference ARI or a silhouette.
- Stability measured only on the players with the most games, or only on average.
- A capacity sweep that keeps going after the differences fall under a tenth of the effect being studied.

## Tools

| Check | Code | Output |
|---|---|---|
| NCE by role, bootstrap differences | `player_style.py --report-only --tag <run>` | `results_<run>.{txt,json}` |
| Seat-state alignment and lookup baselines | `seat_leak_check.py` | `runs/players_v2/seat_leak_check_f0.json` |
| Train on a subset of game parts | `split_fit.py --parts 0,1 player_style ...` | as the wrapped script |
| Disjoint and half-overlap fits | `scripts/players_halves.sh` (removed with the queen-only model; in git history) | `runs/players_half{01,23,12}` |
| Stability across fits | `worker_stability.py` (`--run/--folds` or `--embs a=x.npz,b=y.npz`) | `results_<name>_worker_stability.{txt,json}` |
| Average aligned fits | `avg_embeddings.py` | `runs/<run>/emb_<cfg>_avg5.npz` (with `w_disp`) |
| Map with axis, R², scene and cluster checks | `worker_map.py` | `results_<emb>_workermap.{txt,json}`, `pages/worker_map` |
| Methods write-up | `pages/worker_stability` | the Worker map stability artifact |
| Per-form leak, lookup, NCE, content, cross-form and stability checks | `form_validity.py --part ...` | `results_form_validity_<part>.{txt,json}` |
| Check in a run's evaluation (per-game x slot loss sums, per-form and per-worker sums, new-action calibration, run JSONs, embeddings) | `export_run_evals.py` after each run | `run_evals/<run>/` (npz in Git LFS) |

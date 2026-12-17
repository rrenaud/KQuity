# leaf_game_rep/

Can a game be represented by which leaves of the win-probability model it spends its time in, and does that
help the game quality classifier?

[Representation](#representation) · [Results](#results) · [Takeaways](#takeaways) · [Fresh holdout and leakage checks](#fresh-holdout-and-leakage-checks) · [Internal nodes](#internal-nodes) · [Square root before SVD](#square-root-before-svd) · [Downstream: win-prob log loss](#downstream-win-prob-log-loss) · [Retry: tree subsets and decay floor](#retry-tree-subsets-and-decay-floor) · [Files](#files)

## Representation

Every materialized state of a game goes through the preferred win-probability model (100 trees × 100 leaves,
`pred_leaf=True`). For each tree, the game gets the weighted fraction of its states that land in each leaf:
10,000 sparse dims, about 1,400 nonzero per game. Weightings:

- `Lt`: time; state i is weighted by how long it holds (dt to the next state).
- `Le`: event; every state counts once.
- `exp30` / `exp60`: dt × exp(−t/τ), with τ = 30 s or 60 s since gamestart (early game weighted up).
- `lin`: dt × (1 − t/duration).

`S<w>` is a TruncatedSVD (k = 32 unless noted) of that matrix, fit on the training games only.
`T` is 11 win-probability trajectory summaries (time-weighted |logit|, lead changes, total variation, ...).
`Q` is the 69 hand-made quality features.

## Results

Protocol of `game_quality_classifier/train_quality_classifier.py` (single model, no bagging): 16K unfiltered
(X00/X01 shards) vs 16K logged-in (shards 000–039), 80/20 split per seed, early stopping on val AUC.
Unf@p = share of the separate X02/X03 unfiltered eval shards passing at the threshold giving p% recall on the
693 late-tournament games; lower is better. Games on maps the Python parser does not know (bonus maps) are
dropped (0–28 per logged-in shard).

First pass (`experiment.py`, 5 seeds, mean ± std):

| features | dims | val AUC | Unf@99 | Unf@95 |
|---|---:|---:|---:|---:|
| Q | 69 | 0.928 | 27.9% | 20.8% |
| T | 11 | 0.839 | 56.6% | 41.5% |
| S (Lt, k = 64) | 64 | 0.916 | 29.1% | 23.0% |
| Lt (full sparse) | 10,000 | 0.926 | 30.4% | 21.5% |
| Le (full sparse) | 10,000 | 0.927 | 30.1% | 22.0% |
| Q+T | 80 | 0.929 | 28.2% | 20.2% |
| Q+S (k = 64) | 133 | 0.929 | 27.3% | 20.7% |

Combinations and early weighting (`combos.py 32`, 10 paired seeds; Δ vs Q in pp ± paired SE):

| features | val AUC | Unf@99 | Δ99 | Unf@95 | Δ95 |
|---|---:|---:|---:|---:|---:|
| Q | 0.9275 | 27.70% | | 20.76% | |
| Q+T | 0.9285 | 28.35% | +0.65 ± 0.29 | 20.43% | −0.33 ± 0.17 |
| SLt | 0.9142 | 29.29% | +1.59 ± 0.34 | 23.56% | +2.80 ± 0.16 |
| Sexp30 | 0.9124 | 29.20% | +1.50 ± 0.30 | 23.49% | +2.73 ± 0.23 |
| Sexp60 | 0.9153 | 27.63% | −0.07 ± 0.29 | 22.27% | +1.51 ± 0.20 |
| Slin | 0.9148 | 28.36% | +0.66 ± 0.24 | 22.52% | +1.77 ± 0.28 |
| Q+SLt | 0.9297 | 27.38% | −0.32 ± 0.18 | 20.59% | −0.16 ± 0.20 |
| Q+Sexp30 | 0.9288 | 27.03% | −0.67 ± 0.32 | 20.69% | −0.06 ± 0.21 |
| Q+Sexp60 | 0.9298 | 27.89% | +0.19 ± 0.28 | 20.32% | −0.44 ± 0.16 |
| Q+Slin | 0.9290 | 27.23% | −0.47 ± 0.24 | 20.48% | −0.28 ± 0.22 |
| Q+T+SLt | 0.9299 | 27.33% | −0.37 ± 0.21 | 20.58% | −0.18 ± 0.20 |
| Q+T+Sexp30 | 0.9296 | 27.04% | −0.66 ± 0.28 | 20.63% | −0.13 ± 0.20 |
| Q+T+Sexp60 | 0.9301 | 27.30% | −0.40 ± 0.26 | **20.20%** | −0.56 ± 0.23 |
| Q+T+Slin | 0.9298 | 27.02% | −0.68 ± 0.41 | 20.45% | −0.30 ± 0.18 |
| Q+T+SLt+Sexp30 | 0.9298 | **26.14%** | −1.56 ± 0.26 | 20.83% | +0.07 ± 0.24 |
| Q+T+SLt+Sexp60+Slin | 0.9291 | 26.96% | −0.74 ± 0.44 | 20.38% | −0.37 ± 0.19 |
| all of the above | 0.9287 | 27.04% | −0.66 ± 0.31 | 20.92% | +0.17 ± 0.19 |

## Takeaways

- **The leaf representation alone carries most of the quality signal.** With no hand-made features, the
  full sparse histogram gets within 0.7 pp of Q at Unf@95.
- **Early weighting helps the standalone representation.** exp60 beats uniform time weighting by 1.3 pp at
  Unf@95 and ties Q at Unf@99. exp30 is too early and is no better than uniform.
- **Added to Q, it gives at most about half a point.** Every Q+leaf arm is within about −0.7 to +0.2 pp at
  Unf@95. The best is Q+T+Sexp60 (−0.56 ± 0.23). The one large effect, −1.56 pp at Unf@99 for
  Q+T+SLt+Sexp30, comes with no gain at Unf@95.
- **Caveats.** The paired SE covers only training-split noise. The 99% threshold rests on about the 7th-lowest
  of 693 tournament games, so Unf@99 moves with a handful of games. With 16 arms, one 2–3 SE result is
  expected by chance. The production classifier is a 5-bag ensemble, which may absorb part of any gain.
  The win-probability model trained on logged-in games (this classifier's positives), which could inflate
  val AUC. The tournament-anchored Unf metrics are not inflated by it.

## Fresh holdout and leakage checks

`fresh_check.py` retrains the arms (same training games, minus any 2026 holdout game). It sets thresholds on the
2026 late-tournament holdout (1,231 of the 1,239 wide-set games; 8 are on bonus maps). It measures pass rates on
19,797 fresh 2026 unfiltered games (shards 10x2/10x3, 11x2/11x3; `fresh`) and on the original X02/X03 shards
(`old`). Neither set took part in choosing arms.

**Leakage control.** `train_leak_model.py` trains a throwaway win-probability model with the preferred recipe
on 155K games from shards [0-9][0-9][56]. It excludes every game with a login and every tournament game, so
the model never saw the classifier's positives, its unfiltered train/eval shards, or the holdouts. The leaf
features are rebuilt from it (`cache_leak/`).

Per-seed: 10 seeds, Δ vs Q in pp ± paired SE.

| arm | val AUC (pref / leak) | fresh@99 pref | fresh@99 leak | fresh@95 pref | fresh@95 leak |
|---|---|---:|---:|---:|---:|
| Q | 0.9270 | 32.42% | 32.42% | 25.97% | 25.97% |
| Q+T | 0.9278 / 0.9279 | −0.38 ± 0.17 | −0.13 ± 0.15 | −0.08 ± 0.18 | +0.21 ± 0.20 |
| Q+SLt | 0.9289 / 0.9286 | −0.10 ± 0.24 | −0.64 ± 0.16 | +0.69 ± 0.17 | +0.31 ± 0.14 |
| Q+Sexp60 | 0.9293 / 0.9287 | −0.55 ± 0.22 | −0.94 ± 0.18 | −0.21 ± 0.17 | −0.16 ± 0.14 |
| Q+T+Sexp60 | 0.9298 / 0.9295 | −0.60 ± 0.19 | −1.01 ± 0.20 | −0.21 ± 0.12 | −0.40 ± 0.13 |
| Q+T+Slin | 0.9294 / 0.9292 | −1.05 ± 0.21 | −1.70 ± 0.19 | −0.42 ± 0.16 | −0.36 ± 0.13 |
| Q+T+SLt+Sexp30 | 0.9293 / 0.9296 | −0.69 ± 0.28 | −0.98 ± 0.14 | −0.31 ± 0.18 | −0.30 ± 0.11 |

Average of the 10 seeds' predictions, Δ vs Q with a 95% paired bootstrap over the tournament and fresh
unfiltered games:

| arm | fresh@99 pref | fresh@99 leak | fresh@95 pref | fresh@95 leak |
|---|---|---|---|---|
| Q+Sexp60 | −0.33 [−1.74, +1.03] | −1.18 [−2.52, +0.55] | −0.39 [−1.44, +0.64] | −0.55 [−1.67, +0.73] |
| Q+T+Sexp60 | −0.43 [−1.95, +0.94] | −0.41 [−2.43, +0.62] | −0.27 [−1.46, +0.91] | −0.61 [−1.79, +0.55] |
| Q+T+Slin | −0.90 [−2.20, +0.31] | −1.25 [−3.15, −0.06] | −0.94 [−2.10, +0.49] | −0.43 [−1.74, +0.73] |
| Q+T+SLt+Sexp30 | −0.55 [−2.06, +1.02] | −0.86 [−2.38, +0.33] | −0.37 [−1.92, +0.78] | −0.56 [−1.61, +0.69] |

Full tables: `results_fresh_preferred.txt`, `results_fresh_leak.txt`.

- **The gain is not leakage.** With the leak model, val AUC rises just as much (0.9270 → about 0.929), and
  the pass-rate gains are the same size or larger. Leaf features from a model that never saw a logged-in game
  help as much.
- **Early weighting is consistently in the right direction.** With either model, every early-weighted Q+leaf
  arm beats Q in per-seed means on both fresh metrics and on the old eval. Uniform-time leaves (Q+SLt) are
  worse at @95. Training-seed noise does not explain this.
- **On fresh data, the effect is about −0.2 to −0.6 pp at @95 and −0.5 to −1.7 pp at @99.** That is about half
  of what the original selection suggested at @95.
- **The holdout cannot resolve an effect this size.** The bootstrap interval over eval games is about 2–3 pp
  wide, dominated by the 1,231 tournament games that set the threshold. Only one of the 24 fresh intervals (6 arms × 2 models × 2 recall levels) excludes 0.
- **Overfitting.** The single models are not overfit: the val AUC gain reproduces with an independent leaf
  model. Ranking among the leaf variants is selection noise: the best arm changed between eval sets
  (Q+T+Sexp60 on the original eval, Q+T+Slin on fresh).
- **Next.** To act on it, measure the downstream win-probability log loss on the fresh tournament set after
  re-selecting training data with Q+T+Sexp60 vs Q (`temporal_quality/generalization.py`). That metric decides
  the recipe. A 0.3 pp change in pass rate is unlikely to show there.

## Internal nodes

`NODE_W=exp60,lin ARMS=... python leaf_game_rep/fresh_check.py [cache] [tag]` adds `N<w>`. For each internal
node, `N<w>` is the share of the game's weighted time whose states pass through it, i.e. the sum of the leaf
shares beneath it: 99 nodes per tree, 9,900 dims, built from the cached leaf matrices through the tree
structure. As with leaves, it is SVD-32 before the classifier. Fresh holdout, per-seed Δ vs Q in pp ± paired
SE (full tables: `results_fresh_nodes_{pref,leak}.txt`):

| arm | fresh@99 pref | fresh@99 leak | fresh@95 pref | fresh@95 leak |
|---|---:|---:|---:|---:|
| Q+Sexp60 (leaves) | −0.55 ± 0.22 | −0.94 ± 0.18 | −0.21 ± 0.17 | −0.16 ± 0.14 |
| Q+Nexp60 (nodes) | +0.61 ± 0.16 | −0.45 ± 0.16 | +0.37 ± 0.17 | +0.37 ± 0.22 |
| Q+T+Sexp60 | −0.60 ± 0.19 | −1.01 ± 0.20 | −0.21 ± 0.12 | −0.40 ± 0.13 |
| Q+T+Nexp60 | +0.21 ± 0.13 | −0.51 ± 0.22 | +0.08 ± 0.13 | +0.16 ± 0.23 |
| Q+T+Sexp60+Nexp60 | −0.45 ± 0.19 | −0.86 ± 0.27 | −0.36 ± 0.23 | −0.31 ± 0.22 |
| Q+T+Slin | −1.05 ± 0.21 | −1.70 ± 0.19 | −0.42 ± 0.16 | −0.36 ± 0.13 |
| Q+T+Nlin | −0.07 ± 0.12 | −0.71 ± 0.20 | −0.05 ± 0.17 | −0.11 ± 0.15 |

- **Node shares are worse than leaf shares**, with both win-prob models. Alone with Q they hurt at 95%
  (+0.37 pp). Adding them to the leaf features changes nothing.
- **Likely why:** node shares are nested and the shallow ones hold most of the mass in every game, so the
  uncentered SVD spends its 32 components on coarse splits (time with more or fewer berries, snail ahead or
  behind). Those largely duplicate the hand features. The same unscaled-SVD issue as with leaves, only worse;
  a per-column scaling or square root would be the fair test.

## Square root before SVD

`SQRT_W=exp60,lin` adds `H<w>` = SVD-32 of sqrt(leaf shares) and `HN<w>` = SVD-32 of sqrt(node shares).
Per tree, √p has unit length, and Euclidean distance between √p and √q is the Hellinger distance between the
two leaf distributions. The root shrinks large shares and stretches small ones and roughly evens out
count-like noise, so the SVD no longer spends itself on the leaves every game visits. Fresh holdout,
per-seed Δ vs Q in pp ± paired SE (full tables: `results_fresh_sqrt_{pref,leak}.txt`):

| arm | fresh@99 pref | fresh@99 leak | fresh@95 pref | fresh@95 leak |
|---|---:|---:|---:|---:|
| Q+Sexp60 (raw leaves) | −0.55 ± 0.22 | −0.94 ± 0.18 | −0.21 ± 0.17 | −0.16 ± 0.14 |
| **Q+Hexp60 (sqrt leaves)** | **−1.27 ± 0.21** | **−1.11 ± 0.24** | **−0.76 ± 0.18** | **−0.48 ± 0.15** |
| Q+Nexp60 (raw nodes) | +0.46 ± 0.16 | −0.50 ± 0.17 | +0.32 ± 0.13 | +0.30 ± 0.20 |
| Q+HNexp60 (sqrt nodes) | −0.09 ± 0.09 | −1.42 ± 0.16 | +0.29 ± 0.21 | −0.36 ± 0.16 |
| Q+T+Sexp60 | −0.60 ± 0.19 | −1.01 ± 0.20 | −0.21 ± 0.12 | −0.40 ± 0.13 |
| Q+T+Hexp60 | −1.50 ± 0.16 | −0.95 ± 0.15 | −0.51 ± 0.13 | −0.44 ± 0.14 |
| Q+T+HNexp60 | −0.37 ± 0.15 | −1.22 ± 0.21 | −0.05 ± 0.16 | −0.58 ± 0.12 |
| Q+T+Hexp60+HNexp60 | −0.87 ± 0.12 | −1.44 ± 0.16 | −0.24 ± 0.15 | −0.57 ± 0.11 |
| Q+T+Slin | −1.05 ± 0.21 | −1.70 ± 0.19 | −0.42 ± 0.16 | −0.36 ± 0.13 |
| Q+T+Hlin | −0.92 ± 0.14 | −1.56 ± 0.22 | −0.53 ± 0.11 | −0.54 ± 0.17 |

(Raw-node rows differ from the previous section by up to 0.15 pp: run-to-run variation with the same seeds.)

- **Sqrt helps leaves, consistently.** Q+Hexp60 beats Q+Sexp60 with both models, at both recall levels and on
  the old eval set too: −0.76 / −0.48 pp at fresh@95 vs −0.21 / −0.16. It is the best arm without
  trajectory features, and trajectory features add nothing on top of it.
- **Still not individually confirmed.** Seed-averaged, Q+Hexp60 is −1.00 pp [−2.09, +0.25] at fresh@95 with
  the preferred model: the interval still includes 0, as the 1,231-game tournament anchor limits it.
- **Sqrt rescues nodes only with the leak model** (fresh@95 −0.36 vs +0.30 raw); with the preferred model they
  stay worse than Q. Nodes on top of sqrt leaves add nothing. Leaves are the better representation.
- **Candidate recipe:** Q + SVD-32 of sqrt(exp60-weighted leaf shares). The next test is downstream
  win-probability log loss after re-selecting training data with it.

## Downstream: win-prob log loss

`downstream.py` (time split at 2026-01-16, as `temporal_quality/generalization.py --split time`):

1. Two 5-bag quality classifiers (80% bootstrap, seeds 0–4) on the same 16K + 16K training games:
   **Q** (69 hand features) and **QH** (Q + SVD-32 of sqrt(exp60 leaf shares)).
2. Both score every game in unfiltered shards 000–925 (924,215 games, all before the cutoff; holdout games
   excluded).
3. Per classifier, the top 20% (184,843 games) or top 10% (92,421) train a win-probability model with the
   preferred recipe (90% state drop, symmetry augmentation, 100 leaves / 100 trees), 3 seeds.
4. Log loss over all states on the 2026 late-tournament holdout (1,231 games), the old late-tournament games
   (693), and 5,000 fresh 2026 unfiltered games. Paired game bootstrap on seed-averaged per-game loss.

Milli-nats per state; Δ = QH − Q, negative = QH better (`results_downstream.txt`):

| eval set | top | Q | QH | Δ | seed SD | 95% bootstrap |
|---|---:|---:|---:|---:|---:|---|
| 2026 tournament | 20% | 561.12 | 561.16 | +0.04 | 0.25 | [−0.51, +0.58] |
| old tournament | 20% | 567.23 | 567.10 | −0.13 | 0.26 | [−0.80, +0.54] |
| 2026 unfiltered | 20% | 585.03 | 585.62 | +0.59 | 0.28 | [+0.16, +1.04] |
| 2026 tournament | 10% | 561.25 | 562.48 | +1.23 | 0.26 | [+0.13, +2.29] |
| old tournament | 10% | 566.00 | 567.09 | +1.09 | 0.50 | [−0.36, +2.53] |
| 2026 unfiltered | 10% | 585.28 | 587.21 | +1.93 | 0.27 | [+1.15, +2.75] |

- **QH does not pick better training data.** At 20% it ties on tournament play and is worse on fresh unfiltered
  games (+0.59). At 10% it is worse everywhere (+1.2 on 2026 tournament games, interval excludes 0).
- **The harm grows as the selections diverge.** Overlap with Q's selection is 92.3% at 20% and 82.9% at 10%;
  the games QH swaps in are worse training data than the ones it swaps out. QH's selections also hold ~1%
  fewer states, too little to explain this (60K → 180K games is worth about 1.6 milli-nats).
- **Pass rate is not the target.** The leaf features lower Unf@95/99 but select games that train a worse
  win-prob model. A plausible reason: the leaf features describe games as the current win-prob model sees
  them, so QH favors games resembling what that model already fits, which adds less new information.
  This was not tested.
- **Verdict: do not adopt.** The hand-feature classifier stays. If the leaf representation is revisited,
  judge it by downstream log loss from the start.

## Retry: tree subsets and decay floor

See [writeup.md](writeup.md#retry-tree-subsets-and-decay-floor). The best variant (all 100 trees, linear decay to
0) nearly matches the hand features on pass rate with SVD features alone, but neither it nor hand + it beats the
hand features downstream (`results_sweep_trees_floor.txt`, `results_downstream_lin.txt`).

## Files

- `extract.py`: per shard, the 69 quality features, `Lt`/`Le` leaf occupancy and trajectory summaries
  (cache in `cache/`, gitignored, ~600 MB).
- `extract_early.py`: early-weighted leaf occupancy (`cache_early/`, gitignored).
- `experiment.py`: first pass (Q, T, S, full sparse, combinations, linear probes).
- `svd_sweep.py`: Q + SVD-k for k = 8–128 (not yet run to completion).
- `combos.py [k]`: feature-set combinations and early weightings, 10 paired seeds.
- `build_fresh_tournament.py`: pulls the 2026 wide tournament holdout out of the unfiltered CSVs.
- `fresh_check.py [leaf_cache] [tag]`: fresh-holdout evaluation with a paired bootstrap.
- `sweep_trees_floor.py`: first-n-trees × linear-decay-floor sweep of sqrt-SVD features (see `writeup.md`).
- `downstream.py {prep|pool|train|all}`: `DS_ARMS` / `DS_TAG` choose the classifiers and output dir; downstream win-prob log loss test (`downstream/`, gitignored, ~4 GB).
- `train_leak_model.py`: leakage-control win-probability model (`leak_model.mdl`, gitignored). Rebuild its
  leaves with `LEAF_MODEL=leaf_game_rep/leak_model.mdl LEAF_OUT=leaf_game_rep/cache_leak python leaf_game_rep/extract_early.py`.

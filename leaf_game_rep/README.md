# leaf_game_rep/

Can a game be represented by which leaves of the win-probability model it spends its time in, and does that
help the game quality classifier?

[Representation](#representation) · [Results](#results) · [Takeaways](#takeaways) · [Files](#files)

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
- **Next.** Before adopting a variant, check Q+T+Sexp60 in the bagged-ensemble recipe on the fresh 2026
  tournament holdout. The downstream metric is win-probability log loss after re-selecting the training data
  (see `temporal_quality/`).

## Files

- `extract.py`: per shard, the 69 quality features, `Lt`/`Le` leaf occupancy and trajectory summaries
  (cache in `cache/`, gitignored, ~600 MB).
- `extract_early.py`: early-weighted leaf occupancy (`cache_early/`, gitignored).
- `experiment.py`: first pass (Q, T, S, full sparse, combinations, linear probes).
- `svd_sweep.py`: Q + SVD-k for k = 8–128 (not yet run to completion).
- `combos.py [k]`: feature-set combinations and early weightings, 10 paired seeds.

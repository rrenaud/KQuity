# Compressing the preferred win-probability model

[Summary](#summary) · [Setup](#setup) · [Step 1: lossless re-encoding](#step-1-lossless-re-encoding) · [Step 2: leaf codebook](#step-2-leaf-codebook) · [Step 3: global L1 leaf refit](#step-3-global-l1-leaf-refit) · [Where the bytes go](#where-the-bytes-go) · [Caveats](#caveats) · [Next steps](#next-steps) · [Reproducing](#reproducing) · [References](#references)

Goal: shrink `current_preferred_model.mdl` (100 trees × 100 leaves, 1.14 MB LightGBM text)
as far as possible while keeping its predictions close to the original, measured as
KL(teacher ‖ student) between the two Bernoulli win probabilities.

## Summary

All numbers are means over 3 seeds; each seed is a separate draw of 6,000 fit and 6,000 eval games.

| encoding | size | vs 1.14 MB | mean KL (held-out) | p99 abs Δp | tournament log-loss Δ |
|---|---|---|---|---|---|
| Step 1, bit-exact (f64 leaves) | 91.3 KB | 12.5× | 0 (7e-18) | 0 | 0 |
| Step 1, f32 leaves | 52.8 KB | 21.7× | 2e-18 | 0 | 0 |
| Step 2, K = 256 codebook + refit | 25.8 KB | 44× | 2.3e-7 | 0.08 pp | +0.00001 |
| **Step 2, K = 64 codebook + refit** | **22.7 KB** | **50×** | **4.9e-6** | **0.36 pp** | +0.00002 ± 0.00005 |
| Step 2, K = 16 codebook + refit | 20.1 KB | 57× | 7.7e-5 | 1.5 pp | +0.00014 ± 0.00017 |
| Step 3, relaxed L1 α=1e-5, K = 64 | 17.7 KB | 65× | 1.4e-4 | 2.4 pp | −0.00015 ± 0.00012 |
| Step 3, relaxed L1 α=3e-5, K = 32 | 13.9 KB | 82× | 6.5e-4 (seed-unstable, see below) | 4.1 pp | +0.00008 ± 0.00030 |
| Step 3, relaxed L1 α=1e-4, K = 16 | 10.0 KB | 115× | 3.7e-3 | 9.3 pp | +0.00172 ± 0.00012 |

![size vs KL](size_vs_kl_eval.png)

* **Lossless re-encoding is 12.5× smaller than the text file.** The model has only 381 distinct
  (feature, threshold) splits, so a shared split table plus 64-bit leaves takes 91 KB.
  Float32 leaves halve that, at KL ≈ 1e-18.
* **The DAG (merging identical subtrees) does nothing on its own.** With exact float leaves, no two subtrees
  in the 100 trees are identical. Sharing appears only once leaves are quantized, and even
  then the back-references save under 100 subtrees at K = 4 and none at K ≥ 64.
* **A shared leaf codebook is the cheap win.** Each doubling of K costs about 1.4 KB and cuts
  KL about 4×, as expected when quantization error ∝ 1/K². Refitting the K values by
  p(1−p)-weighted least squares is free in bytes and cuts KL by 10–50%; by 2.7× at K = 4.
* **Step 3 helps only at the small, lossy end.** At KL ≈ 1.4e-4 it saves about 1.7 KB over the
  codebook alone, and at KL ≈ 6e-4 about 4.5 KB (25%). At KL ≤ 2e-5 it saves nothing: the
  pruned leaves cost more fidelity than their bytes are worth.
* **Tree structure is the floor.** At K = 64, structure (split table, tags, split features and thresholds) is two thirds of the file
  ([Where the bytes go](#where-the-bytes-go)). Getting well below ~14 KB without losing fidelity needs
  structural merging (step 4), not better leaf coding.


## Setup

**Teacher.** `current_preferred_model.mdl` → `qf_200k_symaug_100l_100t.mdl`: 9,900 splits,
10,000 leaves, numerical splits only, `missing_type=None`.

**Data** (`harness.py`, per seed). Games drawn at random from
`quality_filtered/encoded/all_games.kqg` (275,168 games), excluding the tournament holdout:

| set | games | states | used for |
|---|---|---|---|
| fit | 6,000 | 1,000,000 (subsampled from ~1.9M symmetry-augmented) | k-means weights, codebook refit, lasso |
| eval | 6,000, disjoint from fit | 1,000,000 | headline KL |
| tour | all 693 `late_tournament_games` | 322,406 (symmetry-augmented, all states) | KL, plus log-loss/Brier/AUC against real outcomes |

The fit and eval games may overlap the teacher's own training games. That is fine
here: the target is the teacher's output, not the labels, and fit/eval are disjoint by game.

**Metric.** Mean Bernoulli KL(p_teacher ‖ p_student) per state. Because the student's
logit differs from the teacher's by Δ, KL ≤ Δ²/8, and to second order KL ≈ ½·p(1−p)·Δ². So every
refit below is a least-squares fit on the logits, weighted by p(1−p) at each state.

**Size.** Every variant is serialized by `forest_codec.py`, the bytes are decoded again,
and the decoded model is run with an independent tree traversal on 20k states of each
eval set. The run aborts if that traversal differs from the scored logits by more than 1e-6.
So each reported size is the size of a file that reproduces the reported numbers.
Two numbers are given:

* **LZMA**: real bytes (five column streams + header, raw LZMA2, preset 9e).
* **AC est.**: the code length an adaptive context-model arithmetic coder would reach
  (KT estimator; contexts: parent split feature for the split feature, the feature for
  the threshold rank, depth × parent feature for node tags, tree-index decile for
  leaf codes). This one is an estimate, accurate to a few bytes, but no such coder is implemented.

Codec layout: a shared split table (per feature, sorted float32 thresholds, rounded
*down* from LightGBM's float64 so that `x <= t32` ⇔ `x <= t64` for every float32 input),
a float32 codebook, then preorder streams `tags / feats / threshold ranks / leaves /
back-refs`. The forest is hash-consed, so identical subtrees anywhere in the forest are one
node and later copies are written as a back-reference (DAG). A split whose two children
are identical is removed.

## Step 1: lossless re-encoding

| variant | LZMA bytes | AC est. | unique nodes | mean KL |
|---|---|---|---|---|
| tree, f64 leaves | 91,310 | 93,911 | 19,900 | 7e-18 |
| DAG, f64 leaves | 91,326 | 93,911 | 19,900 | 7e-18 |
| tree, f32 leaves | 52,829 | 53,911 | 19,900 | 2e-18 |
| DAG, f32 leaves | 52,829 | 53,911 | 19,900 | 2e-18 |

The decoded f64 model reproduces LightGBM's raw scores exactly: max |Δ| = 0.0 on 21k
tournament states. The nonzero KL is float64 summation-order noise between LightGBM
and the numpy gather-sum. Leaves are about three quarters of the f32 file (40 KB raw). Back-references find nothing to share.

## Step 2: leaf codebook

All 10,000 leaves are replaced by K shared float32 values. The values come from k-means on the leaf values, each leaf weighted by
Σ p(1−p) over the fit states that reach it (a second-order KL weight). An optional
refit then solves for the K values plus an intercept by weighted least squares
against the teacher logits on the fit set.

| K | LZMA bytes | KL, k-means | KL, + refit | p99 abs Δp (refit) | tournament log-loss Δ (refit) | unique nodes |
|---|---|---|---|---|---|---|
| 4 | 15,045 | 5.6e-3 | 2.1e-3 | 7.5 pp | +0.00257 | 6,515 |
| 8 | 18,469 | 6.4e-4 | 3.2e-4 | 3.0 pp | +0.00109 | 8,004 |
| 16 | 20,064 | 1.0e-4 | 7.7e-5 | 1.5 pp | +0.00014 | 8,991 |
| 32 | 21,342 | 2.1e-5 | 1.8e-5 | 0.72 pp | +0.00001 | 9,510 |
| 64 | 22,657 | 5.4e-6 | 4.9e-6 | 0.36 pp | +0.00002 | 9,825 |
| 128 | 24,092 | 1.3e-6 | 1.1e-6 | 0.17 pp | +0.00001 | 9,993 |
| 256 | 25,763 | 2.7e-7 | 2.3e-7 | 0.08 pp | +0.00001 | 10,146 |

KL on the tournament holdout tracks the held-out QF KL within about 35% at every K
([plot](size_vs_kl_tour.png)), so the compression error doesn't depend on which population the states come from.
Seed-to-seed std is 2–20% of the mean (see `summary_table.md`).
At small K, sibling leaves that share a code collapse their parent split, so the
node count drops (19,900 → 6,515 at K = 4). That collapse is where most of the
byte savings at small K come from, more than from shorter leaf codes.

## Step 3: global L1 leaf refit

This follows Ren et al. (2015). Every fit state activates exactly one leaf per tree, so the
forest's logit is linear in the 10,000 leaf values. Lasso (sklearn coordinate
descent, warm-started from the teacher's leaves, rows scaled by √(p(1−p))) regresses the
teacher's logit on those leaf indicators. Leaves driven to zero merge with a zero sibling. A **relaxed** refit
(LSQR on the surviving leaves, no penalty) then removes the lasso shrinkage, and the step 2
codebook (K = 16/32/64, with 0 pinned as code 0) is applied on top.

| α | nonzero leaves | f32 leaves: bytes / KL | relaxed f32: KL | relaxed + K=32: bytes / KL | relaxed + K=64: bytes / KL |
|---|---|---|---|---|---|
| 1e-4 | ~1,700 | 16,200 / 5.1e-3 | 3.5e-3 | 10,228 / 3.6e-3 | 10,597 / 3.5e-3 |
| 3e-5 | ~3,190 | 25,260 / 2.0e-3 | 6.1e-4 † | 13,923 / 6.5e-4 † | 14,553 / 6.2e-4 † |
| 1e-5 | ~4,870 | 34,016 / 3.0e-4 | 1.3e-4 | 16,844 / 1.7e-4 | 17,665 / 1.4e-4 |
| 3e-6 | ~6,750 | 42,458 / 8.0e-5 | 3.8e-5 | 19,232 / 7.5e-5 | 20,307 / 4.4e-5 |
| 1e-6 | ~7,980 | 47,123 / 2.7e-5 | 1.4e-5 | 20,316 / 4.9e-5 | 21,546 / 2.0e-5 |

† Seeds 0 and 1 give 3.6–4.0e-4 here. In seed 2 the relaxed refit ended at KL 1.1e-3 on
the *fit* set as well, so the solver is at fault (LSQR, `iter_lim=2000`, started from the
shrunken lasso solution), not overfitting. Not yet diagnosed.

Observations:

* **Relaxing matters.** Plain lasso shrinks the surviving leaves and loses 2–6× in KL
  compared with the relaxed refit on the same support.
* **Float32 leaves are a bad fit for lasso output.** With f32 leaves the pruned model is *larger* than step 2 at equal
  KL. The savings appear only once the step 2 codebook is applied on top.
* **Lasso didn't converge** for α ≤ 3e-5: it hit the 2,000-iteration cap at ~14 min per
  α on 1M rows. The relaxed refit compensates on the fit set, but a better solver
  might find sparser supports at the same KL.
* **Tail errors grow faster than mean KL.** Max |Δlogit| on eval is 2.2–5 for the pruned
  models at α ≤ 3e-5 (8.4 at α = 1e-4), against 0.66–0.80 for K = 64 codebooks and 0.16–0.22
  for K = 256. p99 |Δp| goes from 0.36 pp (K = 64) to 2.4–4 pp (pruned).
  If the model feeds displays where rare game states matter, check p99/max, not just mean KL.
* **Tournament log-loss slightly *improves*** for α = 1e-5: all 9 seed × K runs come out below
  the teacher (−0.00006 to −0.00047, mean −0.00011 to −0.00034 by K). This looks like mild
  regularization, but the seed std covers only fit-set sampling: all seeds share the same 693
  tournament games, so it is not evidence of a real accuracy gain.

## Where the bytes go

Adaptive-coder estimate by stream (seed 0, bytes):

| variant | header + tables | node tags | split features | threshold ranks | leaves | total est. | LZMA |
|---|---|---|---|---|---|---|---|
| Step 1, f32 leaves | 1,643 | 2,520 | 5,678 | 4,069 | 40,000 (raw) | 53,911 | 52,829 |
| Step 2, K = 64 | 1,899 | 2,520 | 5,677 | 4,069 | 7,056 | 21,262 | 22,629 |
| Step 2, K = 8 | 1,675 | 2,450 | 5,384 | 3,939 | 3,193 | 16,738 | 18,500 |

Once leaves are codes, structure (tags + features + thresholds) is about 12 KB of the
roughly 21 KB. The split-feature stream is ~4.6 bits per split even when conditioned on the
parent's feature; the threshold rank is ~3.3 bits given the feature. LZMA is 6–11% worse
than the adaptive coder for codebook variants. It is better when leaves are raw floats,
because the estimate counts those at a flat 32 bits.

## Caveats

* Fit and eval states come from QF games that may overlap the teacher's training set.
  That's acceptable for a fidelity metric, but the tournament log-loss rows are the only
  check against real outcomes, and they share one fixed 693-game holdout.
* States are symmetry-augmented and subsampled to 1M per set. Consecutive states within a game are
  strongly correlated, so the effective sample is closer to 6,000 games than to 1M states.
* The "AC est." column is an estimated code length; only the LZMA sizes are realized files.
* Thresholds are stored as float32, which is exact only for float32 inputs. That holds for
  the materialized features, but a caller passing float64 values that fall between
  float32 neighbours could branch differently.

## Next steps

1. **Step 4: node merging (Decision Jungles style).** Structure now dominates, so greedily merge
   subtree pairs (within a tree and across trees at the same depth) by smallest
   p(1−p)-weighted KL increase, refit leaves (step 3's relaxed LS), and repeat.
2. **A real context-model arithmetic coder** for the streams. The estimate says 6–10% below LZMA.
3. **A better step 3 solver**: e.g. a GPU or proximal-gradient lasso, or a hierarchical penalty on
   node deltas so whole subtrees zero out together, to fix the non-convergence and the seed-2 failure.
4. **Distillation baseline**: a small GBDT trained on teacher labels, to check
   that graph compression beats simply training a smaller model.

## Reproducing

```
# data from KQ_hivemind_data; cache path is for the materialized states (~2 GB per seed)
export KQ_DATA=/path/to/KQ_hivemind_data KQ_COMPRESSION_CACHE=/tmp/kq_compression_cache
python model_compression/harness.py --seed 0 --alphas 1e-6,3e-6,1e-5,3e-5,1e-4   # ~1.5 h, ~5 GB RAM
python model_compression/summarize.py > model_compression/summary_table.md
python model_compression/plot_results.py eval_kl_mean
```

Files: `forest_codec.py` (codec, DAG, decoder, coder estimate) · `harness.py` (data,
steps, metrics) · `results_seed{0,1,2}.json` (every variant, every metric) ·
`summary_table.md` (mean ± std across seeds) · `plot_results.py`.

## References

* Shotton, Sharp, Kohli, Nowozin, Winn, Criminisi. *Decision Jungles: Compact and Rich Models for Classification.* NIPS 2013.
* Ren, Cao, Wei, Sun. *Global Refinement of Random Forest.* CVPR 2015. (Step 3.)
* Ba, Caruana. *Do Deep Nets Really Need to Be Deep?* NIPS 2014. (Logit matching.)
* Kumar, Goyal, Varma. *Resource-efficient Machine Learning in 2 KB RAM for the Internet of Things.* ICML 2017.
* Painsky, Rosset. *Compressing Random Forests.* ICDM 2016. (Entropy-coding forests.)
* Joly, Schnitzler, Geurts, Wehenkel. *L1-based compression of random forest models.* ESANN 2012.

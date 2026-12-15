# Step 5a: rule lists of teacher paths, Ren-style pruning, and residual GBDTs

[Summary](#summary) · [Method](#method) · [Results](#results) · [Pareto table](#pareto-table) · [Findings](#findings) · [Caveats](#caveats) · [Reproducing](#reproducing)

This extends the compression study in [README.md](README.md). The teacher is `current_preferred_model.mdl`, with 100 trees × 100 leaves. The metric is mean KL(teacher ‖ student) on the held-out eval states. Sizes are real LZMA bytes of one `forest_codec` file. That file is decoded and checked against the scored logits on 20k eval and 20k tour rows (max abs diff < 1e-6). All numbers are means over seeds 0, 1 and 2 unless noted.

## Summary

![size vs KL](rules_residual_size_vs_kl.png)

**Bytes needed to reach a given mean eval KL.** Each front is interpolated log-log, 3-seed means. "—" means the method never reached that KL.

| method | KL 1e-2 | 3e-3 | 1e-3 | 6e-4 | 3e-4 | 1.5e-4 | 1e-4 | 5e-5 |
|---|---|---|---|---|---|---|---|---|
| existing front (steps 2+3) | ≤9,977 * | 10,874 | 12,935 | 14,635 | 16,310 | 17,329 | 18,478 | **20,045** |
| **plain distillation GBDT** (baseline) | **746** | **2,163** | — | — | — | — | — | — |
| 5a rules, OMP ranking, linear comb only | 3,622 | 6,649 | 9,776 | 10,859 | 13,943 | 16,665 | 18,173 | 20,089 |
| 5a OMP rules + residual GBDT | 2,176 | 4,900 | 9,230 | 11,030 | — | — | — | — |
| **5a-ren** (Ren et al. refit + sibling-merge pruning) | 2,153 | 3,307 | **6,445** | **7,713** | **12,548** | **14,230** | **17,172** | — |
| 5a-ren + residual GBDT | 2,876 | 3,501 | 6,332 † | 7,894 | — | — | — | — |
| EBM (GA2M) + residual GBDT (seed 0 only) | ≥34,055 | ≥34,055 | — | — | — | — | — | — |

\* The existing front's smallest model is 9,977 B at KL 3.7e-3.
† Within seed noise of 5a-ren alone; see [Findings](#findings).

* **The rules beat the existing front, but only with OMP ranking.** With greedy OMP ranking and a weighted-LS linear comb, the rule list is 25–35% smaller than the front between KL 3e-3 and 6e-4. For example, N = 2000 rules at K = 32 is 10.7 KB at KL 6.2e-4, against 13.9 KB at 6.5e-4. Ranking by traffic or traffic × value² is far worse and never gets below KL 2e-3.
* **The residual GBDT on top of the rules adds almost nothing.** It helps only when the rule list is tiny (N ≤ 200). There, plain distillation is better still. Once N ≥ 1000 the residual's validation KL hardly moves: 1.58e-3 → 1.51e-3 at N = 1000 over 40 trees.
* **Plain distillation wins below ~2.5 KB.** A small GBDT trained with the cross-entropy objective on teacher probabilities reaches KL 3.6e-3 in 1.6 KB (7 leaves × 80 trees, K = 32). The existing front needs 10 KB for that KL. But distillation flattens out around 1–2e-3: 160 trees × 31 leaves is 13.5 KB at 1.2e-3. Its tail errors are also worse (max |Δlogit| ≈ 6 vs ≈ 3 for Ren at matched KL).
* **Ren et al. pruning is the best new front from 3 KB to 17 KB.** Between KL 3e-3 and 1e-4 it is 1.3–2× smaller than the existing front. Headline points:
  * 7.4 KB at 6.5e-4, vs 13.9 KB on the front;
  * 9.3 KB at 4.1e-4;
  * 13.3 KB at 1.8e-4, vs 16.8 KB at 1.7e-4;
  * 18.4 KB at 6.5e-5, vs about 19.5 KB.

  It also beats OMP rules at every KL. Seed std is 1–6% of the mean, far below the gaps.
* **Step 2 codebooks still own the high-fidelity end.** At KL ≤ 5e-5, nothing here beats the plain K = 32/64 codebook (21.3 KB at 1.8e-5, 22.7 KB at 4.9e-6).
* **EBM init is not competitive.** The GA2M tables alone are 34 KB at KL 2.6e-3, more than every point on the existing front.

Combined new front: distillation up to about 2.5 KB (KL ≈ 2.7e-3), then 5a-ren up to about 18 KB (KL ≈ 6e-5), then the step 2 codebook.

## Method

Code: [`rules_residual.py`](rules_residual.py). The data are the harness's cached 1M fit / 1M eval / 322k tour states per seed. The fit set is split by game into **fit-train (90%, 896k states)** and **fit-val (10%)**. All fitting uses fit-train. Fit-val only chooses the residual GBDT's learning rate. The eval set is used only for scoring.

**Rules.** Each of the teacher's 10,000 root-to-leaf paths is a rule. Its indicator is "this state lands in that leaf" (`Teacher.sets[...]['leaves']`). One pass builds the full 10,000 × 10,000 weighted Gram matrix G[j,k] = Σ p(1−p) [leaf j][leaf k] over fit-train: 4,950 tree-pair bincounts, 55 s, 800 MB. From G, any weighted least-squares fit of the teacher logit on "intercept + a subset of rules" is exact and cheap.

* Ranking (a), `traffic`: Σ p(1−p) over the states reaching the leaf (`harness.leaf_traffic_weight`).
* Ranking (b), `traffic_v2`: traffic × teacher leaf value².
* Ranking (c), `omp`: batch orthogonal matching pursuit. Score each candidate as c_j² / G_jj, where c is the weighted correlation of the current LS residual with indicator j. Add the top max(1, 10% of |S|) candidates, re-solve the full LS on the selected set, and repeat. Reaching 3,000 rules takes 8 s; 6,500 takes 31 s.
* N ∈ {50, 100, 200, 500, 1000, 2000, 3000}, plus {4000, 5000, 6500} for OMP.
* **Linear comb**: weighted LS (weights p(1−p)) of the teacher logit on [kept indicators, intercept].

**5a-ren** follows Ren, Cao, Wei, Sun, *Global Refinement of Random Forest*, CVPR 2015. It uses the same Gram matrix, aggregated over the current leaves.

* Loop: jointly refit all current leaf values plus the intercept by weighted LS (exact solve). Then merge the cheapest 10% of mergeable sibling pairs: pairs where both children of a node are current leaves, so the parent becomes a leaf. The merge cost is g_a·g_b/(g_a+g_b)·(v_a−v_b)², the weighted-LS loss increase with the other leaves held fixed. Repeat.
* Merging removes a split. Merged leaves carry one value, so `forest_codec`'s hash-consing drops the split exactly.
* Checkpoints at m ∈ {8000, 6000, 4000, 3000, 2000, 1500, 1000, 700, 500, 300} remaining leaves. The whole path takes about 8 min per seed.

**Residual GBDT.** LightGBM 4.7.0 with `objective='cross_entropy'`, label = teacher p, `init_score` = linear-comb logit (stored float32 values), `boost_from_average=False`. Other settings:

* `min_data_in_leaf=400`, `lambda_l2=1`, `num_threads=2`, `use_missing=False`, `zero_as_missing=False`.
* `forcedbins_filename` holds every teacher threshold as a bin boundary. Residual splits can then reuse split-table entries. This is also needed for `forest_codec`'s 256-thresholds-per-feature limit: feature 49 alone has 253 teacher thresholds.
* Learning rate ∈ {0.1, 0.3}, picked per (trees, leaves) by fit-val KL. 0.3 won in 816 of 846 cases; 0.1 won only for distillation at 160 trees with ≥ 31 leaves.
* LightGBM writes `objective=cross_entropy`, but the raw score is still a logit with p = sigmoid(raw). The saved text model's objective line is rewritten to `binary sigmoid:1` so that `fc.parse_lgb_model` (and its numerical-split / missing-type-None asserts) accepts it.

**Grids.**

* Plain distillation (`5a-distill`): init = weighted-LS intercept; leaves ∈ {7, 15, 31, 63} × trees ∈ {5, 10, 20, 40, 80, 160}.
* OMP rules + residual: N = 50 with leaves {7, 15} (31 on seed 0 only) × trees {5, 10, 20, 40, 80}; N ∈ {200, 1000, 2000} × leaves {7, 15} × trees {10, 20, 40}.
* Ren + residual: m ∈ {3000, 1500, 700} × leaves {7, 15} × trees {10, 20, 40}.

**Encoding.** The student is one `fc.build_forest` call over [rule trees] + [residual trees], sharing one split table.

* Rule trees are the teacher trees that hold at least one kept rule. Their leaves are the fitted weight for kept leaves and 0.0 otherwise; all-zero subtrees hash-cons away. Teacher trees with no kept rule are left out (they would add exactly 0).
* The linear intercept goes in `Forest.intercept`. `drop_constant_trees=False`.
* Leaves are stored as f32, or as a K ∈ {16, 32, 64, 256} codebook. The codebook comes from `harness.kmeans_codebook` (traffic-weighted, 0 pinned as code 0 when present), then an LS refit of the K values plus intercept over the *combined* rule + residual leaves (`Student.refit`, a generalized `harness.refit_codebook`).
* Metrics come from `harness.evaluate` through a duck-typed teacher view, so the decode-and-verify step is exactly the harness's.

**EBM variant** (`5a-ebm+resid`, seed 0 only, from Lou, Caruana, Gehrke, Hooker, KDD 2013):

* Model: `model_experiments/ebm/ebm_qf_12m.ebm.pkl` (52 mains + 64 pairs), symmetrized as in `ebm_model.py`: (f(x) − f(swap x))/2, so the intercept cancels.
* `encode_ebm` writes an explicit table file. It contains a u16 count and the distinct cut arrays (u8 feature, u16 length, f32 cuts rounded *up* so float32 binning is exact), the term → cut-array ids, and every term's score table as f32 over the regular bins. interpret's missing and unknown bins are dropped because the features never contain NaN.
* The result is 39,814 raw bytes and **34,033 B after LZMA** (474 cuts, 9,319 scores).
* The decoded tables reproduce `EBMPredictor.decision_function` to 2e-7. The decoded tables give the init score, and a residual GBDT (leaves {15, 31} × trees {20, 40, 80}) is fit on top.
* Reported size = EBM LZMA bytes + residual forest LZMA bytes. The forest part is verified exactly as above (`evaluate_plus`).

## Results

The plot shows each method's Pareto front over all its variants (every N, m, budget and K), with mean ± std bands across seeds (`fill_between`). The bands are narrow: seed std is 1–6% of the mean for the 5a methods. The tables print from `python model_compression/rules_residual.py --report`.

### Pareto table

Mean of 3 seeds. Points thinned to ≥ 25% KL steps. Teacher tournament log-loss is 0.56705.

| method | variant | LZMA B | AC est. B | eval KL ± std | p99 abs Δp | max abs Δlogit | tour log-loss Δ |
|---|---|---|---|---|---|---|---|
| existing front | 3 relaxed α=1e-4 K=16 | 9,977 | 9,340 | 3.70e-3 ± 5e-5 | 9.3 pp | 8.4 | +0.00172 |
| existing front | 3 relaxed α=3e-5 K=32 | 13,923 | 12,948 | 6.45e-4 ± 3.5e-4 | 4.1 pp | 4.7 | +0.00008 |
| existing front | 3 relaxed α=1e-5 K=32 | 16,844 | 15,637 | 1.69e-4 ± 5e-6 | 2.6 pp | 2.8 | −0.00011 |
| existing front | 2 K=32 +refit | 21,342 | 19,861 | 1.80e-5 ± 5e-7 | 0.72 pp | 1.0 | +0.00001 |
| distill | L=7 T=20 K=16 | 546 | 605 | 1.20e-2 ± 2e-4 | 19.7 pp | 8.3 | +0.00660 |
| distill | L=7 T=40 K=16 | 899 | 1,014 | 6.44e-3 ± 3e-5 | 14.7 pp | 6.2 | +0.00162 |
| distill | L=7 T=80 K=32 | 1,644 | 1,777 | 3.61e-3 ± 1.7e-4 | 11.5 pp | 6.0 | +0.00122 |
| distill | L=7 T=160 K=16 | 2,574 | 2,671 | 2.76e-3 ± 9e-5 | 9.8 pp | 6.1 | +0.00123 |
| distill | L=7 T=160 K=256 | 4,141 | 4,301 | 1.84e-3 ± 5e-5 | 8.5 pp | 3.5 | +0.00070 |
| distill | L=31 T=160 K=256 | 13,515 | 12,931 | 1.24e-3 ± 4e-6 | 7.0 pp | 3.7 | +0.00078 |
| OMP rules | N=500 K=32 | 4,846 | 4,882 | 3.75e-3 ± 8e-5 | 11.8 pp | 3.7 | +0.00203 |
| OMP rules | N=1000 K=32 | 7,065 | 6,870 | 1.61e-3 ± 6e-6 | 7.8 pp | 3.0 | +0.00036 |
| OMP rules | N=2000 K=32 | 10,656 | 10,025 | 6.22e-4 ± 9e-6 | 4.8 pp | 2.6 | +0.00013 |
| OMP rules | N=3000 K=32 | 13,516 | 12,587 | 3.36e-4 ± 1.1e-5 | 3.6 pp | 2.6 | +0.00003 |
| OMP rules | N=5000 K=64 | 18,590 | 17,376 | 8.13e-5 ± 2e-6 | 1.8 pp | 1.6 | +0.00000 |
| OMP rules | N=6500 K=256 | 23,173 | 22,123 | 2.34e-5 ± 1e-6 | 0.95 pp | 1.0 | +0.00003 |
| OMP rules + resid | N=50, L=7 T=40 K=256 | 3,286 | 3,583 | 4.77e-3 ± 1.5e-4 | 13.7 pp | 2.8 | +0.00215 |
| OMP rules + resid | N=1000, L=7 T=10 K=32 | 7,132 | 6,905 | 1.56e-3 ± 4e-5 | 7.6 pp | 3.1 | +0.00012 |
| OMP rules + resid | N=2000, L=7 T=10 K=32 | 10,790 | 10,116 | 6.16e-4 ± 1.6e-5 | 4.8 pp | 2.6 | −0.00002 |
| **5a-ren** | m=700 K=16 | 2,582 | 2,849 | 5.55e-3 ± 2.4e-4 | 14.5 pp | 3.9 | +0.00050 |
| **5a-ren** | m=1000 K=64 | 3,614 | 3,850 | 2.63e-3 ± 8e-5 | 10.4 pp | 3.1 | −0.00027 |
| **5a-ren** | m=1500 K=32 | 4,366 | 4,484 | 1.66e-3 ± 6e-5 | 7.9 pp | 3.0 | −0.00077 |
| **5a-ren** | m=2000 K=32 | 5,380 | 5,389 | 1.15e-3 ± 4e-5 | 6.6 pp | 2.5 | −0.00060 |
| **5a-ren** | m=3000 K=32 | 7,353 | 7,168 | 6.52e-4 ± 1.9e-5 | 4.9 pp | 1.9 | −0.00036 |
| **5a-ren** | m=4000 K=32 | 9,336 | 8,919 | 4.12e-4 ± 1e-6 | 3.9 pp | 1.8 | −0.00016 |
| **5a-ren** | m=6000 K=32 | 13,340 | 12,478 | 1.84e-4 ± 9e-6 | 2.6 pp | 1.6 | −0.00017 |
| **5a-ren** | m=8000 K=64 | 18,424 | 17,419 | 6.51e-5 ± 1e-6 | 1.6 pp | 1.1 | −0.00002 |
| 5a-ren + resid | m=1500, L=7 T=10 K=32 | 4,517 | 4,613 | 1.58e-3 ± 1.0e-4 | 7.7 pp | 2.7 | −0.00002 |
| 5a-ren + resid | m=3000, L=7 T=10 K=32 | 7,472 | 7,279 | 6.38e-4 ± 2.7e-5 | 4.8 pp | 2.1 | −0.00019 |
| EBM only (seed 0) | f32 tables | 34,055 | — | 2.64e-3 | 9.7 pp | 14.6 | +0.00141 |
| EBM + resid (seed 0) | L=31 T=80 K=32 | 40,210 | — | 1.29e-3 | 6.8 pp | 14.3 | +0.00003 |

Every variant and every metric (tour KL and p99, Brier, AUC, stream sizes, chosen lr, val KL) is in `results_rules_seed{0,1,2}.json`.

## Findings

* **Which ranking works.** OMP is much better than either traffic ranking.
  * Traffic alone picks high-traffic leaves whose values are near the intercept: KL 1e-1 at 50 rules, still 1.1e-2 at 3,000.
  * Traffic × value² is better, but it ignores collinearity between leaves of different trees that cover the same states. It stalls at 2e-3.
  * OMP's residual-correlation score fixes both problems. Its weighted-LS loss on fit-train falls from 2.5e-2 (N = 50) to 1.8e-5 (N = 6,500).
* **Why Ren beats OMP rules at the same leaf budget.** A rule list keeps N leaves plus *every split on their paths*. The other leaves are zeros but still cost tags. Ren keeps whole trees but collapses the least useful *splits*, so it pays for splits and leaves only where the teacher's structure carries signal. Two examples:
  * m = 2000 Ren: 1,908 nodes, 5.4 KB, KL 1.15e-3.
  * N = 1000 OMP rules: about 3,100 nodes, 7.1 KB, KL 1.6e-3.

  Ren's merged leaves also share codebook values well: K = 32 costs almost nothing over f32 in KL.
* **Which N and budget worked.**
  * Rule lists: N between 1,000 and 3,000 with K = 32.
  * Ren: m from 1,000 to 8,000 with K = 32, or K = 64 at the high-fidelity end.
  * Distillation: 7 leaves × 80–160 trees.
  * The residual's best budgets were the smallest (7 leaves × 10 trees). Anything bigger costs bytes without moving KL.
* **The residual GBDT adds nothing to a decent linear comb or Ren model.** Its fit-val KL improves by only 2–5% over 40 trees once the comb is good. The remaining error appears to be scattered and fine-grained: dropped leaves spread over 100 trees. A 400-sample-minimum GBDT with a few splits can't capture it. With tiny combs (N ≤ 200) the residual helps the comb, but the same bytes spent on plain distillation do better. **The rules don't help distillation.**
* **Plain distillation is the honest winner at the very small end.** Its curve is much flatter than the others: it gains little from more trees once it reaches about 2e-3. It also has the worst tail errors at matched KL. For example, at about 2.7e-3 the max |Δlogit| is 6.1 vs 3.1 for Ren m=1000, and p99 |Δp| is 9.8 vs 10.4 pp.
* **Surprise: Ren-pruned models are better on tournament log-loss than the teacher** for m = 1000–4000: −0.0003 to −0.0008, all 3 seeds below the teacher at m = 1500–3000. This is the same effect the README reports for step 3. It looks like regularization, but all seeds share one 693-game holdout, so it is not evidence of a real accuracy gain.
* **The EBM is a poor init for compression.** The tables are 34 KB even after LZMA, the init alone sits at KL 2.6e-3, and max |Δlogit| ≈ 14.6. The residual brings KL to 1.3e-3 for 6 KB more. Quantizing the score tables (e.g. a K = 256 codebook) would roughly quarter the table bytes. That would still leave the EBM above the 5a-ren front, so it was not pursued.

## Caveats

* **Grids were trimmed for time and memory.** The machine was shared, and three of my runs were OOM-killed (two of them during the coordinator's smoke test).
  * The original rules + residual grid (N up to 2,000 × leaves {7, 15, 31} × trees up to 80) was stopped after N = 50. It was replaced by N ∈ {200, 1000, 2000} × leaves {7, 15} × trees {10, 20, 40} with K ∈ {f32, 32, 64}.
  * Those replacement runs re-ran OMP with checkpoints {200, 1000, 2000}. OMP batches end at checkpoints, so their N-rule sets can differ slightly from the main run's. Their duplicate rules-only rows were dropped at merge; the residual rows are built on their own OMP fit.
  * Ren + residual on seed 2 lost m = 700, L = 15, T = 40 at K = 32/64 to an OOM kill. Those two labels are missing from the 3-seed means.
  * The EBM variant ran on seed 0 only.
  * The 3-seed means use only labels present in every seed.
* **Distillation could go a bit further** with lower learning rates and more trees. The lr grid was only {0.1, 0.3}, and 0.3 won almost everywhere. Bytes grow linearly with trees, so this would not change the picture at ≤ 3 KB.
* **The fit set is smaller than the existing front's.** 5a methods fit on 896k states (90% of the harness fit set); steps 2/3 used all 1M. This slightly disadvantages 5a.
* **Correlated states.** As in the README, states within a game are correlated, and fit and eval games may overlap the teacher's training games. All tournament log-loss rows share one fixed 693-game holdout.
* **What is counted.** LZMA bytes are real files. "AC est." is the forest_codec coder estimate (for EBM rows, the EBM's LZMA bytes plus the forest estimate). The decoder code is not counted: tree traversal, the team-swap permutation used by the symmetrized EBM, and LightGBM's sigmoid.
* **Fit-set Gram matrix.** 800 MB per seed, in float64. Ren's exact solves peak at about 3–4 GB at m ≈ 9,000.

## Reproducing

```
# per seed (cached data from harness.prepare_data; ~1 h per seed with the full grid)
python model_compression/rules_residual.py --seed 0                        # rankings, rules, distill, rules+resid
python model_compression/rules_residual.py --seed 0 --out /tmp/ext.json --rankings omp --ns 4000,5000,6500 \
    --resid-ns '' --no-distill --ren-cps 8000,6000,4000,3000,2000,1500,1000,700,500,300 \
    --ren-resid-cps 3000,1500,700 --leaves 7,15 --trees 10,20,40 --resid-codebooks 32,64 [--ebm]
python model_compression/rules_residual.py --merge model_compression/results_rules_seed0.json /tmp/ext.json
python model_compression/rules_residual.py --report    # tables + rules_residual_size_vs_kl.png
```

Files: `rules_residual.py` · `results_rules_seed{0,1,2}.json` · `rules_residual_size_vs_kl.png` · this writeup.

### References

* Ren, Cao, Wei, Sun. *Global Refinement of Random Forest.* CVPR 2015.
* Lou, Caruana, Gehrke, Hooker. *Accurate Intelligible Models with Pairwise Interactions.* KDD 2013.
* Pati, Rezaiifar, Krishnaprasad. *Orthogonal Matching Pursuit.* Asilomar 1993.
* Friedman, Popescu. *Predictive Learning via Rule Ensembles (RuleFit).* Ann. Appl. Stat. 2008.

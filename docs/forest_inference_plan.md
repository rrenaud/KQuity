# Decision-forest inference: background and plan

[Summary](#summary) · [Where we are](#where-we-are) · [Background: how others run tree ensembles fast](#background-how-others-run-tree-ensembles-fast) · [Background: compressing tree ensembles](#background-compressing-tree-ensembles) · [GPU: does it pay here?](#gpu-does-it-pay-here) · [Plan](#plan) · [Open questions](#open-questions) · [References](#references)

## Summary

The preferred win-probability model (`current_preferred_model.mdl`, 100 trees × 100 leaves, 52 features, 9,900 splits) has been worked on along two lines. Both live on unmerged branches made by Claude Code web sessions on 2026-12-15:

- **Faster inference.** We compiled the trees to Rust and wrote branchless engines. The output is bit-identical to LightGBM and runs 3.5–5.4x faster on CPU.
- **Smaller models.** We re-encoded and quantized the trees. The file is 12.5x smaller at zero loss and 50x smaller at KL ≈ 5e-6.

Nothing has been done on GPU yet. This page collects the background research and lays out a plan:

1. Review and merge the two branches.
2. Wire the fast engines into `kq`.
3. Measure GPU inference against the best CPU engine on the workloads where batches are large.
4. Continue compression with structural merging.

## Where we are

### A. Compiled, bit-exact inference (Rust)

- Branch `claude/youthful-brown-xvg2x3` (commits `6941502` and `f4659f3`). Writeup on that branch: `docs/tree_inference.md`.
- Session: https://claude.ai/code/session_01CTSFsLh1WdkgBa7X3v7SoQ
- `kq-rs/forest` contains:
  - a LightGBM text-model parser;
  - several engines: a reference interpreter, f32 "wide" nodes, 4-byte quantized nodes that fit in L1, tree-major traversal, branchless 8-row lockstep, and AVX-512;
  - a code generator that orders branches hot-first using the training counts stored in the `.mdl`.

  `kq-rs/forest-compiled` compiles the preferred model at build time. It also holds parity tests against the LightGBM C API, which cover real states and adversarial threshold-edge rows.
- Results on a 4-core Xeon with a single thread:

  | engine | speed vs LightGBM |
  |---|---|
  | compiled tree-major | 5.3x |
  | lockstep (loads any `.mdl`) | 3.5–3.9x |
  | AVX-512 gathers | 2.5x |
  | hybrid (compile the top D levels, table-walk the rest) | 1.4–4.0x, beaten at every D |

- What we learned: **branch misprediction is the bottleneck, not memory**. The whole quantized forest fits in L1d, so node layout changes throughput by at most ~5%.
- Not done: nothing in `kq` calls these engines yet. A wasm package is also not done, although the crate already builds for `wasm32`.

### B. Compression: size against KL to the teacher (Python)

- Branch `claude/kind-euler-m7p7lw` (commit `f20613c`). Writeup on that branch: `model_compression/README.md`.
- Session: https://claude.ai/code/session_01CTSFsHNEp7HtMvpphVGXty
- Step 1 is a lossless DAG and split-table codec. It takes the 1.14 MB text file to 91 KB with exact output, or to 53 KB with f32 leaves.
- Step 2 is a shared leaf codebook with refit. At K=64 the model is 22.7 KB, KL 4.9e-6, p99 |Δp| 0.36 pp.
- Step 3 is an L1 leaf refit. It only helps at the lossy end (10–18 KB). It does not converge and fails on seed 2.
- Tree structure is now about two thirds of the bytes, so further gains need structural merging (step 4).
- Waiting on the user: what "linear compression of best paths" means. Is it a rule list of the highest-traffic paths, or a linear model over path indicators?

## Background: how others run tree ensembles fast

Model facts from session A, used below:

- traffic-weighted mean depth ≈ 9;
- deepest leaf per tree ≈ 13.9 on average;
- at most 253 distinct thresholds per feature;
- 381 distinct (feature, threshold) pairs across the whole forest.

**Compile to code.** Treelite and its successor TL2cgen emit C source for an ensemble. lleaves compiles LightGBM models through LLVM. Both get their speed the same way session A did: each split gets its own branch and its own predictor state. Session A's codegen is this idea, plus hot/cold ordering and tree-major blocking. These tools are a useful outside baseline for the 5.3x number. We should benchmark lleaves on the same 467k states before claiming we are ahead of the state of the art.

**Bit-vector / feature-major traversal (QuickScorer family).** QuickScorer (Lucchese et al., SIGIR 2015) inverts the loop. It goes over features, not trees. For each feature it finds the "false" nodes, meaning splits whose test fails, using sorted thresholds. Each false node ANDs a precomputed bitmask into its tree's leaf bitvector, and the exit leaf is the lowest set bit. The work is branch-light and cache-friendly. Follow-ups vectorized it with SIMD (V-QuickScorer) and blocked it for larger ensembles (RapidScorer, KDD 2018). It fits our model well: with ≤100 leaves per tree, a tree's leaf bitvector is two u64 words, and only 381 thresholds exist in total. **This is the most promising CPU engine we haven't tried.**

**Branchless lockstep / predicated traversal.** Several rows step through a tree together, choosing the child with a select instead of a branch. Session A's best runtime engine works this way. Its waste is walking to max depth (13.9 levels against a mean of 9). Early exit recovers only 3%.

**Oblivious trees (CatBoost).** Every node at a given level tests the same (feature, threshold). The leaf index is then just the d comparison bits, with no gathers and no data-dependent control flow. This is the most SIMD- and GPU-friendly layout there is. It needs retraining, though, and we don't yet know the accuracy cost against 100×100 LightGBM on QF data.

**Trees as tensor ops (Hummingbird).** Microsoft's Hummingbird compiles tree ensembles into PyTorch/ONNX tensor programs with three strategies:

- GEMM: each tree becomes two matrix multiplies plus comparisons;
- TreeTraversal: a gather-based walk;
- PerfectTreeTraversal: the tree is padded to full depth.

It runs on GPU for free, but it computes in f32 and won't be bit-exact. GEMM does work proportional to the number of nodes, not to depth.

**GPU forest libraries (RAPIDS cuML FIL).** FIL loads XGBoost and LightGBM models through Treelite and runs batched inference on NVIDIA GPUs. It offers several node layouts (dense, sparse, depth-first and breadth-first variants). It is the obvious off-the-shelf GPU baseline. It uses f32 thresholds and leaves by default, so we would need to check how close it gets to bit-exact.

**LightGBM's own GPU support.** It speeds up *training* (`device_type=gpu` or `cuda`). Prediction runs on CPU, so it gives us no inference baseline.

## Background: compressing tree ensembles

These are the papers the compression harness builds on. Full citations are in `model_compression/README.md` on branch B.

- **Entropy-coding the forest** (Painsky & Rosset 2016). Step 1's split table plus column streams is a simple version of this. Session B estimates that a real context-model arithmetic coder would save another 6–10% over LZMA.
- **L1-based pruning / global refinement** (Joly et al. 2012; Ren et al., CVPR 2015). This is step 3. Our results say it helps only at the lossy end.
- **Decision Jungles** (Shotton et al., NIPS 2013). DAGs that merge nodes during training. Step 4 adapts this after training: greedily merge subtree pairs by the smallest p(1−p)-weighted KL increase, then refit the leaves.
- **Distillation into a smaller GBDT.** This is the baseline that any structural compression must beat: train a small LightGBM directly on the teacher's logits.
- **Bonsai / tiny-RAM trees** (Kumar et al., ICML 2017). Relevant if the goal shifts from bytes on disk to running on a microcontroller or inside a browser.

Compression and speed connect in a specific way. The 4-byte quantized nodes already fit L1, and branches, not memory, are the bottleneck. So compression does not buy CPU speed at this model size. It matters for:

- wasm and download size in the viewers;
- fitting the model into GPU shared memory (see below);
- much larger forests, if we ever scale to thousands of trees.

## GPU: does it pay here?

**The model fits in on-chip memory.** The Quant4 nodes take 39 KB and the f64 leaves 78 KB, 117 KB in total. That is more than the 48 KB of shared memory a block gets by default, and also more than the 99 KB a block can opt into on Ada (RTX 4090). So it fits only after a little compression:

- f32 leaves give 39 + 39 = 78 KB, which fits. The output is no longer bit-exact, though KL ≈ 1e-18 per session B.
- A K=256 leaf codebook replaces the 78 KB of leaves with u8 indices plus a 2 KB table. Everything fits easily, and the codebook values can stay f64.
- Otherwise the leaves stay in L2 (72 MB on the 4090), which is also fine.

Compression is the direct enabler for a shared-memory GPU kernel.

**One thread per row is a natural GPU fit.** Thread i walks all 100 trees for row i and adds f64 leaves in tree order. That makes it **bit-exact by construction**: there is no cross-thread reduction, and FP64 adds are exact IEEE operations even at the 4090's low FP64 rate (1/64 of FP32). Divergence costs as much as lockstep's max-depth waste. Lockstep shows that waste is tolerable: it still ran 3.5x on CPU.

**Batch size is the whole question.**

| workload | rows per call | GPU worth it? |
|---|---|---|
| `kq export` | ~78 states per game, plus counterfactual rows | Only if batched across games. Per-game calls are launch-bound (~5–10 µs per launch against 61 µs for compiled CPU code per game). |
| `kq eval`, the kq metric | the whole dataset, several passes | Yes, a likely win. |
| scoring every state of the unfiltered set | tens of millions | Yes, the main target. |
| training | n/a (LightGBM GPU training) | Separate question, out of scope. |
| interactive viewer | 1–100 | No. Use wasm. |

**Rough ceiling.** Compiled CPU code reaches 197 ns/row on 4 threads, about 5M rows/s. Even a naive one-thread-per-row kernel on the 4090 should exceed 100M rows/s if it is bound by node fetches from shared memory. So GPU only matters once a job is about 10M rows or more. Then it turns minutes into seconds. Below that, PCIe transfer and launch overhead dominate. The input is 52 × f32 = 208 B per row, about 2 GB for 10M rows.

## Plan

Ordered by value per unit of effort. Each step starts with a short, high-contrast measurement that can kill it early.

1. **Review and merge A and B.** There is a review brief covering bit-exactness edge cases (kZeroThreshold, f32 threshold pre-rounding, the u8 bin limit, missing-type rejection, f64 sum order under rayon) and the evaluation methodology of the compression harness (overlap with the teacher's training games, seed noise in the tournament log-loss deltas).
2. **Wire the engines into `kq`.** Add `kq predict/eval/export --engine {lightgbm,lockstep,compiled}`. Use compiled when `forest_compiled::matches`, otherwise lockstep. Keep `pytest kq-rs/parity_test.py` green.
3. **Outside baselines on CPU (about an hour).** Run lleaves and TL2cgen on the same 467k states. If either beats 772 ns/row, find out why.
4. **QuickScorer engine.** Write a feature-major bitvector engine in `kq-rs/forest`, held to the same parity test. Expected to rival compiled code without codegen, as a model-agnostic engine.
5. **GPU, measured cheaply first.**
   1. Run cuML FIL and Hummingbird (GEMM and tree-traversal) on the 4090 over 10M states. Record throughput, end-to-end time including transfer, and max |Δraw| against LightGBM. This shows the ceiling before we write any kernel.
   2. If the ceiling is worth having: write a bit-exact one-thread-per-row CUDA or Triton kernel. Quant4 nodes and a K=256 leaf codebook (or f32 leaves) go in shared memory, with f64 accumulation. Then extend the same parity test to the GPU engine.
   3. Wire it in as `--engine gpu` for `eval` and bulk scoring only. Run it through gpuq, with a smoke test at small `--limit` first.
6. **Oblivious-tree retrain experiment.** Train a CatBoost (or LightGBM with constrained depth) model on QF 200k and compare log-loss and the kq metric against the preferred model. If the accuracy cost is under the seed noise, an oblivious forest becomes the fastest option on CPU SIMD, GPU and wasm alike.
7. **Compression step 4 (node merging)**, plus the distillation baseline. Answer the open "best paths" question first.
8. **Wasm package** of `forest` (lockstep engine) for the viewers, possibly loading a step-2-compressed model to cut download size.

## Open questions

- How large are our biggest real inference jobs? If nothing scores more than about 10M rows in one go, GPU work (step 5) can wait behind steps 2–4.
- Do we need bit-exactness on GPU, or is KL ≤ 1e-12 good enough for bulk scoring? Relaxing it opens up f32 leaves, FIL and Hummingbird with no custom kernel.
- Does the 5x CPU result hold on prune's CPU? The numbers so far come from a 4-core cloud VM with AVX-512.
- Step 4 versus the "best paths" idea: which did the user mean? Session B is waiting on this.

## References

- Lucchese, Nardini, Orlando, Perego, Tonellotto, Venturini. *QuickScorer: a Fast Algorithm to Rank Documents with Additive Ensembles of Regression Trees.* SIGIR 2015.
- Ye, Zhou, Wang et al. *RapidScorer: Fast Tree Ensemble Evaluation by Maximizing Compactness in Data Level Parallelization.* KDD 2018.
- Nakandala et al. *A Tensor Compiler for Unified Machine Learning Prediction Serving* (Hummingbird). OSDI 2020.
- RAPIDS cuML Forest Inference Library (FIL); Treelite / TL2cgen; lleaves (LLVM compiler for LightGBM).
- Prokhorenkova et al. *CatBoost: unbiased boosting with categorical features.* NeurIPS 2018 (oblivious trees).
- Shotton et al. *Decision Jungles.* NIPS 2013. Painsky & Rosset. *Compressing Random Forests.* ICDM 2016. Joly et al. *L1-based compression of random forest models.* ESANN 2012. Ren et al. *Global Refinement of Random Forest.* CVPR 2015. Kumar et al. *Resource-efficient ML in 2 KB RAM.* ICML 2017.

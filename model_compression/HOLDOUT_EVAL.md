# Ren-pruned students vs the teacher on clean holdouts

[Summary](#summary) · [Setup](#setup) · [Main table](#main-table) · [Resolution of each holdout](#resolution-of-each-holdout) · [Per-holdout tables](#per-holdout-tables) · [Conclusion](#conclusion) · [Reproduce](#reproduce)

## Summary

* On 50,485 post-cutoff quality-filtered games that the teacher never saw, every Ren student up to m=6000 (14–16 KB) is **measurably worse** than the teacher on log-loss, Brier and AUC. The 95% CIs exclude 0.
* The outcome cost tracks KL: Δ log-loss ≈ 0.6–0.8 × KL(teacher‖student). It runs from +0.0013 at 4.4 KB to +0.00009 at 14.3 KB.
* Only **m=8000 K=64 (18.4 KB, KL 6.5e-5)** cannot be told apart from the teacher on any holdout: Δ log-loss +0.00002 [−0.00001, +0.00004].
* The "better than teacher" effect seen on the 693 old tournament games (e.g. −0.00077 log-loss at m=1500) is **not real**. It is inside that holdout's CI (±0.0014), and on the large post-cutoff holdout the same model is +0.0013 worse with a CI that excludes 0.

## Setup

**Teacher.** `current_preferred_model.mdl` (100 trees × 100 leaves). It was trained on essentially all games of the old quality-filtered set, built from the 2026-02-20 export. The newest game id in that export is **1,718,882** (2026-01-15).

**Students.** Step 5a-ren (Ren et al., CVPR 2015: global weighted-LS refit plus sibling-merge pruning), then a K-entry k-means + LS-refit leaf codebook. They were rebuilt on the seed-0 harness data through `rules_residual`'s own code path (`Sets`, `leaf_gram`, `ren_path`, `Student`). The Ren path depends on the checkpoint list, so the run uses the original lists: `6000,4000,3000,2000,1500` and `8000`.

Each student is saved as a `forest_codec` blob, `ren_models/ren_m{m}_K{K}.kqf`. A sidecar `_leafvals.npz` holds its per-teacher-leaf values for fast scoring. All 7 rebuilds reproduce `results_rules_seed0.json` exactly:

* The decoded `.kqf`, predicted on the full 1M-state harness eval set, gives the same KL.
* The byte sizes are identical, except m=6000 K=256, which is 1 byte smaller with KL equal to 1e-13. See `ren_models/build_report.json`.

On every holdout, students are scored by summing their stored leaf values over the teacher's leaf ids. That gather is checked against the decoded bytes (`FlatForest.predict_raw`):

* on every tournament row;
* on every 80th row of the QF holdout (197k rows);
* for all 7 students.

The max |Δlogit| is 0.

**Holdouts.** All three are clean because the teacher never trained on them:

| Holdout | Definition | Games | States (orig / sym-aug) |
|---|---|---:|---:|
| (a) post-cutoff QF | QF games (current `all_games.kqg`, rebuilt 2026-12-09) with id > 1,718,882, minus the 1,137 post-cutoff games in the seed-0 fit set (the Ren refits saw them) and minus every late-tournament game id (1,207 + 140 overlaps). 2,320 excluded in all. Frozen list: `holdout_post_teacher_game_ids.txt` | 50,485 | 7,896,544 / 15,793,088 |
| (b) late_tournament_games | Teacher's original holdout (ids ≤ cutoff, but excluded from its training) | 693 | 161,203 / 322,406 |
| (c) tournament 2026 | `late_tournament_games_2026/encoded/wide_gt7teams_last10.kqg`; all ids > cutoff | 1,238 | 246,178 / 492,356 |

The (a) games are newer than anything in the teacher's export. The seed-0 *eval* games (1,115 post-cutoff) stay in (a), because nothing was fit or selected on them.

All states with rel_ts > 5 s are used, as in training, with no subsampling. "Sym-aug" means both perspectives (`swap_teams`), exactly as in the harness, and it is the primary view. The non-augmented ("orig") results are in `results_holdout_eval.json`. They tell the same story; see the [compact orig table](#orig-perspective-only).

**Metrics.** Log-loss, Brier, AUC (exact and tie-aware), accuracy at 0.5, and ECE with 10 equal-width bins, plus KL(teacher‖student) averaged over states.

Paired differences (student − teacher) come from a **game-level paired bootstrap**: 1,000 resamples of games with replacement, seed 0, and the same resample for teacher and student. The tables give the full-data point estimate and the 2.5/97.5% bootstrap quantiles.

For log-loss and Brier the bootstrap uses all states. For AUC on (a), each resample is evaluated on a fixed random subsample of 2M of the 15.8M states, with game-level weights. The AUC point estimates use all states. The tournament holdouts use all states for everything.

**Bold** marks a CI that excludes 0.

## Main table

Sym-aug states; Δ log-loss is student − teacher (positive = student worse).

| Model | Bytes | post-cutoff QF: KL / Δ log-loss [95% CI] | late_tournament (old): KL / Δ log-loss [95% CI] | tournament 2026: KL / Δ log-loss [95% CI] |
|---|---:|---|---|---|
| ren_m1500_K32 | 4,366 | **1.7e-03 / +0.00130 [+0.00112, +0.00148]** | 1.6e-03 / -0.00049 [-0.00193, +0.00091] | **1.6e-03 / +0.00137 [+0.00029, +0.00230]** |
| ren_m2000_K32 | 5,420 | **1.1e-03 / +0.00076 [+0.00062, +0.00090]** | 1.0e-03 / -0.00042 [-0.00158, +0.00071] | 1.1e-03 / +0.00074 [-0.00009, +0.00153] |
| ren_m3000_K32 | 7,392 | **6.4e-04 / +0.00042 [+0.00032, +0.00051]** | 5.8e-04 / -0.00001 [-0.00074, +0.00069] | 6.2e-04 / +0.00043 [-0.00009, +0.00093] |
| ren_m4000_K64 | 9,971 | **3.6e-04 / +0.00022 [+0.00015, +0.00029]** | 3.3e-04 / -0.00023 [-0.00078, +0.00027] | 3.4e-04 / +0.00025 [-0.00015, +0.00061] |
| ren_m6000_K64 | 14,315 | **1.5e-04 / +0.00009 [+0.00005, +0.00013]** | 1.3e-04 / -0.00003 [-0.00037, +0.00029] | 1.3e-04 / -0.00000 [-0.00026, +0.00023] |
| ren_m6000_K256 | 16,455 | **1.4e-04 / +0.00009 [+0.00005, +0.00013]** | 1.2e-04 / -0.00005 [-0.00036, +0.00024] | 1.3e-04 / +0.00010 [-0.00015, +0.00031] |
| ren_m8000_K64 | 18,377 | 6.5e-05 / +0.00002 [-0.00001, +0.00004] | 5.8e-05 / +0.00002 [-0.00016, +0.00021] | 6.0e-05 / +0.00007 [-0.00006, +0.00019] |

The teacher's own log-loss is 0.57321 on (a), 0.56705 on (b) and 0.55980 on (c).

## Resolution of each holdout

| Holdout | Games | States (sym-aug) | Teacher log-loss 95% CI width | Δ log-loss CI width (m=1500 … m=8000) | Δ AUC CI width (m=1500 … m=8000) |
|---|---:|---:|---:|---|---|
| post-cutoff QF | 50,485 | 15,793,088 | 0.0058 | 0.00036 … 0.00005 | 0.00043 … 0.00006 |
| late_tournament (old) | 693 | 322,406 | 0.0505 | 0.00284 … 0.00037 | 0.00262 … 0.00035 |
| tournament 2026 | 1,238 | 492,356 | 0.0366 | 0.00201 … 0.00025 | 0.00219 … 0.00026 |

The paired Δ CI is much narrower than the CI of the teacher's absolute log-loss, because per-game noise cancels in the difference. Its width scales roughly with √KL, since a closer student is more correlated with the teacher. Approximate resolution of Δ log-loss (± half-width):

* **Post-cutoff QF:** ±0.00018 at KL 1.7e-3, and ±0.00002–0.00004 near the teacher. That is about 8× better than the old 693-game holdout.
* **Old tournament holdout (693 games):** ±0.0014 at KL 1.7e-3 and ±0.0002 at KL 6e-5. It cannot resolve differences below ~0.0003 even for the closest student, which matches what we suspected.
* **Tournament 2026 (1,238 games):** about 1.4× better than the old tournament holdout.

## Per-holdout tables

### (a) Post-cutoff QF (50,485 games)

| Model | Bytes | KL(T‖S) | Log-loss | Δ log-loss [95% CI] | Δ Brier [95% CI] | AUC | Δ AUC [95% CI] | Acc | ECE₁₀ |
|---|---:|---:|---:|---|---|---:|---|---:|---:|
| teacher | 1,143,963 | — | 0.57321 | — | — | 0.76379 | — | 0.6872 | 0.0039 |
| ren_m1500_K32 | 4,366 | 1.68e-03 | 0.57451 | **+0.00130 [+0.00112, +0.00148]** | **+0.00048 [+0.00040, +0.00055]** | 0.76261 | **-0.00119 [-0.00143, -0.00100]** | 0.6863 | 0.0040 |
| ren_m2000_K32 | 5,420 | 1.10e-03 | 0.57397 | **+0.00076 [+0.00062, +0.00090]** | **+0.00028 [+0.00022, +0.00033]** | 0.76310 | **-0.00069 [-0.00091, -0.00057]** | 0.6865 | 0.0042 |
| ren_m3000_K32 | 7,392 | 6.38e-04 | 0.57362 | **+0.00042 [+0.00032, +0.00051]** | **+0.00016 [+0.00012, +0.00019]** | 0.76340 | **-0.00039 [-0.00054, -0.00030]** | 0.6868 | 0.0045 |
| ren_m4000_K64 | 9,971 | 3.56e-04 | 0.57343 | **+0.00022 [+0.00015, +0.00029]** | **+0.00008 [+0.00005, +0.00011]** | 0.76358 | **-0.00021 [-0.00030, -0.00013]** | 0.6870 | 0.0041 |
| ren_m6000_K64 | 14,315 | 1.47e-04 | 0.57330 | **+0.00009 [+0.00005, +0.00013]** | **+0.00004 [+0.00002, +0.00005]** | 0.76370 | **-0.00009 [-0.00013, -0.00003]** | 0.6871 | 0.0040 |
| ren_m6000_K256 | 16,455 | 1.39e-04 | 0.57330 | **+0.00009 [+0.00005, +0.00013]** | **+0.00003 [+0.00002, +0.00005]** | 0.76371 | **-0.00009 [-0.00012, -0.00003]** | 0.6871 | 0.0040 |
| ren_m8000_K64 | 18,377 | 6.48e-05 | 0.57322 | +0.00002 [-0.00001, +0.00004] | +0.00000 [-0.00001, +0.00001] | 0.76378 | -0.00001 [-0.00003, +0.00003] | 0.6871 | 0.0041 |

### (b) late_tournament_games (693 games)

| Model | Bytes | KL(T‖S) | Log-loss | Δ log-loss [95% CI] | Δ Brier [95% CI] | AUC | Δ AUC [95% CI] | Acc | ECE₁₀ |
|---|---:|---:|---:|---|---|---:|---|---:|---:|
| teacher | 1,143,963 | — | 0.56705 | — | — | 0.76888 | — | 0.6901 | 0.0101 |
| ren_m1500_K32 | 4,366 | 1.56e-03 | 0.56656 | -0.00049 [-0.00193, +0.00091] | -0.00019 [-0.00074, +0.00036] | 0.76920 | +0.00032 [-0.00097, +0.00165] | 0.6904 | 0.0105 |
| ren_m2000_K32 | 5,420 | 1.01e-03 | 0.56663 | -0.00042 [-0.00158, +0.00071] | -0.00017 [-0.00064, +0.00025] | 0.76924 | +0.00036 [-0.00063, +0.00145] | 0.6904 | 0.0095 |
| ren_m3000_K32 | 7,392 | 5.80e-04 | 0.56704 | -0.00001 [-0.00074, +0.00069] | -0.00002 [-0.00030, +0.00026] | 0.76899 | +0.00011 [-0.00056, +0.00078] | 0.6902 | 0.0100 |
| ren_m4000_K64 | 9,971 | 3.25e-04 | 0.56682 | -0.00023 [-0.00078, +0.00027] | -0.00011 [-0.00032, +0.00007] | 0.76915 | +0.00028 [-0.00018, +0.00077] | 0.6905 | 0.0095 |
| ren_m6000_K64 | 14,315 | 1.30e-04 | 0.56702 | -0.00003 [-0.00037, +0.00029] | -0.00002 [-0.00015, +0.00010] | 0.76895 | +0.00007 [-0.00021, +0.00037] | 0.6902 | 0.0099 |
| ren_m6000_K256 | 16,455 | 1.21e-04 | 0.56701 | -0.00005 [-0.00036, +0.00024] | -0.00003 [-0.00015, +0.00007] | 0.76899 | +0.00012 [-0.00014, +0.00040] | 0.6904 | 0.0096 |
| ren_m8000_K64 | 18,377 | 5.75e-05 | 0.56707 | +0.00002 [-0.00016, +0.00021] | +0.00000 [-0.00007, +0.00007] | 0.76891 | +0.00003 [-0.00015, +0.00020] | 0.6902 | 0.0099 |

### (c) Tournament 2026, wide_gt7teams_last10 (1,238 games)

| Model | Bytes | KL(T‖S) | Log-loss | Δ log-loss [95% CI] | Δ Brier [95% CI] | AUC | Δ AUC [95% CI] | Acc | ECE₁₀ |
|---|---:|---:|---:|---|---|---:|---|---:|---:|
| teacher | 1,143,963 | — | 0.55980 | — | — | 0.77577 | — | 0.6946 | 0.0077 |
| ren_m1500_K32 | 4,366 | 1.64e-03 | 0.56117 | **+0.00137 [+0.00029, +0.00230]** | **+0.00049 [+0.00007, +0.00088]** | 0.77451 | **-0.00127 [-0.00235, -0.00016]** | 0.6925 | 0.0090 |
| ren_m2000_K32 | 5,420 | 1.09e-03 | 0.56054 | +0.00074 [-0.00009, +0.00153] | +0.00024 [-0.00012, +0.00054] | 0.77519 | -0.00058 [-0.00142, +0.00031] | 0.6932 | 0.0085 |
| ren_m3000_K32 | 7,392 | 6.17e-04 | 0.56022 | +0.00043 [-0.00009, +0.00093] | +0.00014 [-0.00008, +0.00035] | 0.77544 | -0.00033 [-0.00087, +0.00022] | 0.6938 | 0.0088 |
| ren_m4000_K64 | 9,971 | 3.36e-04 | 0.56005 | +0.00025 [-0.00015, +0.00061] | +0.00008 [-0.00008, +0.00023] | 0.77557 | -0.00021 [-0.00061, +0.00022] | 0.6943 | 0.0081 |
| ren_m6000_K64 | 14,315 | 1.34e-04 | 0.55980 | -0.00000 [-0.00026, +0.00023] | -0.00000 [-0.00010, +0.00009] | 0.77575 | -0.00002 [-0.00026, +0.00023] | 0.6942 | 0.0082 |
| ren_m6000_K256 | 16,455 | 1.26e-04 | 0.55989 | +0.00010 [-0.00015, +0.00031] | +0.00004 [-0.00006, +0.00012] | 0.77566 | -0.00012 [-0.00034, +0.00012] | 0.6941 | 0.0083 |
| ren_m8000_K64 | 18,377 | 5.95e-05 | 0.55987 | +0.00007 [-0.00006, +0.00019] | +0.00003 [-0.00003, +0.00008] | 0.77571 | -0.00006 [-0.00020, +0.00007] | 0.6944 | 0.0081 |

### Orig perspective only

Δ log-loss on non-augmented states only:

| Model | Bytes | post-cutoff QF: KL / Δ log-loss [95% CI] | late_tournament (old): KL / Δ log-loss [95% CI] | tournament 2026: KL / Δ log-loss [95% CI] |
|---|---:|---|---|---|
| ren_m1500_K32 | 4,366 | **1.7e-03 / +0.00136 [+0.00114, +0.00157]** | 1.5e-03 / +0.00023 [-0.00148, +0.00180] | **1.6e-03 / +0.00127 [+0.00003, +0.00240]** |
| ren_m2000_K32 | 5,420 | **1.1e-03 / +0.00078 [+0.00061, +0.00094]** | 1.0e-03 / +0.00028 [-0.00103, +0.00160] | 1.1e-03 / +0.00053 [-0.00044, +0.00143] |
| ren_m3000_K32 | 7,392 | **6.4e-04 / +0.00045 [+0.00032, +0.00057]** | 5.8e-04 / +0.00063 [-0.00030, +0.00155] | 6.1e-04 / +0.00034 [-0.00032, +0.00100] |
| ren_m4000_K64 | 9,971 | **3.6e-04 / +0.00024 [+0.00016, +0.00032]** | 3.2e-04 / -0.00005 [-0.00068, +0.00056] | 3.4e-04 / +0.00019 [-0.00030, +0.00066] |
| ren_m6000_K64 | 14,315 | **1.5e-04 / +0.00008 [+0.00003, +0.00013]** | 1.3e-04 / +0.00002 [-0.00037, +0.00039] | 1.4e-04 / -0.00008 [-0.00040, +0.00022] |
| ren_m6000_K256 | 16,455 | **1.4e-04 / +0.00008 [+0.00003, +0.00013]** | 1.2e-04 / -0.00008 [-0.00043, +0.00028] | 1.3e-04 / +0.00003 [-0.00026, +0.00034] |
| ren_m8000_K64 | 18,377 | 6.5e-05 / -0.00000 [-0.00003, +0.00003] | 5.7e-05 / -0.00003 [-0.00027, +0.00022] | 6.0e-05 / -0.00003 [-0.00022, +0.00017] |

## Conclusion

* **Ren pruning has a real outcome cost at every size we tested up to 16 KB.** On the post-cutoff holdout, log-loss, Brier and AUC are all significantly worse than the teacher for m ≤ 6000. The sizes span 4.4 KB (Δ log-loss +0.0013, ΔAUC −0.0012) to 14.3–16.5 KB (Δ log-loss +0.00009, ΔAUC −0.00009). The loss is monotone in KL, at about 0.6–0.8 × KL.
* **It becomes statistically indistinguishable from the teacher at m=8000 K=64 (18.4 KB, KL ≈ 6.5e-5).** There, Δ log-loss is +0.00002 [−0.00001, +0.00004] on (a), and both tournament holdouts also include 0. At that size the effect is under ~0.00004 log-loss and ~0.00003 AUC.
* **On the tournament holdouts alone, everything from m=2000 (5.4 KB) up is "indistinguishable".** That only reflects their lack of resolution, not equivalence: (b) and (c) cannot see effects below about ±0.0005–0.0010 at those KLs. The 2026 tournament set does show m=1500 as significantly worse (+0.0014), in line with (a).
* **The "better than teacher" effect is not real.** On (b), m=1500–4000 have negative Δ log-loss (−0.0002 to −0.0005), but every CI includes 0. With the orig perspective only, the m=1500 sign flips to +0.0002. On the 73× larger post-cutoff holdout, the same models are significantly *worse*, and no student on any holdout has a CI entirely below 0. The earlier negative tour Δs were noise on 693 games.
* **Calibration:** ECE is essentially unchanged by pruning on (a): 0.0039 for the teacher vs 0.0040–0.0045 for the students on sym-aug. The cost is in ranking and sharpness, not in calibration.

## Reproduce

```
python model_compression/holdout_eval.py build     # ~4 min; writes ren_models/*.kqf, *_leafvals.npz, build_report.json
python model_compression/holdout_eval.py holdout   # ~6 min, peak RSS 2.4 GB; writes holdout_post_teacher_game_ids.txt + cached logits
python model_compression/holdout_eval.py analyze   # ~20 min (AUC bootstrap dominates); writes results_holdout_eval.json
```

The cached per-state logits are written to the harness cache dir (`KQ_COMPRESSION_CACHE`, default the session scratchpad) as `holdout_{post_qf,tour_old,tour_2026}.npz`.

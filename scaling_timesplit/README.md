# Time-split data scaling: CatBoost-54 vs LightGBM-52/54 on future games

[Summary](#summary) · [Setup](#setup) · [Scaling table](#scaling-table) · [Scaling plot](#scaling-plot) · [CatBoost vs LightGBM](#catboost-vs-lightgbm) · [Berry-difficulty features](#berry-difficulty-features) · [Preferred model vs retrained teacher](#preferred-model-vs-retrained-teacher) · [Data scaling vs pruning cost](#data-scaling-vs-pruning-cost) · [All paired differences](#all-paired-differences) · [Brier, AUC, ECE](#brier-auc-ece) · [Caveats](#caveats) · [Reproduce](#reproduce)

## Summary

All numbers are log-loss on sym-augmented states, using every state of 24,032 held-out QF games that start on or after 2026-07-01 ("all"), and of the 4,878 tournament games among them ("tour"). Δ is always row − reference. A negative Δ means the row model is better. CIs are 95% CIs from a game-level paired bootstrap.

* **CatBoost-54 is the best model at every training size.** With the full pool (240.5K games) it beats the retrained teacher (LightGBM-52, full pool) by **−0.00235 [−0.00304, −0.00171]** (all) and **−0.00204 [−0.00339, −0.00076]** (tour). It also beats LightGBM-54 trained on the same data by −0.0013 (all) and −0.0009 (tour). CatBoost-54 trained on only **30K** games already beats the full-pool teacher on all (−0.00062 [−0.00121, −0.00004]).
* **Most of LightGBM's deficit at small sizes comes from the teacher recipe, not from too little data.** The teacher recipe's fixed 50-leaf/50-tree capacity at 10K–30K is badly undertrained: test log-loss barely moves from 10K to 30K, and ECE is 0.015 at 30K. The recipe then jumps when capacity switches to 100/100 at 100K. An early-stopped LightGBM-54 control (lr 0.1, 127 leaves picked on validation) closes about half of the 30K gap. CatBoost still beats that control by −0.0037 / −0.0022 / −0.0014 / −0.0009 at 10K / 30K / 100K / full (all). At full size on tournament games the control is within noise of CatBoost: −0.00040 [−0.00094, +0.00013].
* **The berry-difficulty features help LightGBM by about 0.001 log-loss at every size.** LightGBM-54 − LightGBM-52 is −0.00102 / −0.00112 / −0.00084 / −0.00103 at 10K / 30K / 100K / full on all, and every CI excludes 0. On tour the effect has the same sign and similar size (−0.0006 to −0.0011), but all four CIs touch or cross 0.
* **Above ~100K games, more data buys little.** From 100K to the full 240K pool, log-loss improves by 0.00042 (LightGBM-52, CI [+0.00029, +0.00056] for 100K − full), 0.00061 (LightGBM-54) and 0.00051 (CatBoost-54). That gain is about the same as the cost of pruning the teacher to 7.4 KB (Ren m3000, +0.00045 on the same games). The current preferred model, trained on data through 2026-01-15 (3.5 months less than the retrained teacher), is indistinguishable from it on log-loss: **+0.00010 [−0.00007, +0.00029]** (all), +0.00012 [−0.00023, +0.00044] (tour). Its AUC is slightly lower: −0.0005, and that CI excludes 0.
* **Seed spread is small** next to the effects above. The std of log-loss over 3 seeds is 0.00002–0.00026 on all. On tour it is up to 0.0013, at 10K only.

Nothing in the planned grid was skipped. All four sizes ran with 3 seeds for every model. The full-pool CatBoost fits took 7.5–9 min each, and the whole study took about 2.5 h of wall time on 4 CPUs.

## Setup

**Split.** The split uses `start_time` (UTC) from `unfiltered_partitioned/game.csv` and only games in `quality_filtered/encoded/all_games.kqg` (275,168 games). Frozen id lists are in [`ids/`](ids/) and counts are in `ids/split_info.json`.

| Set | Definition | Games | States (orig / sym-aug) |
|---|---|---:|---:|
| Train pool | QF, start < 2026-05-01, minus the 686 late_tournament_games ids in that range (the other 7 of the 693 are not in this window) | 240,839 (240.5K yield ≥1 state) | 3.79M / 7.59M (at drop 0.9) |
| Validation | QF, 2026-05-01 ≤ start < 2026-07-01. Used only for CatBoost early stopping, the CatBoost depth, and the early-stopping / num_leaves of the LightGBM-54 control | 9,611 | 1.49M / 2.98M (all states) |
| Test (all) | QF, start ≥ 2026-07-01 (to 2026-12-09) | 24,032 | 3.82M / 7.63M (all states) |
| Test (tour) | the test games with `tournament_match_id` not null | 4,878 | 0.94M / 1.87M |

Game ids increase with time here. The train max id is 1,790,644, val ids run 1,790,689–1,823,093, and test ids run 1,823,304–1,915,188. The preferred model's training data ends at id 1,718,882, so it never saw a val or test game.

**States.** These follow `combined_scaling_experiment.py`. Train states (rel_ts > 5 s) are dropped with probability 0.9. The drop RNG seed equals the run seed, and the drop is done once over the whole pool per seed, so a game has identical states at every subset size. Train states are then sym-augmented. Val and test use all states (no drop), sym-augmented, as in `model_compression/holdout_eval.py`. Features are the 52 base features plus berry difficulty (`berry_difficulty=True`, columns 52–53). 52-feature models get columns 0–51. Seed *s* draws its subsets as prefixes of a fixed permutation (`default_rng(1000+s)`), so 10K ⊂ 30K ⊂ 100K ⊂ full within a seed. Seeds 0, 1 and 2 were used at every size.

**Models.**

| Name | Features | Recipe |
|---|---|---|
| `lgb52` (teacher recipe) | 52 | Params from `combined_scaling_experiment.py` (binary objective, default lr 0.1, gbdt). Capacity schedule: 10K and 30K → 50 leaves / 50 trees (schedule rows 10K and 20K), 100K → 100/100, full → 100/100, the preferred model's own capacity (the schedule says 150/150 at 200K, but the preferred model is 100/100). The full-pool `lgb52` is the **retrained teacher** and the reference model. |
| `lgb54` | 54 | Same as `lgb52` |
| `lgb54es` (control) | 54 | LightGBM, lr 0.1, up to 4000 rounds, early stopping on val (patience 100). num_leaves from {31, 127} on val at 100K seed 0: 127 (val 0.57385 vs 0.57388, a tie). Best iterations: 57–62 (10K), 77–108 (30K), 100–117 (100K), 146–187 (full). |
| `cb54` | 54 | CatBoost 1.2.10, Logloss, lr 0.1, up to 4000 iterations, `od_type=Iter`, `od_wait=100`, `use_best_model` on val, `thread_count=4`. Depth from {6, 8} on val at 100K seed 0: **6** (val 0.57269 vs 0.57281). Best iterations: 136–192 (10K), 209–283 (30K), 406–469 (100K), 593–780 (full). |
| `preferred` | 52 | `current_preferred_model.mdl` as-is (trained to 2026-01-15) |

**Metrics.** Log-loss, Brier, exact tie-aware AUC and ECE (10 equal-width bins), using the code of `model_compression/holdout_eval.py`. For each (model, size), the table shows the mean ± std over seeds of each seed's metric.

The paired differences come from a game-level bootstrap: 1,000 resamples of test games, seed 0, with states weighted by their game's multiplicity. Each (model, size) group is represented by its per-state losses averaged over seeds. The CIs therefore reflect test-game sampling for the seed-averaged model, and the seed spread is reported separately. For AUC, each resample uses a fixed random subsample of 500K states. The AUC point estimates use all states. **Bold** marks a CI that excludes 0.

## Scaling table

Test log-loss, mean ± std over seeds (number of seeds in parentheses). "full" is about 240.5K games.

**Test (all), 24,032 games**

| Model | 10k | 30k | 100k | full |
|---|---:|---:|---:|---:|
| lgb52 | 0.57885 ± 0.00010 (3) | 0.57786 ± 0.00023 (3) | 0.57294 ± 0.00014 (3) | 0.57252 ± 0.00005 (3) |
| lgb54 | 0.57783 ± 0.00013 (3) | 0.57674 ± 0.00015 (3) | 0.57210 ± 0.00012 (3) | 0.57149 ± 0.00008 (3) |
| lgb54es | 0.57749 ± 0.00015 (3) | 0.57411 ± 0.00016 (3) | 0.57203 ± 0.00009 (3) | 0.57109 ± 0.00008 (3) |
| cb54 | 0.57384 ± 0.00025 (3) | 0.57190 ± 0.00026 (3) | 0.57068 ± 0.00014 (3) | 0.57017 ± 0.00002 (3) |
| preferred (to 2026-01-15) |  |  |  | 0.57262 |

**Test (tour), 4,878 games**

| Model | 10k | 30k | 100k | full |
|---|---:|---:|---:|---:|
| lgb52 | 0.56015 ± 0.00076 (3) | 0.55923 ± 0.00018 (3) | 0.55296 ± 0.00009 (3) | 0.55251 ± 0.00016 (3) |
| lgb54 | 0.55951 ± 0.00069 (3) | 0.55828 ± 0.00023 (3) | 0.55212 ± 0.00023 (3) | 0.55137 ± 0.00015 (3) |
| lgb54es | 0.55828 ± 0.00127 (3) | 0.55428 ± 0.00009 (3) | 0.55195 ± 0.00034 (3) | 0.55086 ± 0.00007 (3) |
| cb54 | 0.55400 ± 0.00119 (3) | 0.55209 ± 0.00035 (3) | 0.55092 ± 0.00035 (3) | 0.55046 ± 0.00004 (3) |
| preferred (to 2026-01-15) |  |  |  | 0.55263 |

The bootstrap 95% CI of the reference model's own log-loss is [0.5684, 0.5769] (all) and [0.5435, 0.5621] (tour). Absolute levels are therefore noisy, but the paired differences below are tight.

## Scaling plot

![scaling plot](scaling_logloss.png)

The line is the seed mean. The band is mean ± std over 3 seeds. The dashed line is the current preferred model.

## CatBoost vs LightGBM

Paired Δ log-loss / Δ Brier / Δ AUC, CatBoost-54 − LightGBM-54 (same features, same training games).

**All**

| Comparison | Δ log-loss | Δ Brier | Δ AUC |
|---|---|---|---|
| cb54_10k - lgb54_10k | **-0.00399 [-0.00459, -0.00333]** | **-0.00134 [-0.00157, -0.00111]** | **+0.00187 [+0.00127, +0.00244]** |
| cb54_30k - lgb54_30k | **-0.00483 [-0.00551, -0.00407]** | **-0.00154 [-0.00180, -0.00127]** | **+0.00263 [+0.00197, +0.00326]** |
| cb54_100k - lgb54_100k | **-0.00142 [-0.00174, -0.00108]** | **-0.00055 [-0.00068, -0.00043]** | **+0.00094 [+0.00058, +0.00130]** |
| cb54_full - lgb54_full | **-0.00132 [-0.00165, -0.00097]** | **-0.00049 [-0.00063, -0.00036]** | **+0.00106 [+0.00069, +0.00144]** |
| cb54_10k - lgb54es_10k | **-0.00365 [-0.00407, -0.00320]** | **-0.00144 [-0.00162, -0.00127]** | **+0.00120 [+0.00073, +0.00167]** |
| cb54_30k - lgb54es_30k | **-0.00221 [-0.00257, -0.00185]** | **-0.00087 [-0.00101, -0.00074]** | **+0.00100 [+0.00060, +0.00140]** |
| cb54_100k - lgb54es_100k | **-0.00135 [-0.00167, -0.00105]** | **-0.00053 [-0.00066, -0.00042]** | **+0.00087 [+0.00054, +0.00120]** |
| cb54_full - lgb54es_full | **-0.00092 [-0.00116, -0.00067]** | **-0.00036 [-0.00046, -0.00026]** | **+0.00060 [+0.00031, +0.00088]** |

**Tour**

| Comparison | Δ log-loss | Δ Brier | Δ AUC |
|---|---|---|---|
| cb54_10k - lgb54_10k | **-0.00551 [-0.00678, -0.00413]** | **-0.00177 [-0.00227, -0.00126]** | **+0.00236 [+0.00111, +0.00363]** |
| cb54_30k - lgb54_30k | **-0.00619 [-0.00760, -0.00456]** | **-0.00187 [-0.00240, -0.00129]** | **+0.00245 [+0.00122, +0.00376]** |
| cb54_100k - lgb54_100k | **-0.00120 [-0.00189, -0.00049]** | **-0.00041 [-0.00067, -0.00012]** | +0.00045 [-0.00024, +0.00115] |
| cb54_full - lgb54_full | **-0.00091 [-0.00165, -0.00014]** | -0.00027 [-0.00056, +0.00002] | +0.00027 [-0.00045, +0.00101] |
| cb54_10k - lgb54es_10k | **-0.00428 [-0.00521, -0.00331]** | **-0.00163 [-0.00199, -0.00125]** | **+0.00159 [+0.00059, +0.00257]** |
| cb54_30k - lgb54es_30k | **-0.00219 [-0.00292, -0.00141]** | **-0.00082 [-0.00111, -0.00052]** | **+0.00090 [+0.00012, +0.00167]** |
| cb54_100k - lgb54es_100k | **-0.00103 [-0.00167, -0.00041]** | **-0.00037 [-0.00061, -0.00011]** | +0.00032 [-0.00032, +0.00099] |
| cb54_full - lgb54es_full | -0.00040 [-0.00094, +0.00013] | -0.00015 [-0.00037, +0.00008] | +0.00001 [-0.00054, +0.00058] |

CatBoost's advantage over the teacher recipe is largest at 10K–30K (−0.004 to −0.006). Most of that is the teacher recipe being undertrained at its 50/50 capacity. CatBoost's advantage over the early-stopped LightGBM control shrinks with data (−0.0037 → −0.0009 on all), but it stays significant on all at every size. On the tournament subset it is no longer resolvable at full size.

The control's val loss barely depends on num_leaves (31 vs 127). So LightGBM's remaining gap is not a capacity choice. Plausible sources are CatBoost's symmetric trees and its default L2 leaf regularization (`l2_leaf_reg=3`), which suit highly correlated states within a game. This was not tested further.

## Berry-difficulty features

LightGBM-54 − LightGBM-52, same recipe and same training states (the only difference is the 2 extra columns).

**All**

| Comparison | Δ log-loss | Δ Brier | Δ AUC |
|---|---|---|---|
| lgb54_10k - lgb52_10k | **-0.00102 [-0.00156, -0.00046]** | **-0.00041 [-0.00065, -0.00018]** | **+0.00126 [+0.00058, +0.00196]** |
| lgb54_30k - lgb52_30k | **-0.00112 [-0.00166, -0.00061]** | **-0.00044 [-0.00067, -0.00022]** | **+0.00108 [+0.00041, +0.00174]** |
| lgb54_100k - lgb52_100k | **-0.00084 [-0.00146, -0.00028]** | **-0.00036 [-0.00061, -0.00012]** | **+0.00109 [+0.00040, +0.00175]** |
| lgb54_full - lgb52_full | **-0.00103 [-0.00164, -0.00045]** | **-0.00044 [-0.00070, -0.00020]** | **+0.00116 [+0.00047, +0.00187]** |

**Tour**

| Comparison | Δ log-loss | Δ Brier | Δ AUC |
|---|---|---|---|
| lgb54_10k - lgb52_10k | -0.00064 [-0.00178, +0.00047] | -0.00016 [-0.00064, +0.00033] | -0.00000 [-0.00151, +0.00138] |
| lgb54_30k - lgb52_30k | -0.00096 [-0.00201, +0.00012] | -0.00028 [-0.00074, +0.00020] | +0.00007 [-0.00135, +0.00144] |
| lgb54_100k - lgb52_100k | -0.00083 [-0.00213, +0.00041] | -0.00026 [-0.00082, +0.00028] | +0.00046 [-0.00099, +0.00189] |
| lgb54_full - lgb52_full | -0.00113 [-0.00237, +0.00009] | -0.00040 [-0.00094, +0.00014] | +0.00078 [-0.00064, +0.00216] |

On all test games the effect is a stable ≈ −0.001 log-loss at every size, and all four CIs exclude 0. On tournament games it has the same sign but lies within the noise.

## Preferred model vs retrained teacher

`preferred − lgb52_full` (same recipe, 100 leaves / 100 trees). The preferred model was trained on games to 2026-01-15. The retrained teacher used 240.5K QF games to 2026-04-30 with seeds 0–2, averaged.

| Test | Δ log-loss | Δ Brier | Δ AUC |
|---|---|---|---|
| all | +0.00010 [−0.00007, +0.00029] | +0.00005 [−0.00003, +0.00012] | **−0.00051 [−0.00075, −0.00028]** |
| tour | +0.00012 [−0.00023, +0.00044] | +0.00008 [−0.00006, +0.00022] | **−0.00060 [−0.00096, −0.00022]** |

Retraining the teacher recipe on 3.5 more months of data does not measurably improve log-loss on later games. The small AUC difference is significant. (The preferred model's training set is not the same as this train pool: it is the old QF set, so part of this difference may come from data composition rather than recency.)

## Data scaling vs pruning cost

The table below is in the same units as `model_compression/HOLDOUT_EVAL.md`: extra log-loss on sym-augmented states of post-cutoff QF games. The pruning costs are re-measured **on this test set**: Ren students − current preferred model, gathered on the teacher's leaf ids. They are scored on test (all) minus the 498 test games that are in the Ren seed-0 fit set (23,534 games), and on tour minus 91 such games (4,787). The re-measured costs reproduce the 50K-game numbers in HOLDOUT_EVAL.md to within ±0.00007.

**Ren pruning cost on this test set**

All, 23,534 games:

| Student | Bytes | Δ log-loss | Δ Brier | Δ AUC |
|---|---:|---|---|---|
| ren_m1500_K32 | 4,366 | **+0.00136 [+0.00113, +0.00161]** | **+0.00049 [+0.00039, +0.00059]** | **-0.00119 [-0.00150, -0.00085]** |
| ren_m2000_K32 | 5,420 | **+0.00083 [+0.00065, +0.00101]** | **+0.00030 [+0.00022, +0.00037]** | **-0.00073 [-0.00097, -0.00046]** |
| ren_m3000_K32 | 7,392 | **+0.00045 [+0.00032, +0.00058]** | **+0.00017 [+0.00012, +0.00023]** | **-0.00041 [-0.00059, -0.00023]** |
| ren_m4000_K64 | 9,971 | **+0.00025 [+0.00016, +0.00035]** | **+0.00009 [+0.00005, +0.00013]** | **-0.00019 [-0.00033, -0.00005]** |
| ren_m6000_K64 | 14,315 | **+0.00010 [+0.00004, +0.00016]** | **+0.00004 [+0.00002, +0.00006]** | -0.00006 [-0.00014, +0.00003] |
| ren_m6000_K256 | 16,455 | **+0.00009 [+0.00003, +0.00015]** | **+0.00004 [+0.00001, +0.00006]** | -0.00006 [-0.00014, +0.00002] |
| ren_m8000_K64 | 18,377 | +0.00001 [-0.00002, +0.00004] | +0.00000 [-0.00001, +0.00001] | +0.00002 [-0.00003, +0.00007] |

Tour, 4,787 games:

| Student | Bytes | Δ log-loss | Δ Brier | Δ AUC |
|---|---:|---|---|---|
| ren_m1500_K32 | 4,366 | **+0.00173 [+0.00123, +0.00221]** | **+0.00060 [+0.00039, +0.00080]** | **-0.00130 [-0.00182, -0.00075]** |
| ren_m2000_K32 | 5,420 | **+0.00108 [+0.00068, +0.00144]** | **+0.00036 [+0.00020, +0.00051]** | **-0.00072 [-0.00110, -0.00029]** |
| ren_m3000_K32 | 7,392 | **+0.00043 [+0.00015, +0.00071]** | **+0.00014 [+0.00002, +0.00025]** | -0.00027 [-0.00057, +0.00004] |
| ren_m4000_K64 | 9,971 | **+0.00036 [+0.00017, +0.00056]** | **+0.00012 [+0.00004, +0.00020]** | **-0.00030 [-0.00051, -0.00009]** |
| ren_m6000_K64 | 14,315 | +0.00012 [-0.00001, +0.00024] | +0.00004 [-0.00001, +0.00009] | -0.00013 [-0.00026, +0.00001] |
| ren_m6000_K256 | 16,455 | **+0.00014 [+0.00001, +0.00024]** | +0.00005 [-0.00000, +0.00009] | -0.00012 [-0.00024, +0.00001] |
| ren_m8000_K64 | 18,377 | +0.00002 [-0.00005, +0.00009] | +0.00000 [-0.00002, +0.00003] | -0.00001 [-0.00009, +0.00006] |

**Data-scaling gap: log-loss at size N minus the same model family at the full pool (all / tour, seed means)**

| Model | 10K | 30K | 100K |
|---|---:|---:|---:|
| lgb52 (teacher recipe) | +0.00633 / +0.00764 | +0.00533 / +0.00673 | +0.00042 / +0.00045 |
| lgb54 | +0.00634 / +0.00814 | +0.00525 / +0.00690 | +0.00061 / +0.00075 |
| lgb54es (control) | +0.00640 / +0.00742 | +0.00302 / +0.00342 | +0.00094 / +0.00109 |
| cb54 | +0.00367 / +0.00354 | +0.00173 / +0.00162 | +0.00051 / +0.00046 |

For the teacher recipe, the paired CIs (vs full) are: 10K +0.00633 [+0.00567, +0.00698], 30K +0.00533 [+0.00465, +0.00598], 100K +0.00042 [+0.00029, +0.00056] (all).

**Reading the two side by side (all test games):**

* Dropping from 240K to 100K training games costs about as much as pruning the teacher to **7.4 KB** (Ren m3000, +0.00045). This holds for the teacher recipe (+0.00042) and for CatBoost (+0.00051).
* Using the preferred model instead of a retrained teacher (+0.00010) costs about as much as the **14–16 KB** Ren students (m6000, +0.00009 to +0.00010).
* Training CatBoost on 30K games costs +0.0017 relative to CatBoost on the full pool. That is a bit more than the most aggressive Ren student (4.4 KB, +0.00136).
* With the teacher recipe, 10K–30K games cost +0.005 to +0.006, which is 4–5× the 4.4 KB pruning cost. Most of that comes from the recipe's capacity at small sizes, not from the data. See [CatBoost vs LightGBM](#catboost-vs-lightgbm).
* The algorithm gap is larger than all the pruning costs. Full-pool CatBoost-54 vs the retrained teacher is **−0.00235**, which is 1.7× the 4.4 KB pruning cost and 5× the 100K→240K data gain. The berry features alone (−0.00103 at full) are worth about the gap between the 4.4 KB and 7.4 KB students.

## All paired differences

These are the paired differences vs the retrained teacher (`lgb52_full`) for every model and size, and for the preferred model. Every pairwise comparison, including CatBoost vs LightGBM-52 and the AUC bootstrap details, is in [`results.json`](results.json) (`test.<subset>.diffs`).

**All**

| Comparison | Δ log-loss | Δ Brier | Δ AUC |
|---|---|---|---|
| lgb52_10k - lgb52_full | **+0.00633 [+0.00567, +0.00698]** | **+0.00220 [+0.00194, +0.00244]** | **-0.00306 [-0.00371, -0.00241]** |
| lgb52_30k - lgb52_full | **+0.00533 [+0.00465, +0.00598]** | **+0.00170 [+0.00143, +0.00195]** | **-0.00246 [-0.00304, -0.00186]** |
| lgb52_100k - lgb52_full | **+0.00042 [+0.00029, +0.00056]** | **+0.00016 [+0.00011, +0.00022]** | -0.00014 [-0.00033, +0.00004] |
| lgb54_10k - lgb52_full | **+0.00531 [+0.00450, +0.00620]** | **+0.00179 [+0.00146, +0.00214]** | **-0.00180 [-0.00277, -0.00088]** |
| lgb54_30k - lgb52_full | **+0.00421 [+0.00341, +0.00507]** | **+0.00125 [+0.00094, +0.00159]** | **-0.00138 [-0.00225, -0.00052]** |
| lgb54_100k - lgb52_full | -0.00042 [-0.00107, +0.00019] | -0.00020 [-0.00047, +0.00005] | **+0.00095 [+0.00023, +0.00164]** |
| lgb54_full - lgb52_full | **-0.00103 [-0.00164, -0.00045]** | **-0.00044 [-0.00070, -0.00020]** | **+0.00116 [+0.00047, +0.00187]** |
| lgb54es_10k - lgb52_full | **+0.00497 [+0.00429, +0.00570]** | **+0.00189 [+0.00161, +0.00220]** | **-0.00112 [-0.00201, -0.00034]** |
| lgb54es_30k - lgb52_full | **+0.00159 [+0.00095, +0.00219]** | **+0.00059 [+0.00032, +0.00083]** | +0.00025 [-0.00044, +0.00098] |
| lgb54es_100k - lgb52_full | -0.00049 [-0.00115, +0.00014] | -0.00021 [-0.00048, +0.00004] | **+0.00102 [+0.00030, +0.00173]** |
| lgb54es_full - lgb52_full | **-0.00143 [-0.00208, -0.00084]** | **-0.00057 [-0.00084, -0.00033]** | **+0.00162 [+0.00095, +0.00230]** |
| cb54_10k - lgb52_full | **+0.00132 [+0.00072, +0.00196]** | **+0.00045 [+0.00020, +0.00071]** | +0.00007 [-0.00066, +0.00075] |
| cb54_30k - lgb52_full | **-0.00062 [-0.00121, -0.00004]** | **-0.00029 [-0.00053, -0.00005]** | **+0.00125 [+0.00057, +0.00187]** |
| cb54_100k - lgb52_full | **-0.00184 [-0.00251, -0.00120]** | **-0.00075 [-0.00101, -0.00049]** | **+0.00190 [+0.00118, +0.00258]** |
| cb54_full - lgb52_full | **-0.00235 [-0.00304, -0.00171]** | **-0.00093 [-0.00120, -0.00067]** | **+0.00222 [+0.00153, +0.00288]** |
| preferred - lgb52_full | +0.00010 [-0.00007, +0.00029] | +0.00005 [-0.00003, +0.00012] | **-0.00051 [-0.00075, -0.00028]** |

**Tour**

| Comparison | Δ log-loss | Δ Brier | Δ AUC |
|---|---|---|---|
| lgb52_10k - lgb52_full | **+0.00764 [+0.00615, +0.00909]** | **+0.00255 [+0.00197, +0.00310]** | **-0.00283 [-0.00413, -0.00144]** |
| lgb52_30k - lgb52_full | **+0.00673 [+0.00523, +0.00813]** | **+0.00203 [+0.00148, +0.00256]** | **-0.00193 [-0.00304, -0.00077]** |
| lgb52_100k - lgb52_full | **+0.00045 [+0.00017, +0.00072]** | **+0.00017 [+0.00006, +0.00028]** | -0.00011 [-0.00041, +0.00021] |
| lgb54_10k - lgb52_full | **+0.00701 [+0.00511, +0.00879]** | **+0.00239 [+0.00164, +0.00313]** | **-0.00283 [-0.00469, -0.00093]** |
| lgb54_30k - lgb52_full | **+0.00577 [+0.00388, +0.00758]** | **+0.00175 [+0.00100, +0.00246]** | **-0.00186 [-0.00353, -0.00016]** |
| lgb54_100k - lgb52_full | -0.00038 [-0.00170, +0.00084] | -0.00009 [-0.00066, +0.00045] | +0.00035 [-0.00109, +0.00179] |
| lgb54_full - lgb52_full | -0.00113 [-0.00237, +0.00009] | -0.00040 [-0.00094, +0.00014] | +0.00078 [-0.00064, +0.00216] |
| lgb54es_10k - lgb52_full | **+0.00578 [+0.00410, +0.00731]** | **+0.00224 [+0.00154, +0.00289]** | **-0.00206 [-0.00383, -0.00022]** |
| lgb54es_30k - lgb52_full | **+0.00178 [+0.00044, +0.00313]** | **+0.00070 [+0.00014, +0.00127]** | -0.00031 [-0.00182, +0.00123] |
| lgb54es_100k - lgb52_full | -0.00055 [-0.00188, +0.00072] | -0.00013 [-0.00070, +0.00040] | +0.00047 [-0.00095, +0.00194] |
| lgb54es_full - lgb52_full | **-0.00165 [-0.00296, -0.00035]** | -0.00052 [-0.00108, +0.00002] | +0.00103 [-0.00041, +0.00251] |
| cb54_10k - lgb52_full | **+0.00150 [+0.00010, +0.00281]** | **+0.00061 [+0.00006, +0.00115]** | -0.00047 [-0.00198, +0.00099] |
| cb54_30k - lgb52_full | -0.00042 [-0.00163, +0.00077] | -0.00012 [-0.00062, +0.00039] | +0.00059 [-0.00076, +0.00195] |
| cb54_100k - lgb52_full | **-0.00158 [-0.00290, -0.00027]** | -0.00050 [-0.00104, +0.00005] | +0.00080 [-0.00064, +0.00220] |
| cb54_full - lgb52_full | **-0.00204 [-0.00339, -0.00076]** | **-0.00067 [-0.00122, -0.00012]** | +0.00105 [-0.00041, +0.00249] |
| preferred - lgb52_full | +0.00012 [-0.00023, +0.00044] | +0.00008 [-0.00006, +0.00022] | **-0.00060 [-0.00096, -0.00022]** |

## Brier, AUC, ECE

**All**

| Model | Size | Brier | AUC | ECE10 |
|---|---|---:|---:|---:|
| lgb52 | 10k | 0.19872 | 0.75906 | 0.0089 |
| lgb52 | 30k | 0.19822 | 0.76090 | 0.0151 |
| lgb52 | 100k | 0.19669 | 0.76389 | 0.0052 |
| lgb52 | full | 0.19652 | 0.76429 | 0.0051 |
| lgb54 | 10k | 0.19831 | 0.76012 | 0.0085 |
| lgb54 | 30k | 0.19778 | 0.76198 | 0.0141 |
| lgb54 | 100k | 0.19633 | 0.76488 | 0.0051 |
| lgb54 | full | 0.19608 | 0.76548 | 0.0047 |
| lgb54es | 10k | 0.19841 | 0.75961 | 0.0069 |
| lgb54es | 30k | 0.19711 | 0.76290 | 0.0046 |
| lgb54es | 100k | 0.19631 | 0.76493 | 0.0051 |
| lgb54es | full | 0.19595 | 0.76587 | 0.0056 |
| cb54 | 10k | 0.19697 | 0.76319 | 0.0029 |
| cb54 | 30k | 0.19624 | 0.76507 | 0.0024 |
| cb54 | 100k | 0.19578 | 0.76625 | 0.0033 |
| cb54 | full | 0.19559 | 0.76673 | 0.0041 |
| preferred | (to 2026-01-15) | 0.19657 | 0.76416 | 0.0048 |

**Tour**

| Model | Size | Brier | AUC | ECE10 |
|---|---|---:|---:|---:|
| lgb52 | 10k | 0.19084 | 0.78017 | 0.0198 |
| lgb52 | 30k | 0.19032 | 0.78242 | 0.0264 |
| lgb52 | 100k | 0.18846 | 0.78476 | 0.0077 |
| lgb52 | full | 0.18829 | 0.78516 | 0.0076 |
| lgb54 | 10k | 0.19068 | 0.78023 | 0.0182 |
| lgb54 | 30k | 0.19004 | 0.78261 | 0.0243 |
| lgb54 | 100k | 0.18820 | 0.78525 | 0.0068 |
| lgb54 | full | 0.18789 | 0.78604 | 0.0072 |
| lgb54es | 10k | 0.19053 | 0.77965 | 0.0059 |
| lgb54es | 30k | 0.18899 | 0.78339 | 0.0073 |
| lgb54es | 100k | 0.18816 | 0.78530 | 0.0061 |
| lgb54es | full | 0.18777 | 0.78621 | 0.0051 |
| cb54 | 10k | 0.18891 | 0.78368 | 0.0104 |
| cb54 | 30k | 0.18817 | 0.78548 | 0.0107 |
| cb54 | 100k | 0.18779 | 0.78618 | 0.0068 |
| cb54 | full | 0.18762 | 0.78656 | 0.0057 |
| preferred | (to 2026-01-15) | 0.18838 | 0.78489 | 0.0073 |

The teacher recipe at 10K–30K is miscalibrated: ECE is 0.015 on all and 0.026 on tour at 30K. Its 50 trees at lr 0.1 have not converged. CatBoost has the lowest ECE on all at every size.

## Caveats

* The reference model and every group are averages over 3 seeds. The bootstrap CIs cover test-game sampling, not seed variance. Seed std is reported in the scaling table and is ≤ 0.00026 on all.
* Validation (May–June 2026) chose CatBoost's depth, its early-stopping point, and the LightGBM control's num_leaves and rounds. The teacher-recipe LightGBM models did not use validation (fixed rounds), which gives CatBoost a small tuning advantage. The LightGBM-54 control removes that advantage.
* Test (all) and test (tour) overlap: tour is a subset of all.
* The Ren students are pruned versions of the *preferred* model, not of the retrained teacher. Their cost is measured against the preferred model.
* The capacity schedule at 30K is a judgment call. The schedule has no 30K row, so the 20K row (50/50) was used.

## Reproduce

```
scaling_timesplit/run_all.sh     # split, materialize, depth selection, lgb52/lgb54/cb54 (seeds 0-1 at all sizes, seed 2 at 10K/30K), predict, analyze
scaling_timesplit/run_extra.sh   # seed 2 at 100K/full, LightGBM-54 early-stopped control, predict, analyze
python scaling_timesplit/run.py tables   # markdown tables used above
```

Cached features, models and test predictions go to `$KQ_SCALING_CACHE` (default `/tmp/claude-0/s/487055421255/scratchpad/scaling_timesplit`). Small per-run training records (sizes, iterations, val loss, timings) are in [`runs/`](runs/). Cached data and predictions are small: 0.8 GB of train states per seed and 7.6M sym-aug test states. CatBoost at 100K peaked at about 2.2 GB RSS, and no step came near the memory limit. `analyze` takes about 17 min, most of it the AUC bootstrap.

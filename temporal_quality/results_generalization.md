# Generalization: held-out days, skill, instance weighting

Delta log loss vs `current_preferred_model.mdl`, milli-nats, mean ± se over seeds. Negative = better.
Note: the current model was trained without the held-out-day split, so it may have seen eval-day games (late_tourn excepted); that favors it.

Eval games: late_tourn 693, tourn 2,951, competitive 10,000, casual 10,000. Rated (>=6 known seats): 3,650; skill quartile edges (mean mu): 0.059, 0.222, 0.376.

### By eval set

| arm | late_tourn | tourn | competitive | casual |
|---|---:|---:|---:|---:|
| current_preferred (absolute) | 0.56705 | 0.54315 | 0.56837 | 0.55834 |
| ctx_120k | +0.65 ± 0.27 | +1.76 ± 0.05 | +1.78 ± 0.12 | +2.25 ± 0.46 |
| ctxtow_60k | -0.97 ± 0.07 | +2.05 ± 0.01 | +2.56 ± 0.03 | +5.72 ± 0.30 |
| own_180k | +0.66 ± 0.09 | +1.31 ± 0.15 | +1.28 ± 0.07 | +0.95 ± 0.40 |
| own_60k | +0.12 ± 0.25 | +1.81 ± 0.19 | +2.53 ± 0.13 | +3.09 ± 0.53 |
| qf_old_180k | +0.95 ± 0.20 | +1.33 ± 0.14 | +1.32 ± 0.05 | -0.20 ± 0.31 |
| w_ctx_120k_D120k | +0.89 ± 0.17 | +1.50 ± 0.06 | +1.26 ± 0.06 | -3.05 ± 0.10 |
| w_ctxtow_60k_D150k | +0.58 ± 0.11 | +1.67 ± 0.12 | +1.40 ± 0.01 | -3.83 ± 0.14 |
| w_ctxtow_60k_D60k | +0.27 ± 0.31 | +1.76 ± 0.09 | +1.65 ± 0.08 | -1.51 ± 0.40 |
| w_own_60k_D150k | +0.73 ± 0.24 | +1.46 ± 0.10 | +1.36 ± 0.05 | -2.96 ± 0.20 |
| w_own_60k_D60k | +0.36 ± 0.19 | +1.50 ± 0.06 | +1.54 ± 0.02 | -1.14 ± 0.28 |

### By pregame skill quartile (all rated held-out games)

| arm | Q1 lowest | Q2 | Q3 | Q4 highest |
|---|---:|---:|---:|---:|
| current_preferred (absolute) | 0.53893 | 0.54185 | 0.54979 | 0.55573 |
| ctx_120k | +2.39 ± 0.07 | +1.83 ± 0.10 | +1.69 ± 0.05 | +1.45 ± 0.09 |
| ctxtow_60k | +2.33 ± 0.18 | +2.30 ± 0.27 | +2.67 ± 0.33 | +0.37 ± 0.22 |
| own_180k | +1.64 ± 0.32 | +1.99 ± 0.14 | +2.21 ± 0.23 | +0.92 ± 0.06 |
| own_60k | +2.06 ± 0.25 | +1.13 ± 0.14 | +1.71 ± 0.37 | +0.74 ± 0.27 |
| qf_old_180k | +1.28 ± 0.25 | +1.61 ± 0.16 | +1.77 ± 0.20 | +1.27 ± 0.02 |
| w_ctx_120k_D120k | +1.65 ± 0.12 | +1.99 ± 0.19 | +2.41 ± 0.09 | +1.18 ± 0.16 |
| w_ctxtow_60k_D150k | +1.99 ± 0.13 | +2.29 ± 0.25 | +2.18 ± 0.17 | +1.24 ± 0.12 |
| w_ctxtow_60k_D60k | +2.47 ± 0.12 | +2.27 ± 0.08 | +2.23 ± 0.19 | +0.68 ± 0.14 |
| w_own_60k_D150k | +1.50 ± 0.04 | +1.67 ± 0.20 | +2.35 ± 0.07 | +1.26 ± 0.14 |
| w_own_60k_D60k | +1.66 ± 0.07 | +1.62 ± 0.21 | +1.94 ± 0.09 | +1.10 ± 0.09 |

### Rated games, tournament vs not

| arm | rated tournament | rated non-tournament |
|---|---:|---:|
| current_preferred (absolute) | 0.54705 | 0.54753 |
| ctx_120k | +1.54 ± 0.04 | +2.24 ± 0.09 |
| ctxtow_60k | +1.27 ± 0.20 | +2.79 ± 0.28 |
| own_180k | +1.40 ± 0.16 | +2.10 ± 0.10 |
| own_60k | +1.14 ± 0.10 | +1.74 ± 0.02 |
| qf_old_180k | +1.41 ± 0.13 | +1.60 ± 0.08 |
| w_ctx_120k_D120k | +1.62 ± 0.03 | +2.08 ± 0.04 |
| w_ctxtow_60k_D150k | +1.62 ± 0.06 | +2.35 ± 0.05 |
| w_ctxtow_60k_D60k | +1.44 ± 0.05 | +2.51 ± 0.13 |
| w_own_60k_D150k | +1.44 ± 0.06 | +2.09 ± 0.03 |
| w_own_60k_D60k | +1.34 ± 0.08 | +1.93 ± 0.05 |

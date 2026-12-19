# Agent-driven Optuna (MCP) hyperparameter search: state_seq, N=2000, std input

[Setup](#setup) · [Best per arm](#best-config-and-val-per-arm) · [Best-so-far curves](#best-so-far-val-vs-trial-number) · [What the GP explored](#what-the-gp-explored) · [3-seed confirm](#3-seed-confirm) · [Comparison with tune.py and hpsearch.py](#comparison-with-tunepy-and-the-hpsearchpy-fork) · [Arm ranking](#does-the-arm-ranking-hold) · [Verdict and range changes](#verdict-and-suggested-range-changes) · [Process notes](#process-notes)

## Setup

- Cache `state_seq/cache_scale/n2000` (2,000 training games, size-matched LightGBM teacher), input `std`, objective =
  best val log loss in milli-nats (mn), seed 0 during search. Never selected on tourn2026 / tourn_old.
- One Optuna study per arm (`stateseq_n2000_std_v2_{1a,1c,1s,1b}` in `studies.db`), GPSampler, driven via the Optuna
  MCP server (ask → `scripts/run_trial.sh` → tell). Trial 0 of each study is the train_mlp default config
  (lr 1e-3, wd 1e-4, dropout 0.1, 256x3; lam 0 / 1.0 / 0.7 for 1s / 1.0), registered with add_trial.
- Ranges (v2): lr 1e-4..3e-2 (log), wd 1e-7..1e-1 (log), dropout 0..0.5, hidden {128, 256, 512, 1024}, layers 1..5,
  lam 0.1..300 (log) for 1b/1c, alpha 0..1 (linear) for 1s.
- Trials ran on CPU (`TRIAL_DEVICE=cpu`), sequentially, 15 s to 10 min each. Run time 00:05 to 05:15 PST, 2026-12-18.
- The earlier attempt (v1, `trials_v1.md`) stalled in the GPU queue after 1 trial. Its single trial (1a default, 585.48)
  agrees with this run's 1a default (585.52).
- Per-trial log: `trials_v2.md`.

## Best config and val per arm

Single-seed (seed 0) val, mn. Trials = completed trials in the study, including the default and timeouts.

| arm | trials | default val | best val | gain | best config (lam, lr, wd, dropout, hidden x layers) | found at trial |
|---|---|---|---|---|---|---|
| 1a | 20 | 585.52 | **579.33** | -6.19 | -, 4.15e-4, 9.2e-7, **0.50**, 512x3 | 19 |
| 1c | 20 | 575.57 | **571.37** | -4.20 | 2.05, 1.09e-3, **0.10**, **0.50**, 512x5 | 18 |
| 1s | 17 (early-stopped) | 571.85 | **570.91** | -0.94 | alpha **1.0**, 8.2e-3, **0.10**, 0.0, 1024x1 | 16 |
| 1b | 19 (stopped for time) | 571.68 | **567.76** | -3.93 | 36.5, 2.56e-3, 1.4e-4, 0.35, 512x4 | 2 |

Bold = at a range edge.

## Best-so-far val vs trial number

| after n trials | 1a | 1c | 1s | 1b |
|---|---|---|---|---|
| 1 (default) | 585.52 | 575.57 | 571.85 | 571.68 |
| 5 | 583.44 | 575.02 | 570.93 | 567.76 |
| 10 | 583.44 | 572.49 | 570.93 | 567.76 |
| 15 | 579.44 | 572.49 | 570.93 | 567.76 |
| last (n) | 579.33 (20) | 571.37 (20) | 570.91 (17) | 567.76 (19) |

1a and 1c were still improving at the end of their 20-trial budgets. 1s plateaued after trial 4 and hit the
early-stop rule (no improvement > 0.3 mn in 12 trials). For 1b, everything after trial 2 was a miss.

## What the GP explored

Parameter importances are fANOVA and PED-ANOVA over each study, computed from `studies.db` with optuna 5.1. The MCP
`plot_param_importances` tool failed because Kaleido is missing. For the "clipped" importances, the 600+ failures and
timeouts are capped at 600 so they don't dominate.

| arm | fANOVA (clipped at 600) | PED-ANOVA (top-quantile) |
|---|---|---|
| 1a | dropout 0.48, layers 0.28, lr 0.18, hidden 0.04, wd 0.01 | dropout 0.79, lr 0.12, layers 0.07 |
| 1c | lam 0.80, lr 0.13, others < 0.03 | lr 0.52, lam 0.46 |
| 1s | alpha 0.50, dropout 0.18, lr 0.12, layers 0.08 | alpha 0.43, wd 0.27, layers 0.09 |
| 1b | lr 0.54, layers 0.19, dropout 0.13, lam 0.06 | lam 0.49, layers 0.26, dropout 0.14 |

Reading the trials:

- **1a: dropout is the main lever, and it wants to be at or past the 0.5 ceiling.** Every 1a trial under 581 had
  dropout 0.5. Trials 12-19 all sat at dropout = 0.5 and varied lr / depth. With dropout 0.5 and 512x3, lr between
  2.5e-4 and 8.5e-4 gave 579.3-580.5, so the optimum in lr is flat. wd barely matters for 1a (1e-7 and 1e-3 are
  equivalent). 1-2 layers and lr > 5e-3 do badly (586-592).
- **1c: lam matters most, and the best lam (2.05) is interior, not at an edge.** lam 0.1-0.3 gave 576-585.
  lam 10-17 with a 1-layer or low-lr trunk gave 578-580. lam 246-300 gave 626-693, and lr = 0.03 failed on its own
  (693 at lam 17). The best two 1c trials (571.37 at lam 2.05, 572.49 at lam 1.69) both use a fairly regularised
  trunk (dropout 0.3-0.5, wd 3e-3 to 0.1). Caveat: few trials landed at lam 3-30 with a good trunk, and both tune.py
  (lam 10) and the v1 hpsearch fork (lam 30) picked a larger lam for 1c. lam and trunk regularisation may form a
  ridge that this search did not map.
- **1s: alpha wants the top edge, 1.0 (pure soft-label KD, no hard-label term).** The 5 best 1s trials all have
  alpha >= 0.78. Several later GP proposals were pinned at alpha = 1.0 and all landed at 570.9-571.5, whatever the
  trunk (512x5 through 1024x1). alpha <= 0.4 gave 578-584. Since alpha is bounded at 1, there is nothing beyond the
  edge to search. The trunk barely matters for 1s once alpha is near 1 (a 1024x1 net at lr 8e-3 ties a 1024x4 net
  at lr 4.5e-4).
- **1b: lam is mid-range, ~10-60.** The best is lam 36.5 at 512x4, dropout 0.35. lam 0.1-2 gave 571-585, lam 300
  gave 570.5 (1024x5, low lr) or 617 (lr 0.015). lr > 1e-2 is bad at any lam. The best 1b point came early (trial 2),
  and the GP spent most of its remaining budget on box corners (lam 0.1 or 300, wd 0.1, lr 1e-4 or 3e-2). This is
  the classic GP-EI edge-probing behaviour in a 6-D box with 20 points.
- **Range edges hit by best configs:** dropout 0.5 (1a, 1c), wd 0.1 (1c, 1s), alpha 1.0 (1s). lr and lam (1b/1c)
  are interior. Hidden 1024 and layers 5 were never needed: the best 1a/1b/1c use 512.

## 3-seed confirm

Best config per arm, seeds 0, 1 and 2, `--save-tag optuna_mcp_n2000_std`. Seed 0 reproduced the search values
exactly. Output of `trial.py --report optuna_mcp_n2000_std` (`state_seq/results_optuna_mcp_n2000_std.txt`):

```
optuna_mcp_n2000_std: 1s lambda=1, 1c lambda=2.05345, 1b lambda=36.5269, 1a lambda=0

== tourn2026: 1231 games, 244726 states (log loss in milli-nats per state; delta = arm - ref, negative = arm better)
arm                    seeds  logloss seedSD    acc    ECE    0-30s   30-90s  90-infs   d vs teacher            95% CI        d vs 1a            95% CI
1s                         3   570.18   0.22 68.69%  1.76%   665.26   559.17   536.65          -0.80 [  -2.52,   +0.89]           -2.59 [  -6.52,   +1.26] 
1c                         3   569.02   1.75 68.95%  2.00%   663.17   559.59   534.57          -1.95 [  -4.76,   +1.03]           -3.75 [  -6.47,   -1.00]*
1b                         3   566.33   0.46 68.99%  2.09%   665.67   556.47   529.90          -4.65 [  -7.21,   -1.97]*          -6.44 [ -10.75,   -2.41]*
1a                         3   572.77   1.83 68.58%  1.79%   663.12   561.32   541.75          +1.79 [  -2.54,   +6.25]                                   
teacher                    1   570.97   0.00 68.44%  1.86%   665.63   559.52   538.02                                            -1.79 [  -6.25,   +2.54] 

== tourn_old: 693 games, 161203 states (log loss in milli-nats per state; delta = arm - ref, negative = arm better)
arm                    seeds  logloss seedSD    acc    ECE    0-30s   30-90s  90-infs   d vs teacher            95% CI        d vs 1a            95% CI
1s                         3   573.37   0.45 68.57%  3.84%   662.38   580.98   538.61          +1.06 [  -1.66,   +4.05]           +1.31 [  -3.56,   +6.38] 
1c                         3   572.78   1.87 68.59%  4.08%   661.64   582.90   536.44          +0.48 [  -3.24,   +4.26]           +0.72 [  -2.99,   +4.36] 
1b                         3   573.69   1.48 68.72%  3.77%   662.72   581.74   538.63          +1.39 [  -2.54,   +5.77]           +1.63 [  -3.24,   +6.91] 
1a                         3   572.06   1.62 68.80%  3.53%   659.43   581.21   536.85          -0.24 [  -5.91,   +5.33]                                   
teacher                    1   572.30   0.00 68.72%  3.87%   662.97   581.36   536.05                                            +0.24 [  -5.33,   +5.91] 

== val: 10000 games, 1304097 states (log loss in milli-nats per state; delta = arm - ref, negative = arm better)
arm                    seeds  logloss seedSD    acc    ECE    0-30s   30-90s  90-infs   d vs teacher            95% CI        d vs 1a            95% CI
1s                         3   570.74   0.14 69.38%  1.47%   630.61   538.55   554.40          +0.55 [  -0.03,   +1.13]           -9.12 [ -11.25,   -7.08]*
1c                         3   572.24   0.76 69.29%  1.02%   631.40   540.46   556.01          +2.05 [  +0.93,   +3.19]*          -7.62 [  -9.24,   -6.05]*
1b                         3   567.77   0.43 69.47%  0.56%   629.38   535.17   549.64          -2.42 [  -3.32,   -1.54]*         -12.09 [ -14.21,  -10.02]*
1a                         3   579.86   0.54 68.80%  0.60%   634.55   548.46   569.92          +9.67 [  +7.49,  +11.90]*                                  
teacher                    1   570.19   0.00 69.30%  1.15%   630.99   538.75   550.49                                           -9.67 [ -11.90,   -7.49]*
```

Per-seed val (mn): 1a 579.33 / 580.41 / 579.84; 1c 571.37 / 572.60 / 572.74; 1s 570.91 / 570.66 / 570.65;
1b 567.76 / 568.20 / 567.34.

## Comparison with tune.py and the hpsearch.py fork

All three searches are at the same N (2000, std), on the same cache and objective.

- **tune.py** (`runs/scale_n2000_std_hp/tune.json`, `results_scale_n2000_std_hp.txt`): stage A ran 16 random trunk
  trials (lr 3e-4..1e-2, wd {0, 1e-5, 1e-4, 1e-3}, dropout {0..0.3}, hidden {256, 512}, layers 2-4). Stage B ran a
  grid per arm over lam {0.3, 1, 3, 10} (1s: {0.3, 0.7, 1}) x lr multiplier {0.5, 1, 2} on the best trunk
  (512x4, dropout 0.3, wd 0).
- **hpsearch.py fork, v1 ranges** (`runs/hpsearch_n2000_std/study.json`, `results_hpsearch_n2000_std.txt`): Sobol
  init plus GPSampler, 16-28 trials per arm. Ranges: dropout 0..0.4, wd up to 1e-2, lam 0.03..30, plus an
  epoch-length multiplier. Note that `hpsearch.py` in the working tree now has the v2 ranges (wd up to 0.1, lam up
  to 300). The results file comes from the v1 run.

Single-seed best val found by each search (mn):

| arm | Optuna-MCP v2 | tune.py | hpsearch v1 |
|---|---|---|---|
| 1a | **579.33** | 582.55 | 582.95 |
| 1b | 567.76 | **567.34** | 567.56 |
| 1c | 571.37 | 571.82 | **570.48** |
| 1s | 570.91 | 570.19 | **569.59** |

3-seed mean of the confirmed config (mn):

| arm | split | Optuna-MCP v2 | tune.py | hpsearch v1 |
|---|---|---|---|---|
| 1a | val | **579.86** | 582.75 | 583.13 |
| 1a | tourn2026 | 572.77 | 572.90 | 583.08 |
| 1a | tourn_old | 572.06 | 575.14 | 571.69 |
| 1b | val | 567.77 | 567.47 | 567.41 |
| 1b | tourn2026 | 566.33 | 564.59 | 565.69 |
| 1b | tourn_old | 573.69 | 574.83 | 574.46 |
| 1c | val | 572.24 | 571.71 | 570.81 |
| 1c | tourn2026 | 569.02 | 567.63 | 567.71 |
| 1c | tourn_old | 572.78 | 576.09 | 575.20 |
| 1s | val | 570.74 | 570.24 | 569.78 |
| 1s | tourn2026 | 570.18 | 569.47 | 569.31 |
| 1s | tourn_old | 573.37 | 572.39 | 571.85 |

Takeaways:
- **1a gained about 3 mn on val** (579.86 vs 582.75 / 583.13, 3-seed, seedSD ~0.5). The gain comes from dropout 0.5,
  which neither earlier search could reach (max 0.3 / 0.4). The val gain did not show up on tourn2026 (572.77 vs
  572.90, seedSD 1.8). It may have on tourn_old (572.06 vs 575.14), but those CIs are about +/-5 mn.
- **Distilled arms: no material gain.** On 3-seed val, this search is 0.3-1.4 mn *worse* than the better of the two
  earlier searches for 1b/1c/1s. Every 1b/1c/1s difference is within about 1.5 mn, which is seed-noise scale.
  With teacher distillation the val landscape is flat, and all three searches find the same floor:
  1b ~567.5, 1s ~570, 1c ~571.
- tune.py's coarse grid was not the bottleneck for the distilled arms. hpsearch v1 is marginally best on 1c and 1s,
  probably from its epoch-length multiplier and its higher 1c lam (30). This search did not vary either.

## Does the arm ranking hold?

Yes, with the same caveats as before:
- **val:** 1b (567.8) < teacher (570.2) < 1s (570.7) < 1c (572.2) << 1a (579.9). This is the same order as in tune.py
  and hpsearch v1. 1b beats the teacher significantly. 1c is significantly worse than the teacher, as in tune.py.
  All distilled arms beat 1a by 7.6-12.1 mn (significant).
- **tourn2026:** 1b beats the teacher (-4.65, CI excludes 0) and 1a (-6.44*). 1c beats 1a (-3.75*). 1s is ahead of 1a
  but not significantly.
- The stronger 1a narrowed the gaps on val but did not close them: teacher-vs-1a went from 12.55 to 9.67 mn and
  1b-vs-1a from 15.28 to 12.09 mn (tune.py report → this report).
- **tourn_old:** no significant differences, as in both earlier reports.

## Verdict and suggested range changes

- **Materially better (> ~1 mn on val)?** Only for **1a** (about 3 mn on val, 3-seed, at dropout 0.5). The distilled
  arms 1b/1c/1s did not improve; they matched or slightly trailed tune.py and the v1 hpsearch fork. The headline
  "distillation beats labels-only at N=2000" survives a stronger 1a baseline. The teacher-vs-1a val gap shrinks from
  12.55 to 9.67 mn, and on tourn2026 1b still beats both 1a and the teacher significantly.
- **Suggested tune.py range changes:**
  1. **dropout: extend to {0, 0.1, 0.2, 0.3, 0.4, 0.5}**, and consider 0.6. 1a's best was at the 0.5 ceiling, and
     1c's best also used 0.5. Small-N labels-only training wants heavy dropout.
  2. **wd: keep the new 1e-2 and 3e-2 values (already in the working-tree SPACE) and add 0.1.** The best 1c and 1s
     configs used wd 0.1, at this search's ceiling.
  3. **lam for 1b/1c: replace {0.3, 1, 3, 10} with roughly {1, 3, 10, 30, 100}.** 1b's optimum is around 10-60
     (36.5 here, 13 in hpsearch v1, the 10 ceiling in tune.py). lam <= 0.3 is never competitive. lam >= 250 is risky
     unless lr is small.
  4. **1s alpha: use {0.7, 0.85, 1.0}.** alpha <= 0.4 is clearly worse, and alpha = 1.0 (pure KD) is as good as
     anything.
  5. **lr: 3e-4..1e-2 is fine.** lr >= 1.3e-2 failed or degraded in every arm, and 1e-4 is too slow at 16 epochs.
  6. **Width/depth: no need for 1024 or 5 layers on CPU.** They never won by a meaningful margin, and they caused both
     timeouts. hidden {256, 512} x layers 2-5 covers every competitive config.
  7. Consider adding hpsearch's epoch-length multiplier to the per-arm stage. It may be where the v1 fork's small
     1c/1s edge came from.

## Process notes

- **Failures:** 2 timeouts, both reported to the sampler as 700: 1s trial 11 (1024x4, lr 1e-4) and 1b trial 5
  (1024x5, lr 1.3e-2). For 1s trial 11, the `status=timeout` user attribute could not be set because the trial had
  already been told. For 1b trial 5 it was set. There were no `failed` or `diverged` trials. Three trials landed at
  617-693 as real (ok-status) bad runs: lr 0.03, or lam 300 with high lr.
- **Early stop:** 1s stopped correctly after trial 16 (best at trial 4, last 12 trials within 0.3 mn). **For 1b, the
  rule was missed:** it was already satisfied after trial 14 (best at trial 2), but trials 15-18 still ran. None of
  them improved the best, so the result is unaffected. That cost about 25 minutes.
- **Budget:** 1a 20, 1c 20, 1s 17 (early stop), 1b 19, for 76 search trials, plus 12 confirm runs. 1b's 20th trial
  was skipped at 04:41 to leave time for the confirm runs. Large-width CPU trials (1024 x 4-5) take 5-20 min against
  ~1-3 min for 512-wide nets, which made the 6-hour budget tight.
- MCP quirk: `plot_param_importances` needs Kaleido, which isn't installed on the MCP server, so importances were
  computed offline from `studies.db`.
- Helper scripts (notes only, not repo code): `state_seq/optuna/tr2.sh` runs one trial and logs it.
  `state_seq/optuna/confirm2.sh` runs the 3-seed confirm.

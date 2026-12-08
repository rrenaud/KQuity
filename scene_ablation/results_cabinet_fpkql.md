# Leave-one-cabinet-out: tournament holdout log loss

[Setup](#setup) · [Random-drop control](#random-drop-control) · [Results](#results) · [Plot](#plot)

## Setup

- Training pool: `quality_filtered/encoded/all_games.bin`, top 181,789 games (holdout games excluded), drop_prob=0.9, sym-aug, 100 leaves / 100 trees.
- Holdout: `late_tournament_games/encoded/all_games.bin` (693 games, sym-aug).
- Seeds: [0, 1, 2, 3, 4]. Baseline log loss: 0.56695, 0.56642, 0.56702, 0.56615, 0.56686 (mean 0.56668).
- Unmapped training games: 0.
- All deltas are in milli-nats (log loss x 1000), paired by seed. **Negative = removing the group lowers tournament loss, i.e. its data hurts.**

## Random-drop control

| games dropped | mean delta | std across seeds |
|---:|---:|---:|
| 909 | +0.256 | 0.493 |
| 1,818 | +0.126 | 0.325 |
| 3,636 | +0.176 | 0.387 |
| 6,363 | +0.068 | 0.582 |
| 23,633 | +0.175 | 0.310 |

## Results

Sorted by `excess` (delta minus size-matched random-drop delta). Top rows are the cabinets whose data hurts tournament loss the most.

| cabinet | train games | holdout games in scene | delta | se | rand | excess | d_in | d_out |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fpkql (all cabinets) | 27,329 | 59 | -0.437 | 0.075 | +0.198 | **-0.635** | +0.531 | -0.519 |
| fpkql except kqfpddr | 22,972 | 59 | -0.292 | 0.174 | +0.171 | **-0.463** | -0.046 | -0.313 |
| fpkql except kqagg | 21,023 | 59 | -0.233 | 0.175 | +0.159 | **-0.392** | -0.362 | -0.222 |
| fpkql except kqfpr | 23,977 | 59 | -0.179 | 0.214 | +0.177 | **-0.356** | +0.857 | -0.267 |
| fpkql except fpabs | 26,420 | 59 | -0.119 | 0.241 | +0.193 | **-0.312** | +1.203 | -0.232 |
| fpkql except kqfpddm | 21,237 | 59 | -0.142 | 0.184 | +0.160 | **-0.302** | +0.285 | -0.178 |
| fpkql/kqntx | 6,246 | 59 | -0.151 | 0.157 | +0.073 | **-0.224** | -0.047 | -0.160 |
| fpkql/fpabs | 909 | 59 | +0.113 | 0.136 | +0.256 | **-0.143** | +0.155 | +0.109 |
| fpkql/kqfpddm | 6,092 | 59 | -0.039 | 0.217 | +0.079 | **-0.118** | +0.065 | -0.048 |
| fpkql except kqntx | 21,083 | 59 | +0.052 | 0.241 | +0.160 | **-0.107** | +1.681 | -0.086 |
| fpkql/kqfpddr | 4,357 | 59 | +0.068 | 0.127 | +0.147 | **-0.079** | +0.788 | +0.007 |
| fpkql/kqfpr | 3,352 | 59 | +0.127 | 0.055 | +0.168 | **-0.041** | +0.733 | +0.076 |
| fpkql/kqagg | 6,306 | 59 | +0.265 | 0.237 | +0.071 | **+0.195** | +1.263 | +0.180 |

## Plot

![cabinet ablation](results_cabinet_fpkql.png)

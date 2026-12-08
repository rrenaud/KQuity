# Leave-one-scene-out: tournament holdout log loss

[Setup](#setup) · [Random-drop control](#random-drop-control) · [Results](#results) · [Plot](#plot)

## Setup

- Training pool: `quality_filtered/encoded/all_games.bin`, top 181,789 games (holdout games excluded), drop_prob=0.9, sym-aug, 100 leaves / 100 trees.
- Holdout: `late_tournament_games/encoded/all_games.bin` (693 games, sym-aug).
- Seeds: [0, 1, 2]. Baseline log loss: 0.56695, 0.56642, 0.56702 (mean 0.56680).
- Unmapped training games: 0.
- All deltas are in milli-nats (log loss x 1000), paired by seed. **Negative = removing the group lowers tournament loss, i.e. its data hurts.**

## Random-drop control

| games dropped | mean delta | std across seeds |
|---:|---:|---:|
| 1,818 | +0.153 | 0.247 |
| 5,454 | -0.038 | 0.496 |
| 10,907 | -0.123 | 0.441 |
| 21,815 | +0.167 | 0.173 |
| 45,447 | +0.454 | 0.464 |

## Results

Sorted by `excess` (delta minus size-matched random-drop delta). Top rows are the scenes whose data hurts tournament loss the most.

| scene | train games | holdout games in scene | delta | se | rand | excess | d_in | d_out |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fpkql | 27,329 | 59 | -0.458 | 0.056 | +0.234 | **-0.692** | +0.352 | -0.527 |
| cha | 2,080 | 60 | -0.187 | 0.203 | +0.139 | **-0.326** | -0.108 | -0.194 |
| nyc | 21,131 | 44 | -0.076 | 0.347 | +0.149 | **-0.225** | -0.039 | -0.079 |
| cbus | 2,511 | 0 | -0.051 | 0.283 | +0.117 | **-0.167** | +nan | -0.051 |
| bumblebear | 1,951 | 18 | +0.010 | 0.284 | +0.146 | **-0.136** | -0.105 | +0.012 |
| dfw | 6,174 | 0 | -0.115 | 0.113 | -0.049 | **-0.066** | +nan | -0.115 |
| mpls | 15,084 | 21 | -0.043 | 0.207 | -0.012 | **-0.032** | +0.259 | -0.054 |
| indy | 2,058 | 0 | +0.135 | 0.312 | +0.140 | **-0.005** | +nan | +0.135 |
| cin | 1,482 | 0 | +0.124 | 0.209 | +0.125 | **-0.001** | +nan | +0.124 |
| jax | 6,378 | 15 | +0.018 | 0.274 | -0.052 | **+0.070** | +0.342 | +0.012 |
| kqpdx | 25,702 | 64 | +0.325 | 0.088 | +0.214 | **+0.111** | +1.826 | +0.175 |
| mad | 1,219 | 0 | +0.224 | 0.037 | +0.103 | **+0.122** | +nan | +0.224 |
| sfl | 8,719 | 22 | +0.092 | 0.080 | -0.089 | **+0.181** | +0.220 | +0.087 |
| slc | 7,717 | 66 | +0.129 | 0.213 | -0.073 | **+0.202** | +0.142 | +0.128 |
| sea | 6,121 | 44 | +0.175 | 0.253 | -0.048 | **+0.224** | -0.295 | +0.210 |
| bmore | 9,039 | 130 | +0.133 | 0.430 | -0.094 | **+0.226** | +0.247 | +0.106 |
| sf | 20,991 | 81 | +0.534 | 0.239 | +0.145 | **+0.389** | +1.210 | +0.425 |
| chi | 13,748 | 69 | +0.462 | 0.079 | -0.047 | **+0.509** | +0.245 | +0.485 |

## Plot

![scene ablation](results_scene.png)

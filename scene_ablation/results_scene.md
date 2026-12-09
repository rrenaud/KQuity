# Leave-one-scene-out: tournament holdout log loss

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
| 1,818 | +0.259 | 0.242 |
| 5,454 | +0.167 | 0.487 |
| 10,907 | +0.048 | 0.423 |
| 21,815 | +0.291 | 0.233 |
| 45,447 | +0.464 | 0.347 |

## Results

Sorted by `excess` (delta minus size-matched random-drop delta). Top rows are the scenes whose data hurts tournament loss the most.

| scene | train games | holdout games in scene | delta | se | rand | excess | d_in | d_out |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fpkql | 27,329 | 59 | -0.437 | 0.075 | +0.331 | **-0.768** | +0.531 | -0.519 |
| cha | 2,080 | 60 | -0.187 | 0.203 | +0.252 | **-0.439** | -0.108 | -0.194 |
| nyc | 21,131 | 44 | -0.076 | 0.347 | +0.276 | **-0.352** | -0.039 | -0.079 |
| cbus | 2,511 | 0 | -0.051 | 0.283 | +0.241 | **-0.292** | +nan | -0.051 |
| dfw | 6,174 | 0 | -0.115 | 0.113 | +0.151 | **-0.266** | +nan | -0.115 |
| bumblebear | 1,951 | 18 | +0.010 | 0.284 | +0.255 | **-0.246** | -0.105 | +0.012 |
| mpls | 15,084 | 21 | -0.043 | 0.207 | +0.141 | **-0.184** | +0.259 | -0.054 |
| jax | 6,378 | 15 | +0.018 | 0.274 | +0.147 | **-0.129** | +0.342 | +0.012 |
| indy | 2,058 | 0 | +0.135 | 0.312 | +0.253 | **-0.118** | +nan | +0.135 |
| cin | 1,482 | 0 | +0.124 | 0.209 | +0.211 | **-0.087** | +nan | +0.124 |
| kqpdx | 25,702 | 64 | +0.313 | 0.126 | +0.319 | **-0.006** | +2.271 | +0.117 |
| sfl | 8,719 | 22 | +0.092 | 0.080 | +0.096 | **-0.003** | +0.220 | +0.087 |
| slc | 7,717 | 66 | +0.129 | 0.213 | +0.118 | **+0.011** | +0.142 | +0.128 |
| sea | 6,121 | 44 | +0.175 | 0.253 | +0.153 | **+0.023** | -0.295 | +0.210 |
| bmore | 9,039 | 130 | +0.133 | 0.430 | +0.089 | **+0.044** | +0.247 | +0.106 |
| mad | 1,219 | 0 | +0.224 | 0.037 | +0.173 | **+0.051** | +nan | +0.224 |
| sf | 20,991 | 81 | +0.700 | 0.195 | +0.273 | **+0.428** | +1.681 | +0.542 |
| chi | 13,748 | 69 | +0.633 | 0.171 | +0.111 | **+0.522** | +0.345 | +0.665 |

## Plot

![scene ablation](results_scene.png)

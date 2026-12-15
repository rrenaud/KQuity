# Three-seed run (cloud, 2026-12-15): cb54, cb56, cb58, cb58t vs catboost_599

[Setup](#setup) · [Log loss](#log-loss) · [Martingale](#martingale) · [Lobby-level hypothesis](#lobby-level-hypothesis) · [Decision](#decision) · [Caveats](#caveats)

## Setup

- 4-core, 15 GB container. One `run.py --models cb54,cb56,cb58,cb58t --threads 4 --seed {0,1,2}` invocation per seed, about 50 minutes each. `run.py` is unchanged.
- `run.py --check` printed **0.508112** (parity with the Rust materializer).
- Cross-seed tables come from the new `analyze.py`. Full output is in [results/summary_3seeds.md](results/summary_3seeds.md); per-seed `results.json` files are in `results/seed{0,1,2}/`.
- Best iteration was 552–599 for every model, so several hit the 600-tree cap, as catboost_599 did.

Δ is the per-game log loss difference (event losses averaged within a game, then over games), with game-level SE. Each Δ is the seed mean, with (min..max) over the 3 seeds. Rated share: tournament 55%, competitive 15%, casual 0.5% (53 games).

## Log loss

### vs pref599

| Set | pref599 | cb54 | cb56 | cb58 | cb58t | SE (cb56) |
|---|---:|---|---|---|---|---:|
| tournament | 0.5081 | +0.0002 (+0.0001..+0.0002) | **−0.0259 (−0.0261..−0.0257)** | −0.0250 (−0.0252..−0.0247) | −0.0249 (−0.0252..−0.0247) | 0.0016 |
| competitive | 0.5362 | +0.0000 (−0.0001..+0.0002) | **−0.0051 (−0.0053..−0.0049)** | −0.0048 (−0.0048..−0.0047) | −0.0049 (−0.0050..−0.0047) | 0.0008 |
| casual | 0.5333 | +0.0002 (−0.0007..+0.0014) | +0.0005 (−0.0002..+0.0014) | +0.0007 (+0.0001..+0.0013) | +0.0008 (+0.0004..+0.0014) | 0.0002 |
| late tourn 2026 wide | 0.5175 | +0.0004 (+0.0003..+0.0005) | **−0.0163 (−0.0170..−0.0156)** | −0.0152 | −0.0133 | 0.0043 |

On rated games: cb56 −0.0476 (tournament), −0.0358 (competitive), −0.0258 (late tourn).

### Absolute skill vs cb56 (paired, per game)

| Set | cb58 − cb56 | SE | cb58t − cb56 | SE |
|---|---|---:|---|---:|
| tournament | +0.0009 (+0.0005..+0.0014) | 0.0003 | +0.0010 (+0.0005..+0.0014) | 0.0004 |
| tournament, rated | +0.0014 (+0.0008..+0.0024) | 0.0005 | +0.0016 (+0.0008..+0.0023) | 0.0007 |
| competitive | +0.0003 (+0.0002..+0.0004) | 0.0001 | +0.0002 (−0.0001..+0.0004) | 0.0002 |
| competitive, rated | +0.0014 (+0.0011..+0.0020) | 0.0008 | +0.0006 (−0.0010..+0.0021) | 0.0012 |
| late tourn 2026 wide | +0.0011 | 0.0008 | +0.0030 | 0.0014 |

cb58 and cb58t are slightly **worse** than cb56 on every holdout. On tournament games the gap is about 3 SE and holds for every seed. The extra features get real importance (lobby_mu 0.8, blue_mu/gold_mu 1.0–1.2) but do not generalize to 2026 games.

### Hidden (skill features NaN) vs cb54

| Set | cb56_hidden − cb54 | cb58_hidden − cb54 | cb58t_hidden − cb54 |
|---|---:|---:|---:|
| tournament | +0.0006 | +0.0007 | +0.0008 |
| competitive | +0.0004 | +0.0005 | +0.0005 |
| late tourn 2026 wide | +0.0004 | +0.0006 | +0.0007 |

All are within the ~0.001 bar.

### Task 1: reproduction

- cb56 reproduces the first run: tournament −0.0259 vs −0.0262; competitive −0.0051 vs −0.0056.
- cb54 matches pref599 within 0.0002 on tournament and competitive games.
- **Exceptions:** cb54 on late tourn wide is +0.0004 ± 0.0002, and on casual the seeds range from −0.0007 to +0.0014 (seed 0 is +0.0014 ± 0.0002). On casual, run-to-run noise from the Python state sample and the seed alone is larger than the doc's 0.0003 tolerance. The 3-seed casual mean (+0.0002) is within it.

## Martingale

R averaged over seeds; 95% game-bootstrap CI from seed 0.

| Set | pref599 | cb54 | cb56 | cb58 | cb58t |
|---|---|---|---|---|---|
| tournament | 1.042 [1.028, 1.057] | 1.041 | **1.015** [1.005, 1.036] | 1.008 | 1.007 |
| competitive | 1.091 [1.077, 1.107] | 1.092 | **1.069** [1.050, 1.081] | 1.062 | 1.058 |
| casual | 0.875 [0.861, 0.887] | 0.872 | 0.856 | 0.847 | 0.847 |
| late tourn 2026 wide | 1.082 [1.036, 1.126] | 1.084 | **1.044** [1.001, 1.094] | 1.039 | 1.041 |

- **cb56 vs pref599 counts as a martingale improvement**, because its log loss is also better:
  - R moves toward 1 on tournament and competitive games.
  - Lag-1 step correlation moves from −0.0475 to −0.0433 (tournament).
  - On tournament rated games, drift near 50% shrinks from roughly +8/−13 to +4/−10 (×1e-4).
- **cb58 and cb58t's lower R does not count**: their log loss is worse than cb56's, which is the smoothing pattern the decision rules warn about.
- **Casual moves away from 1 for every skill model** (0.875 → 0.85). The casual momentum is not addressed.

## Lobby-level hypothesis

Task 3 asked whether R rises with lobby level. It does not. R by lobby_mu tercile among rated games (low → high):

| Set | pref599 t0 / t1 / t2 | cb56 t0 / t1 / t2 |
|---|---|---|
| tournament | 1.017 / **1.052** / 1.028 | 0.985 / 1.036 / 0.998 |
| competitive | 1.097 / **1.163** / 1.098 | 1.072 / 1.146 / 1.074 |
| late tourn 2026 wide | **1.138** / 1.075 / 1.071 | 1.078 / 1.030 / 1.037 |

- The pattern is not monotone: the middle tercile is highest on tournament and competitive games, the low tercile on late tourn, and the bootstrap CIs (±0.03–0.07) overlap.
- Binned drift near 50% (pref599, tournament, ×1e-4) for p in .40–.50 / .50–.60:
  - t0: +9.6 / −16.4
  - t1: +7.1 / −13.3
  - t2: +8.4 / −9.8

  The mean reversion is present in every tercile and, if anything, weakest in the strongest lobbies. Competitive is noisier (±4) and shows no ordering either.
- Adding the absolute level (cb58, cb58t) does not flatten R across terciles: every tercile shifts down by about the same 0.01.

So the overreaction near 50% among tournament and competitive games is not a strong-lobby effect. The tournament/competitive versus casual split is between populations, and lobby skill within the rated population does not explain it. Per the decision rule, **Task 5 was not run**. Signals that could separate the populations would need new data: the game-quality classifier score, and the cabinet or scene.

## Decision

- **cb56 beats pref599 and cb54.** On tournament it gains −0.0259 (seed spread 0.0004, 2 SE 0.0032); on competitive −0.0051 (spread 0.0004, 2 SE 0.0016). Its martingale gain comes with better log loss.
- **cb58 and cb58t do not beat cb56.** They are worse on both sets.
- **Recommended model: cb56**, saved as [`cb56_seed1.cbm`](cb56_seed1.cbm). It is P(blue wins) with 56 features: catboost_599's 54, then `skill_logit_blue` and `known_seats`, both NaN when unrated. Seed 1 is the best seed on tournament (−0.0261) and middle on competitive (−0.0052), but the seeds are within noise of each other.
- `current_preferred_model.mdl` is not touched. Note that it points to the 52-feature LightGBM, not the catboost family.

## Caveats

- The 2026 holdouts informed earlier choices, including the first run's cb56 result, so this is not an untouched final test.
- R CIs are from seed 0's game bootstrap. Drift SEs treat steps as independent and are overconfident.
- Terciles are computed within each holdout's rated games, so tercile boundaries differ between sets.
- Casual rated slice: 53 games, so its Δ is not informative.

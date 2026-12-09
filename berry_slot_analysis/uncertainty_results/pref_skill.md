# Berry-hole preference by drone skill (Twilight, Dusk)

[Setup](#setup) · [Coverage](#coverage) · [pid = position_id check](#pid--position_id-check) · [Findings](#findings) · [Tables](#tables) · [Caveats](#caveats)

## Setup

- Data: quality-filtered `all_games.bin`, Twilight and Dusk games. Each berryDeposit is a decision among the team's open holes (`berry_slots.collect`).
- Preference index for a hole = times chosen / times expected if the drone picked uniformly among the open holes (1.0 means no preference).
- Skill: the depositing drone's KQTrueSkill **pregame drone mu**. The production Weng-Lin rater is replayed over KQTrueSkill's checked-in corpus, and each (game, user) rating is recorded before that game updates it. A deposit is joined to its user through HiveMind usergame on (game_id, position_id = codec pid). Only drones with at least 20 earlier drone games are kept.
- Groups: the top and bottom 25% of mu, with cut points computed per map over decisions. On Twilight, top means mu >= 0.420 and bottom means mu <= -0.143. On Dusk the cut points are 0.429 and -0.130.
- Intervals: game-level Poisson bootstrap (B=500, seed 7), the same as `uncertainty.py`. The top-minus-bottom difference uses the same bootstrap weights. A **bold** difference means its 95% interval excludes 0.
- Script: `berry_slot_analysis/pref_skill.py`. Rows are in `pref_skill.json`, with the script text in `meta`.
- Hole labels: column c1 is nearest the screen edge, and row r1 is the highest hole in its column.

## Coverage

| map | all decisions (games) | depositor logged in | rated drone | rated, n_games >= 20 |
|---|---|---|---|---|
| Twilight | 529,713 (34,796) | 80,269 (8,158) | 77,344 (7,538) | 74,583 (7,494) |
| Dusk | 395,651 (41,996) | 56,919 (8,974) | 54,017 (8,170) | 50,953 (8,000) |

About 14% of decisions have a rated depositor. Logging in is the binding constraint; once a depositor is logged in, the rating join loses little. The top quartile on Twilight has 160 distinct drones and the bottom quartile has 323. On Dusk the counts are 156 and 314.

## pid = position_id check

- **Code:** the encoder writes `payload = (hole_index << 4) | int(vals[2])`, where vals[2] is the raw position id from the berryDeposit event. `BerryDepositEvent` in preprocess.py reads the same field as `position_id`. Decoding `payload & 0xF` therefore returns it unchanged.
- **Data:**
  - For 158,200 seats in 19,775 Twilight/Dusk games found in KQTrueSkill's `seat_roles.parquet`, the codec's per-pid deposit count equals `seat_roles.berries` for **100%** of seats. With the team mapping swapped (pid +/- 1), only 32% match.
  - None of the 925,364 decisions come from positions 1 or 2 (the queens).
  - No rated drone seat belongs to a user that the rating stream lists as queen in that game.

## Findings

1. **Twilight, top-row holes:** compared with bottom-quartile drones, top-quartile drones fill the outer top hole **c1r1** much more often (2.07 vs 1.46, difference +0.61 [0.50, 0.72]). They fill the inner top holes **c2r1** (2.53 vs 3.50, -0.98 [-1.16, -0.81]) and **c3r1** (2.44 vs 2.81, -0.37 [-0.51, -0.22]) less often. Low-skill drones concentrate on c2r1. Restricting to choice-rich decisions (n_open >= 6) makes the c1r1 gap larger (+0.76).
2. **Dusk:** top drones over-use **c4r1** (5.51 vs 4.21, +1.30 [1.00, 1.59]), **c5r1** (1.83 vs 1.11, +0.73) and **c4r3** (+0.34). Bottom drones over-use **c2r1** (3.31 vs 2.60, -0.72 [-0.90, -0.53]), c2r3 and c3r1.
3. On both maps, most of the 12 per-hole differences exclude 0: 10/12 on Twilight and 10/12 on Dusk with all decisions. The skill effect is a real reshuffling of where drones go, not noise. The largest effects are on the high-traffic top-row holes.

## Tables


### Twilight, all decisions

| hole | top 25% | bottom 25% | top - bottom | n (top / bottom) |
|---|---|---|---|---|
| 0 c1r3 | 0.46 [0.45, 0.49] | 0.42 [0.40, 0.44] | **0.05 [0.02, 0.08]** | 1148 / 987 |
| 1 c1r2 | 1.34 [1.28, 1.39] | 1.20 [1.15, 1.25] | **0.14 [0.06, 0.21]** | 1720 / 1632 |
| 2 c1r1 | 2.07 [1.98, 2.17] | 1.46 [1.39, 1.53] | **0.61 [0.50, 0.72]** | 1986 / 1670 |
| 3 c2r4 | 0.53 [0.51, 0.55] | 0.48 [0.46, 0.51] | **0.05 [0.01, 0.08]** | 1306 / 1133 |
| 4 c2r3 | 0.55 [0.53, 0.57] | 0.46 [0.44, 0.48] | **0.09 [0.06, 0.12]** | 1259 / 1035 |
| 5 c2r2 | 0.99 [0.96, 1.03] | 0.95 [0.91, 0.99] | 0.04 [-0.02, 0.10] | 1521 / 1511 |
| 6 c2r1 | 2.53 [2.42, 2.64] | 3.50 [3.38, 3.64] | **-0.98 [-1.16, -0.81]** | 1771 / 2271 |
| 7 c3r5 | 0.84 [0.80, 0.87] | 0.94 [0.90, 0.97] | **-0.10 [-0.15, -0.05]** | 1502 / 1619 |
| 8 c3r4 | 1.02 [0.97, 1.07] | 1.28 [1.22, 1.32] | **-0.26 [-0.32, -0.19]** | 1484 / 1815 |
| 9 c3r3 | 0.97 [0.93, 1.00] | 0.79 [0.75, 0.82] | **0.18 [0.12, 0.22]** | 1566 / 1308 |
| 10 c3r2 | 1.14 [1.10, 1.18] | 1.09 [1.05, 1.14] | 0.04 [-0.02, 0.11] | 1529 / 1509 |
| 11 c3r1 | 2.44 [2.33, 2.56] | 2.81 [2.69, 2.92] | **-0.37 [-0.51, -0.22]** | 1856 / 2156 |

### Twilight, n_open >= 6

| hole | top 25% | bottom 25% | top - bottom | n (top / bottom) |
|---|---|---|---|---|
| 0 c1r3 | 0.30 [0.27, 0.32] | 0.29 [0.27, 0.32] | 0.01 [-0.03, 0.04] | 405 / 425 |
| 1 c1r2 | 1.33 [1.26, 1.38] | 1.18 [1.13, 1.24] | **0.14 [0.05, 0.22]** | 1340 / 1318 |
| 2 c1r1 | 2.32 [2.23, 2.44] | 1.57 [1.48, 1.64] | **0.76 [0.64, 0.90]** | 1717 / 1445 |
| 3 c2r4 | 0.36 [0.33, 0.38] | 0.33 [0.31, 0.36] | 0.02 [-0.02, 0.07] | 483 / 486 |
| 4 c2r3 | 0.29 [0.26, 0.32] | 0.22 [0.20, 0.25] | **0.07 [0.03, 0.10]** | 400 / 328 |
| 5 c2r2 | 0.86 [0.82, 0.90] | 0.83 [0.78, 0.87] | 0.03 [-0.03, 0.10] | 1013 / 1059 |
| 6 c2r1 | 2.65 [2.54, 2.76] | 3.59 [3.47, 3.72] | **-0.95 [-1.13, -0.78]** | 1645 / 2199 |
| 7 c3r5 | 0.77 [0.72, 0.81] | 0.86 [0.81, 0.90] | **-0.09 [-0.15, -0.03]** | 914 / 1076 |
| 8 c3r4 | 1.01 [0.95, 1.06] | 1.27 [1.21, 1.33] | **-0.26 [-0.35, -0.17]** | 1030 / 1367 |
| 9 c3r3 | 0.85 [0.80, 0.90] | 0.64 [0.61, 0.69] | **0.20 [0.13, 0.26]** | 979 / 817 |
| 10 c3r2 | 1.05 [1.00, 1.10] | 1.04 [0.99, 1.09] | 0.00 [-0.07, 0.08] | 1093 / 1190 |
| 11 c3r1 | 2.54 [2.43, 2.66] | 2.91 [2.79, 3.02] | **-0.36 [-0.52, -0.21]** | 1678 / 2043 |

### Dusk, all decisions

| hole | top 25% | bottom 25% | top - bottom | n (top / bottom) |
|---|---|---|---|---|
| 0 c1r2 | 0.56 [0.52, 0.59] | 0.56 [0.53, 0.59] | -0.01 [-0.06, 0.04] | 785 / 765 |
| 1 c1r1 | 0.72 [0.68, 0.76] | 0.67 [0.63, 0.71] | 0.05 [-0.00, 0.11] | 851 / 796 |
| 2 c2r3 | 0.71 [0.67, 0.75] | 0.92 [0.87, 0.98] | **-0.21 [-0.28, -0.15]** | 862 / 1068 |
| 3 c2r2 | 0.41 [0.39, 0.44] | 0.53 [0.49, 0.56] | **-0.11 [-0.15, -0.07]** | 593 / 693 |
| 4 c2r1 | 2.60 [2.47, 2.72] | 3.31 [3.18, 3.46] | **-0.71 [-0.90, -0.53]** | 1340 / 1684 |
| 5 c3r2 | 0.64 [0.61, 0.68] | 0.74 [0.70, 0.78] | **-0.10 [-0.15, -0.05]** | 829 / 925 |
| 6 c3r1 | 1.45 [1.38, 1.52] | 1.65 [1.57, 1.72] | **-0.20 [-0.30, -0.10]** | 1208 / 1331 |
| 7 c4r3 | 1.18 [1.12, 1.23] | 0.83 [0.79, 0.88] | **0.34 [0.27, 0.41]** | 1266 / 981 |
| 8 c4r2 | 0.61 [0.58, 0.65] | 0.76 [0.72, 0.80] | **-0.15 [-0.19, -0.10]** | 810 / 950 |
| 9 c4r1 | 5.51 [5.31, 5.72] | 4.21 [4.01, 4.39] | **1.30 [1.00, 1.59]** | 1876 / 1747 |
| 10 c5r2 | 0.68 [0.65, 0.72] | 0.57 [0.54, 0.60] | **0.12 [0.07, 0.16]** | 919 / 783 |
| 11 c5r1 | 1.83 [1.76, 1.92] | 1.10 [1.05, 1.16] | **0.73 [0.64, 0.83]** | 1404 / 1017 |

### Dusk, n_open >= 6

| hole | top 25% | bottom 25% | top - bottom | n (top / bottom) |
|---|---|---|---|---|
| 0 c1r2 | 0.46 [0.42, 0.50] | 0.44 [0.40, 0.48] | 0.01 [-0.04, 0.07] | 433 / 434 |
| 1 c1r1 | 0.68 [0.64, 0.73] | 0.62 [0.57, 0.66] | 0.07 [-0.00, 0.14] | 631 / 569 |
| 2 c2r3 | 0.61 [0.56, 0.66] | 0.85 [0.79, 0.91] | **-0.24 [-0.32, -0.17]** | 550 / 764 |
| 3 c2r2 | 0.23 [0.20, 0.25] | 0.40 [0.36, 0.44] | **-0.18 [-0.23, -0.12]** | 219 / 386 |
| 4 c2r1 | 2.67 [2.55, 2.79] | 3.44 [3.31, 3.59] | **-0.77 [-0.95, -0.60]** | 1294 / 1645 |
| 5 c3r2 | 0.50 [0.46, 0.54] | 0.59 [0.54, 0.63] | **-0.09 [-0.15, -0.03]** | 473 / 566 |
| 6 c3r1 | 1.46 [1.39, 1.53] | 1.67 [1.60, 1.75] | **-0.22 [-0.33, -0.10]** | 1069 / 1207 |
| 7 c4r3 | 1.18 [1.11, 1.24] | 0.77 [0.72, 0.83] | **0.41 [0.32, 0.49]** | 1000 / 701 |
| 8 c4r2 | 0.42 [0.39, 0.47] | 0.70 [0.65, 0.75] | **-0.27 [-0.33, -0.21]** | 406 / 649 |
| 9 c4r1 | 5.64 [5.45, 5.84] | 4.38 [4.19, 4.55] | **1.26 [0.98, 1.55]** | 1857 / 1716 |
| 10 c5r2 | 0.49 [0.45, 0.54] | 0.40 [0.36, 0.43] | **0.09 [0.04, 0.15]** | 481 / 399 |
| 11 c5r1 | 1.89 [1.81, 1.97] | 1.15 [1.09, 1.22] | **0.74 [0.64, 0.85]** | 1280 / 893 |

## Caveats

- The intervals resample games, not players. The top quartile is concentrated: on Twilight, 10 drones make 52% of its decisions and one drone makes 12%. With those 10 drones removed, the Twilight top-group c1r1 index drops from 2.07 to 1.84, which is still well above the bottom group's 1.46. The c2r1 index barely moves (2.53 to 2.62, against 3.51). The direction holds, but part of the gap reflects a few prolific players' habits. A player-clustered bootstrap would give wider intervals.
- Skill is confounded with context. Strong drones play with strong teammates and in tighter games, so the set of open holes and the game state differ between groups. The preference index conditions only on the open set.
- Rated games are those with at least one logged-in player, about 14% of quality-filtered decisions. They may not represent anonymous play.

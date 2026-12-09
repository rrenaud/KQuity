# How hard is each berry slot to run? (focus: Dusk and Twilight)

[Data and caveats](#data-and-caveats) · [Slot naming](#slot-naming) · [Map-level summary](#map-level-summary) · [Twilight](#twilight) · [Dusk](#dusk) · [Do skilled drones choose differently?](#do-skilled-drones-choose-differently) · [Rerunning on the full data](#rerunning-on-the-full-data)

Script: [`berry_slots.py`](berry_slots.py). Outputs for the benchmark run: [`benchmark_results/`](benchmark_results/).

## Data and caveats

- **Data:** the 2,990 complete benchmark games in `tests/benchmark_events_*.csv.gz` (Day 1,125, Night 667, Dusk 614, Twilight 584). The large quality-filtered and logged-in datasets were not available where this run was done. These are mostly casual games: only 367 have no bots on either team, and none have player names.
- **Small samples:** a team reaches 11/12 berries in 130 Dusk team-games and 260 Twilight team-games. Per-slot last-hole numbers rest on 0–72 events each. Map-level numbers are solid; per-slot last-hole numbers are suggestive. Figures gray out slots with fewer than 10 last-hole events.
- **Skill:** these games have no ratings or logins, so the skill split uses weak proxies (see [below](#do-skilled-drones-choose-differently)).

## Slot naming

Slots are named in the **left-side team's view**. The right side is the mirror image, and both teams use the same canonical index. `cN` is the column, counted from the outermost column (c1) toward the map center. `rN` is the row within that column, counted from the top (r1 is the highest hole).

- **Twilight** (3 columns of 3/4/5 holes): c1 = 3 outer holes, c2 = 4 middle holes, c3 = 5 inner holes.
- **Dusk** (hex, 5 columns of 2/3/2/3/2 holes): c1 and c5 are the side pairs, c2 and c4 are the 3-hole columns, c3 is the center pair.

## Map-level summary

"Last hole" means a team has 11 of 12 slots filled. Wait time runs from the 11th fill to the 12th fill, and is censored at game end; medians are Kaplan–Meier estimates. Intervals are 95% bootstraps over games.

| map | team reaches 11 | last hole: median open (s) | last hole: team loses | kick-ins / game | opponent kick-ins / game | last hole filled by opponent kick |
|---|---|---|---|---|---|---|
| Day | 23% | 6.9 (6.1–7.8) | 25% (23–28) | 0.09 | 0.07 | 0.4% |
| Night | 13% | 9.1 (6.5–11.1) | 22% (17–27) | 0.16 | 0.11 | 0.6% |
| **Dusk** | 11% | **8.6 (7.0–10.7)** | 21% (15–27) | **0.28** | 0.14 | **2.3%** |
| **Twilight** | 22% | **8.6 (7.8–9.4)** | 25% (20–29) | **0.69** | **0.38** | 1.5% |

- **The last hole stays open about 1.7 s longer on Dusk and Twilight than on Day.** For Twilight the interval excludes Day's; for Dusk the intervals overlap.
- **Kick-ins are where these maps differ most.** Twilight has 8× Day's kick-in rate and Dusk has 3×. Kicks come from queens and workers in roughly equal numbers (373 vs 406 over all maps). About half are by the opposing team, which helps the slot's owner.
- **Losing while sitting at 11 happens about 21–25% of the time on every map.** On Twilight and Day, ~60% of those losses are to the opponent's own economic win (a berry race). On Dusk the split is 44% economic and 37% military.
- After reaching 11, a team wins on berries in ~63% of cases, wins another way in 11–16%, and loses in the rest. This is nearly identical across maps.

## Twilight

![Twilight slots](benchmark_results/slots_map_twilight.png)

- **The bottom holes are the hard ones.** The last open hole is the bottom of the middle column (c2r4) in 28% of cases. The bottom two outer holes (c1r2, c1r3) are last in 29% combined, and the lower inner holes (c3r3, c3r4) in 23%. The top holes (c2r1, c2r2, c3r1, c3r2) are almost never last.
- **Bottom holes also stay open longest as last holes:** median 11 s for c1r3 and ~10 s for c2r3 and c3r4, versus 5 s for c3r5.
- **The loss rate as the last hole is flat by column:** c1 26%, c2 21%, c3 28% (n = 85/95/80). We can't tell slots apart on loss rate with this sample.
- **Kick-ins concentrate in the inner column (c3).** Its middle hole c3r3 gets 78 kicks (44 by opponents), the most of any slot on any map. c3r2 gets 52 and c2r4 gets 44. Expect inner-column holes to fill by accident, from either team.
- **First deposits go to the top:** c2r1 31%, c3r1 30%, then c3r4 16% and c1r1 12%.

## Dusk

![Dusk slots](benchmark_results/slots_map_dusk.png)

- **The side pairs (c1, c5) are the problem holes.** Together they account for 71% of last holes: c5r2 22%, c1r1 18%, c5r1 17%, c1r2 14%. The 3-hole columns and the center pair are rarely last.
- **The outer pair is costly.** When the last open hole is in c1 the team loses 34% (14/41); when it is in c5 it loses 12% (6/51), Fisher p = 0.012. This comparison was chosen after looking at the data, so treat it as a hypothesis for the full dataset.
- **Some last holes stay open a long time:** median 17 s at c5r1 and 15 s at c1r1 and c2r2, versus 4 s at c1r2. Each figure rests on 9–29 events.
- **The most-kicked Dusk slot is c1r1** (31 kicks, 15 by opponents), followed by c2r2 (24). Dusk's last hole is filled by an opponent kick-in in 2.3% of 11-berry states, the highest of any map.
- **First deposits go to the bottom of c2 (27%),** then the tops and bottoms of c2/c4 (13–15% each).

## Do skilled drones choose differently?

At each `berryDeposit`, the slots still open on that team are the drone's options. The **preference index** is the number of times a slot was chosen, divided by the number expected if the drone had picked uniformly among the open slots. An index of 1.0 means no preference, and >1 means the slot is chosen ahead of the alternatives. Proxies for skill:

- *runner*: the depositing worker made ≥4 deposits in that game, i.e. the team's dedicated berry runner;
- *casual*: ≤2 deposits;
- *full cab*: no bots on either team (367 games).

| Twilight | all | runner | casual | full cab | | Dusk | all | runner | casual | full cab |
|---|---|---|---|---|---|---|---|---|---|---|
| c2r1 (top middle) | 3.83 | 3.75 | 3.66 | 2.82 | | c2r3 (c2 bottom) | 2.65 | 2.28 | 2.88 | 1.85 |
| c3r1 (top inner) | 3.25 | 3.51 | 2.84 | 2.72 | | c4r3 (c4 bottom) | 1.60 | 1.35 | 1.78 | 1.14 |
| c1r1 (top outer) | 1.48 | 1.49 | 1.34 | 1.15 | | c2r1 (c2 top) | 1.60 | 1.63 | 1.65 | 1.42 |
| c3r4 | 1.11 | 0.92 | 1.74 | 1.75 | | c4r1 (c4 top) | 1.53 | 1.49 | 1.55 | 1.34 |
| c3r3 | 0.62 | 0.71 | 0.47 | 0.78 | | c1r1, c1r2 (outer pair) | 0.70 | 0.71 | 0.69 | 0.64 |
| c1r3 (bottom outer) | 0.58 | 0.69 | 0.37 | 0.36 | | c5r1 | 0.74 | 0.80 | 0.78 | 0.85 |
| c2r4 (bottom middle) | 0.32 | 0.38 | 0.23 | 0.38 | | c5r2 (inner low) | 0.38 | 0.48 | 0.26 | 0.88 |

- **On Twilight, everyone prefers the top holes and avoids the bottoms.** Dedicated runners are slightly less extreme than casual drones: they take the bottom holes (c1r3, c2r3, c2r4) about 1.5–2× as often relative to chance. That fits a runner who has to fill everything eventually, rather than a different strategy.
- **On Dusk, everyone prefers the bottom of c2, then the ends of c2/c4,** and avoids the side pairs. In full-cab games c5r2 is close to neutral (0.88 vs 0.26 for casual drones), which hints that better players fill the inner pair earlier. Full-cab games are only 367 of the 2,990, so this is not established.
- **These proxies mostly measure role, not skill.** Answering the "high-skill drone" question properly needs per-player ratings (`--skill-csv`) or logged-in or tournament games.

## Rerunning on the full data

```
python berry_slot_analysis/berry_slots.py --bin quality_filtered/encoded/all_games.bin --out-dir berry_slot_analysis/qf_results
python berry_slot_analysis/berry_slots.py --bin logged_in_games/encoded/all_games.bin \
    --skill-csv pregame_ratings.csv --out-dir berry_slot_analysis/li_results   # columns: game_id,pid,skill
```

With `--skill-csv` (for example KQTrueSkill pregame μ, from `temporal_quality/cache/pregame_ratings.parquet` exported to CSV with a `pid` column), the slot tables gain `pref_skill_top25` / `pref_skill_bot25` columns, which compare the top and bottom quartiles of rated drones on the same option sets.

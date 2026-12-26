# Failed experiment: tournament team inputs for the player intent GRU

[Summary](#summary) · [Question](#question) · [Earlier related work](#earlier-related-work) · [Setup](#setup) · [Team data](#team-data) · [Variants](#variants) · [Results](#results) · [Why it failed](#why-it-failed) · [Caveats](#caveats) · [Conclusion](#conclusion) · [Files and reproduction](#files-and-reproduction)

Runs on 2026-12-26 (Pacific), fold 0, branch `queen-intent`. Code: `build_team_context.py`, `player_style.py` (`+team`, `+tname`, `+fam`, `+tstr`). Artifact: https://claude.ai/artifact/6XpN1wR15e7sBxkBnbWPYS

## Summary

Seven variants added tournament team information to the main player model. **None is worth keeping.** Every change in held-out normalized cross-entropy (NCE) is below 0.0005. The only consistent gain is from roster familiarity on tournament games, about 0.0002, a sixth of the last change we kept.

| Model (all on top of the base) | Workers all | Workers, team games | Queens, team games | Verdict |
|---|---|---|---|---|
| `+fam`: roster familiarity | +0.000 [−0.003, +0.003] | **−0.023** [−0.030, −0.016] | **−0.014** [−0.024, −0.003] | small gain on team games only |
| `+team`: vector per (tournament, team name) | +0.013 [+0.009, +0.018] | +0.013 [−0.003, +0.026] | +0.022 [−0.005, +0.048] | worse |
| `+tname`: vector per team name | +0.001 [−0.004, +0.005] | −0.011 [−0.026, +0.003] | −0.006 [−0.031, +0.019] | no effect |
| `+tstr`: tiered drone min/max strength | +0.016 [+0.015, +0.018] | +0.012 [+0.009, +0.016] | +0.005 [−0.001, +0.010] | worse |
| `+team+fam` | +0.017 [+0.012, +0.022] | +0.007 [−0.007, +0.021] | +0.029 [+0.002, +0.055] | worse |
| `+tname+fam` | −0.008 [−0.013, −0.003] | **−0.025** [−0.040, −0.011] | −0.009 [−0.034, +0.017] | ≈ `+fam` |
| `+team+fam+tstr` | +0.012 [+0.008, +0.017] | +0.008 [−0.007, +0.022] | +0.039 [+0.012, +0.064] | worse |
| *for scale: `+forms+wd8+anonsc` vs `+head+seat` (kept)* | −0.056 | −0.138 | −0.087 | |

Numbers are NCE points (NCE × 100) against the base `qw+ctx+time+head+seat+forms+wd8+anonsc`, with 95% paired game-bootstrap intervals. Negative is better. "Team games" means held-out games where at least one side is a tournament team (21.9% of games).

## Question

Players' intents in tournament play may depend on their team as well as on who they are: practised five-stacks, a team's strategy, and how much the roster has played together. The question was whether team inputs help the player intent GRU predict each player's next action, beyond the per-player vectors, the skill and scene context and the seat information it already has.

## Earlier related work

The repositories hold three earlier, related attempts. None tested team inputs for next-action prediction.

- **KQTrueSkill `scripts/team_effects.py`** (committed 2026-11-27, `209d7b86`). It asked whether team composition adds to the Weng-Lin rating for *win prediction*. It learned an online correction on top of the pregame rating probability, using:
  - `fam`: mean log(1 + games together) over teammate pairs. This is the same quantity as `fam[1]` here, counted over all logged-in HiveMind games plus tournament lineups.
  - `new_pairs`: share of pairs with fewer than 3 games together.
  - `qfam`: queen–drone pair familiarity.
  - `cross_scene`: share of pairs from different home scenes.
  - a per-player "shot calling" latent, combined by a soft maximum.

  It is closest in spirit to `+fam`. **Its results were not kept.** It writes `results/team_effects.md`, which is not in the repository or its git history, and no session transcript records the numbers. Only `results/shot_calling.csv` (2026-12-18, per-player shot-calling values) remains. It cannot be rerun as it stands: it needs `results/seat_roles.parquet`, built from the full HiveMind export, which is no longer on this machine. Since the result wasn't written down and familiarity was not adopted into the ratings, it most likely did not help much.
- **KQTrueSkill `analysis/teammate_gaps/`.** This studies who teams with whom, using a pair × event logistic null model and finding "missing" pairs, not prediction. Its lesson about leakage applies here: count shared history only from games before the one being predicted. `build_team_context.py` does that.
- **`state_seq/PLAYER_ENCODER.md`** (failure report). A shared player and *team encoder* for the win-probability model, where "team" means the five slots of a side, not a tournament team. It helped at 25k games and tied at 200k. It has the same theme: structure the network can learn from enough data on its own stops paying off.

So familiarity has now been tried twice, once for win probability (results lost) and once here for intents (tiny gain). Team identity vectors have been tried once, here.

## Setup

- **Base model:** `qw+ctx+time+head+seat+forms+wd8+anonsc` in tag `players_skdbg`. It is the player GRU with:
  - queen and worker vectors, with worker vectors per form;
  - the skill and scene context, which already includes each team's mean drone rating (`bd_mu`, `gd_mu`);
  - era, a shared worker head and seat classes;
  - scene-specific unknown-player vectors.

  Initialised from `queens_v7_skdbg/ids+ctx+time`.
- **Data:** cache `cache_scale/queens/all`, 154,058 games, the `intents_skdbg` action set.
- **Training:** each variant continues from the fitted base, with all new weights initialised to zero, for 2 epochs. Hyperparameters come from `runs/queens_search_ctx/search.json`.
- **Evaluation:** fold 0 (`game_id % 5 == 0`) held out. Each variant is paired against the base, and against its sub-variants, with a paired bootstrap over held-out games.

## Team data

`build_team_context.py` (CPU, about 20 s) writes `cache_scale/queens/all/team.npz` and `cache_scale/queens/teams.json`.

- HiveMind's `game.csv` stores team **names** per side (`blue_team`, `gold_team`), not ids.
- A tournament team is keyed by (tournament, name). The tournament comes from the first of these that has it:
  1. game.csv `tournament_id`;
  2. the KQTrueSkill corpus;
  3. another game of the same `tournament_match_id`;
  4. otherwise the cabinet plus the Pacific date (17% of team sides).
- **Coverage:** 67,431 team sides; 21.9% of cache games have one. That is 5,547 teams in 1,078 tournaments (502 of them cabinet-night keys). Fold 0 gives 3,064 teams with at least 5 training side-games.
- **Name key** (`team_name`), with case and spacing folded: 3,409 names, about 1.6 tournaments per name. In fold 0, 2,502 have at least 5 side-games. The most reused are league-night captain teams ("stephen", 56 tournaments; "guido", 38) and standing teams ("pollen count", 19).
- **Familiarity** is counted from strictly earlier games over all 1.3M HiveMind games plus the corpus. Rosters are logins after account merges, plus corpus lineups. The share of sides with a non-zero value: known seats 80%, pairs 55%, exact roster 47%, tournament-team history 20%.
- **Strength:** KQTrueSkill daily drone ratings from the day before. 58.9% of sides have at least one rated drone.

## Variants

Each per-side input enters the GRU input for both sides. It also enters each player's action prior from their own team's view: own side first, then the opponent.

- **`+team`:** a learned 8-number vector per tournament team. The "unknown" vector covers casual games and teams with fewer than 5 side-games. During training a side's team is hidden for a whole game at the player-dropout rate (6%).
- **`+tname`:** the same, keyed by team name alone, so a name reused across tournaments shares one vector.
- **`+fam`:** 4 numbers per side:
  - the share of seats with a known player;
  - the mean log1p count of earlier games together for teammate pairs;
  - the log1p count of earlier games with this exact roster;
  - the log1p count of earlier games of this tournament team.
- **`+tstr`:** 3 numbers per side: the min and max drone rating, each cut to 3 quantile tiers (exact ratings identify players), and the share of rated drones.

## Results

Held-out NCE (the base-rate entropy is in brackets):

| Model | Queens known (2.344) | Workers known (2.694) | Workers all (2.662) | Queens, team games (2.288) | Workers, team games (2.675) |
|---|---|---|---|---|---|
| base | 0.7494 | 0.5556 | 0.5518 | 0.7479 | 0.5551 |
| +fam | 0.7493 | 0.5556 | 0.5518 | 0.7478 | 0.5549 |
| +team | 0.7494 | 0.5560 | 0.5520 | 0.7482 | 0.5552 |
| +tname | 0.7493 | 0.5558 | 0.5518 | 0.7479 | 0.5550 |
| +tstr | 0.7494 | 0.5558 | 0.5520 | 0.7480 | 0.5552 |
| +team+fam | 0.7494 | 0.5559 | 0.5520 | 0.7482 | 0.5552 |
| +tname+fam | 0.7493 | 0.5557 | 0.5518 | 0.7479 | 0.5549 |
| +team+fam+tstr | 0.7495 | 0.5559 | 0.5520 | 0.7483 | 0.5552 |

Head-to-head comparisons (NCE points; negative favours the first model):

| Comparison | Workers known | Workers all | Workers, team games | Queens, team games |
|---|---|---|---|---|
| +tname vs +team | −0.017 [−0.024, −0.010] | −0.012 [−0.016, −0.009] | −0.025 [−0.035, −0.013] | −0.028 [−0.049, −0.007] |
| +tname+fam vs +team+fam | −0.022 [−0.029, −0.015] | −0.025 [−0.028, −0.021] | −0.032 [−0.042, −0.022] | −0.038 [−0.061, −0.018] |
| +tname+fam vs +fam | +0.014 [+0.006, +0.022] | −0.008 [−0.012, −0.004] | −0.002 [−0.016, +0.011] | +0.005 [−0.019, +0.027] |
| +team+fam vs +team | −0.003 [−0.008, +0.002] | +0.004 [+0.001, +0.007] | −0.006 [−0.014, +0.002] | +0.008 [−0.008, +0.022] |
| +tname+fam vs +tname | −0.008 [−0.012, −0.003] | −0.008 [−0.011, −0.006] | −0.014 [−0.020, −0.008] | −0.002 [−0.014, +0.010] |

## Why it failed

- **A team is mostly its players, and the players already have vectors.** On tournament sides 79% of seats have a known player. A team vector can only add what the five player vectors don't already hold. Keyed by tournament, a team averages about 12 cache games, so the vector mostly fits noise. It hurts known workers most (+0.033), which is where it overlaps most with player vectors.
- **The name key fixes the overfitting but finds nothing new.** It beats the tournament key in every group, because pooling a recurring team's tournaments gives enough games. Against no team vector it is a wash: it helps unknown workers slightly and costs known workers (+0.014 [+0.006, +0.022] vs `+fam`).
- **The strength tiers repeat the skill context.** The team's mean drone rating is already an input. A 3-tier min and max adds little and slightly hurts everywhere, probably by giving the model another route to identify players.
- **Familiarity is real but small.** It is the one quantity no per-player vector can hold. It helps on team games (−0.023 for workers, −0.014 for queens) and is flat overall, since casual games mostly have familiarity near the average. When a tournament-keyed team vector is present, the gain disappears, because the team's game count overlaps with the vector.
- **Next-action intents are local.** What a player does next depends mainly on the game state and the player. Team coordination shows up in *which* teammates do what together, and per-player marginal predictions capture little of it.

## Caveats

- One fold, one training seed per variant. The intervals cover held-out game sampling only, not seed variation. Differences of about 0.01 NCE points could be seed noise.
- 2 epochs continued from a fitted base. A model trained from scratch with team inputs could use them differently.
- Team names are free text. A name key merges unrelated teams with the same generic name, and splits a team that renames itself. Cabinet-night tournament keys can merge two events on one cabinet in one night.
- Familiarity counts only logged-in players and corpus lineups. Anonymous seats lower the known share and the pair counts.

## Conclusion

Keep the base `qw+ctx+time+head+seat+forms+wd8+anonsc` with no team inputs. Familiarity is the only input with a consistent sign. It is not worth adding for intents at this size. If it is ever needed (say, for a tournament-only model), use `+fam` alone or `+tname+fam`, not the tournament-keyed `+team`.

Not tried:
- familiarity as an interaction with the player vectors;
- tournament-only training;
- team inputs for the win-probability head. KQTrueSkill `team_effects.py` targeted win probability, but its result was lost and it needs the full HiveMind export to rerun.

## Files and reproduction

- `state_seq/build_team_context.py`: team, team_name, tournament, fam and tstr per game.
- `state_seq/player_style.py`: the `+team`, `+tname`, `+fam` and `+tstr` options, plus `--team-dim` (8) and `--min-team-games` (5). Team vectors are saved in `runs/players_skdbg/emb_*_f0.npz` (`t_key`, `t_emb`, `t_team_id`, `t_games`, `t_prior_q`, `t_prior_w`). Team ids map to names through `cache_scale/queens/teams.json`.
- `state_seq/scripts/players_team.sh`: gpuq `run-20261226T111627Z-1fe263439c`, 3:20–4:48 AM PST. It fit `+team`, `+fam`, `+tstr` and `+team+fam+tstr`. Its report step crashed on unrelated `replay_*` files; that is fixed, and the report was rerun with `--report-only` on CPU.
- `state_seq/scripts/players_tname.sh`: gpuq `run-20261226T170141Z-7eb8016854`, 9:02–10:07 AM PST. It fit `+tname`, `+tname+fam` and `+team+fam`.
- Both runs: git `889bd99` plus uncommitted `state_seq/*.py`. Source copies are in `runs/players_skdbg/team_src/` and `tname_src/`.
- Results: `state_seq/results_players_skdbg.{txt,json}`.

```
python state_seq/build_team_context.py
gpuq submit --experiment state-seq-queens ... -- /bin/bash state_seq/scripts/players_team.sh
gpuq submit --experiment state-seq-queens ... -- /bin/bash state_seq/scripts/players_tname.sh
```

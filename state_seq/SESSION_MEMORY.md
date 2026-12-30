# Cross-game memory for the win-probability GRU

[Summary](#summary) · [Who is standing there](#who-is-standing-there) · [Encoding](#encoding) · [Results](#results) · [How much history](#how-much-history) · [Checks and caveats](#checks-and-caveats) · [Fast trainer](#fast-trainer) · [What to try next](#what-to-try-next) · [Files](#files)

## Summary

Giving the GRU a memory of the games just played on the same cabinet lowers held-out log loss by **10.28 mn [9.60, 10.98]**
(565.71 to 555.44 mn per state, 211,896 games, 5 folds split by session), about 1% lower perplexity. No logins are used.
Nearly all of it comes from the last 3-4 games. On tournament games the effect is not established.

mn = milli-nats of log loss per state; intervals are 95% session bootstraps.

## Who is standing there

- 74% of games start within 60 s of the previous one on the cabinet. Where both games have a login on a seat, it is the
  same player 98-99.8% of the time at those gaps.
- Tournament match ids: P(same match | gap) is above .97 up to 90 s, .71 at 105-120 s, .36 at 120-150 s and .15 at 150-180 s.
- Within a match, teams kept their sides 99.2% of the time. Between matches, logged-in players who return within
  3-10 min have changed sides about a third of the time.
- 3,035 overlapping records are the same game under two ids (99.6% same winner). They must never enter a history.

## Encoding

- **Slow state:** 64 numbers per seat, weights shared by all ten seats, updated once per finished game by a GRU cell.
  Input: won or lost from the seat's side, win condition, length, map, the seat's own counts, its role.
- **Reset:** before each update the state is multiplied by `sigmoid(w_d * logit P(same match | gap) + c_d)`, per dimension.
- **Read-out:** queen and summed workers per team, used as the fast GRU's h0 and as 16 extra inputs at every step.
- **Team swap:** gold worker seats are stored mirrored, so swapping teams is a roll by 5.
  Since 2026-12-29 `--seat-order role` (default) also reverses both teams in games with gold on the left
  ([SEAT_ROLES.md](SEAT_ROLES.md)); the results below predate it.
- The history is up to 16 games from the full unfiltered table. Its inputs are fixed counts, so training still shuffles games.

## Results

Fold 0, two seeds, no auxiliaries (`results_mem_n200000.txt`):

| arm | vs no memory |
|---|---|
| per-seat memory, learned reset | **-9.65 [-11.15, -7.98]** |
| per-seat, hard reset at 120 s | -9.44 [-10.98, -7.77] |
| per-seat, never reset | -9.17 [-10.57, -7.67] |
| results only (who won, how) | -7.52 [-8.87, -6.11] |
| placebo: another game's history | -0.24 [-0.39, -0.08] |

Learned vs hard reset: -0.21 [-0.43, -0.02]. Learned vs never: -0.48 [-1.04, +0.02]; on the first game after an inferred
change, -2.38 [-4.86, -0.04]. Per-seat counts vs results only: -2.13 [-2.85, -1.36].

Five folds with the ne+in+end auxiliaries (`results_mem_cv_n200000.txt`):

| games | vs no memory |
|---|---|
| all | **-10.28 [-10.98, -9.60]** |
| first 30 s of a game | -18.77 [-19.80, -17.83] |
| last gap under 90 s | -12.11 [-13.03, -11.38] |
| last gap 90 s to 2 h | -1.11 [-1.96, -0.27] |
| tourn2026 (1,203 games, 61 sessions) | -6.26 [-13.23, +1.23] |
| tourn_old (693 games, 55 sessions) | +5.29 [-4.29, +14.05] |

## How much history

`session_history_curve.py`, `results_mem_cv_n200000_history.json`. The same games re-scored with only recent history:

| last N games | 0 | 1 | 2 | 3 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|---|
| lower perplexity | -0.12% | 0.57% | 0.87% | 0.96% | 0.99% | 1.02% | 1.02% |

This is what this model extracts, not a limit on what older games contain.

## Checks and caveats

- No history row is the current game, ends after it starts, or is on another cabinet; no previous game has identical seat
  counts; labels match the game table; `tests/test_session_memory.py` compares the index with a brute-force version.
- The reset gate barely moved from its starting curve, so "learned" here mostly means "the tournament curve".
- Fold 0 was used to compare arms and is also one of the five folds; the other four improved by 9.1-11.4 mn on their own.
- One seed per fold in the five-fold run. Models trained with full histories are slightly worse than no memory (+1.2 mn)
  when given none, so a deployed model should see dropped histories in training.
- CatBoost-60 has no session inputs. Past winners alone, added to its logit, gave -6.7 mn [-7.2, -6.2].

## Fast trainer

`train_gru_fast.py` trains one 200K fold in 53 s on an RTX 4090 (282 ms per step before, 22 ms now). cuDNN's backward pass on packed sequences
was 85% of the time; padded, length-bucketed batches avoid it. fp16 is free (569.10 vs 569.08 mn, 3 seeds); bf16 is slower
than fp32. Batches of a single length cost 0.7 mn, so each step mixes two length buckets (`--micro 2`): 568.48 mean of 3
seeds, vs 568.23 for 3 runs of the old trainer (568.31, 568.12, 568.25), so the fast one is still about 0.25 mn worse, and every
fast run is worse than every old one. `--micro 8` gives 568.33 at 139 s a fold. The old trainer takes 650-680 s on the same 4090.

## What to try next

1. Drop histories at random in training, and shorten K to 6-8.
2. Let memory follow players across a side change: read the state both ways and weight by the gap.
3. Longer memory: average seat strength over the evening next to the fast-changing state, so old games can still count.
4. Feed the GRU's own end-of-game state into the memory instead of hand-made counts.
5. Tournaments: evaluate on more tournament games, and add logged-in player skill where there is a login.
6. Session features for CatBoost, as a cheap route to production.

## Files

| file | what |
|---|---|
| `build_session_stats.py` | per-seat counts for all 1.3M games (20 s) |
| `session_memory.py` | history index, memory module, report |
| `session_history_curve.py` | gain against history length |
| `train_gru_fast.py` | fast trainer, `--memory`, `--fold-by session` |

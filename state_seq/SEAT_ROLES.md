# Seat roles: own or opponent side, outside or inside

[Result](#result) · [What each seat does](#what-each-seat-does) · [Which labelling explains it](#which-labelling-explains-it) · [Encoding](#encoding) · [Effect on the GRU](#effect-on-the-gru) · [Limits](#limits) · [Reproduce](#reproduce)

2026-12-29.

## Result

What a worker does depends on two facts about the seat, not on its name:

- **Side:** is the seat on its own hive's half of the cabinet, or on the half next to the opponent?
- **Place:** is it outside (at the end of the cabinet) or inside (next to the queen)?

Which seat is which depends on `gold_on_left`. The team on the left has Stripes on its own hive's side; the team on the
right has Checkers there.

| Role | Team on the left | Team on the right |
|---|---|---|
| own side, outside | Stripes | Checkers |
| own side, inside | Abs | Skull |
| opponent side, inside | Skull | Abs |
| opponent side, outside | Checkers | Stripes |

## What each seat does

43,561 tournament games from 290 tournaments, 8,015 of them with gold on the left. Averages per seat and game, with 95%
intervals from resampling tournaments:

| | own, outside | own, inside | opponent, inside | opponent, outside |
|---|---|---|---|---|
| Snail mounts | **5.5** [5.0, 6.1] | 0.56 [0.48, 0.64] | 0.47 [0.41, 0.52] | 1.6 [1.5, 1.8] |
| Seconds riding the snail | **22** [20, 24] | 1.6 [1.4, 1.9] | 1.3 [1.1, 1.5] | 5.9 [5.5, 6.5] |
| Berries deposited | **2.2** [2.0, 2.3] | 0.52 [0.48, 0.57] | 0.37 [0.34, 0.40] | 1.2 [1.0, 1.5] |
| Vanilla warrior by 30 s | 14% [13, 16] | 39% [37, 41] | 33% [29, 36] | **50%** [45, 55] |
| First speed warrior on the team | 1.5% [1.2, 1.8] | 39% [37, 41] | **50%** [48, 52] | 3.5% [3.0, 4.0] |
| Kills as a speed warrior | 0.28 [0.23, 0.34] | 2.4 [2.3, 2.5] | **2.8** [2.6, 3.0] | 1.0 [0.8, 1.1] |

- **Own side, outside rides the snail:** two thirds of all snail mounts.
- **Opponent side, outside is the early vanilla warrior:** 39% are one at 15 s, against 26-31% of the inside seats and 10%
  of the other outside seat. By about 75 s the lead over the inside seats is gone.
- **Both inside seats play speed warrior,** the one next to the opponent more often.
- **The two facts interact.** Side matters far more between the outside seats than between the inside ones, so a model needs
  the product of the two as well as each alone.

![Share of seats in each form over time, by role](plots/seat_roles_forms.png)

## Which labelling explains it

Two teams, four seats and two values of `gold_on_left` make 16 kinds of seat. Share of the variance between them that each
labelling explains (each `gold_on_left` value has equal weight and its own average removed):

| Labelling | Snail mounts | Berries | Vanilla warrior by 30 s | Speed warrior kills |
|---|---|---|---|---|
| Seat name | 56% | 81% | 15% | 95% |
| Mirrored seat, ignoring `gold_on_left` | 58% | 83% | 18% | 95% |
| Place only | 56% | 81% | 15% | 94% |
| Side only | 21% | 6% | 25% | 4% |
| **Role (side x place)** | **96%** | **91%** | **79%** | **99%** |

## Encoding

- `seat_roles.py`: role of a pid given `gold_on_left`, the inverse, the correct team swap, and the slot permutation.
- `build_session_stats.py`: the session table (`games.npz`) has `gold_on_left` for every game, from its raw `gamestart` event.
  It is there for all 1,112,401 games with events and agrees with all 342,079 packed headers. `stats.npy` is in role order.
- `train_gru_fast.py`: the next-action targets and the session memory use role-ordered slots, so the team swap maps each role
  to itself. Runs are named `@role`. Before 2026-12-29 the slots were in pid order, whose swap trained the snail seat's slot on
  the other team's early-warrior seat.
- Files with one entry per player (targets, ids, rates) stay in pid slots. Role order is applied when they are read.

## Effect on the GRU

Session-memory GRU with seat attention, queen cache, fold 0 (`game_id % 5 == 0`), strict holdout, seeds 0-2: 111,102 training,
12,190 early-stopping and 30,766 test games. Mean over seeds, in milli-nats per state (mn, lower is better). Differences are from
the old order, with 95% intervals from resampling 3,568 cabinet-days (seed-to-seed variation is not in them):

| | Win probability | Win probability, tournament games | Workers' next action |
|---|---|---|---|
| Old order (loss) | 543.33 | | 1730.6 |
| Role order | +0.14 [-0.07, +0.34] | +0.18 [-0.23, +0.60] | **-26.8** [-28.2, -25.5] |
| Role order + side / place inputs to the attention | +0.23 [-0.18, +0.64] | +0.05 [-0.96, +1.08] | **-25.6** [-27.0, -24.3] |

- **Role order improves next-action prediction** by 1.5% on every seed, and by twice as much in tournament games (-54 mn).
- **It does not improve win probability.** Neither do the attention inputs, which also make next-action loss 1.2 mn worse than
  role order alone.
- **The attention hardly uses the inputs.** Weights stay close to even in every model (8.4 to 9.9 effective seats of 10), and the
  differences between seeds are as large as those between arms. Removing the inputs from the trained model costs 1.0, 0.3 and
  2.2 mn by seed; trading the outside seats' roles changes nothing measurable on any seed (`results_seat_attention_probe.txt`, 1,200
  held-out games with all ten players logged in).
- A likely reason is that each player's token already has their past snail, berry and warrior rates, which mostly give away
  their usual seat.

The trainer now always uses role order. The attention inputs were removed.
The split is random by game, so none of this tests future games.

These runs used the strict holdout: no held-out game entered any input, but later training games could. `train_gru_fast.py` has
since moved to the online holdout (earlier games only), and the comparison has not been rerun with it. For
1,002 of the 1.3M history games `gold_on_left` was then a wrong guess from the cabinet's other games; it is now read from the events.

## Limits

- Tournament games come from HiveMind's `tournament_id` / `tournament_match_id`, and 3,756 of the 47,317 are not in the packed
  datasets.
- Few venues have gold on the left, so differences in level between the two halves (fewer speed warriors and more berries with
  gold on the left) can be the venue's players. The order of the roles is the same in both.
- That seats stand left to right as Stripes, Abs, Skull, Checkers is inferred from this pattern, not from the event data.
- `train_rnn.py`, `quick_mlp.py`, `player_style.py`, `form_validity.py`, `worker_map.py` and `seat_leak_check.py` keep the old
  seat order, because trained checkpoints depend on it.

## Reproduce

```
python state_seq/seat_role_check.py --data ~/projects/KQ_hivemind_data      # results_seat_roles.{json,txt}, the plot
python state_seq/build_session_stats.py                                     # the session table
pytest tests/test_seat_roles.py state_seq/tests/test_seat_order.py
```

The GRU comparison needs the old pid order and the attention inputs, which are only in commit f369ef2:
`state_seq/scripts/seat_roles_queens.sh`, `seat_role_compare.py` and `seat_attention_probe.py`. It ran with the strict holdout,
so a rerun there (online holdout) gives different numbers.

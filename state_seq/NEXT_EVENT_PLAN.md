# Next-event prediction: implementation plan (2026-12-19)

[Goal](#goal) · [What seq_model already tried](#what-seq_model-already-tried) · [Alignment: what row t means](#alignment-what-row-t-means) · [Targets](#targets) · [Step 0: MLP bootstrap sanity check](#step-0-mlp-bootstrap-sanity-check) · [Step 1: state-only vs history models](#step-1-state-only-vs-history-models) · [Step 2: next-event as an auxiliary loss](#step-2-next-event-as-an-auxiliary-loss) · [Files](#files) · [Metrics and tests](#metrics-and-tests) · [Gotchas](#gotchas) · [Order of work](#order-of-work)

## Goal

Predict, at every state, **what the next game event is** (its type and the team that does it) and **how soon it comes**. Two uses:

1. **A Markov test with far more power than win probability.** Every event is a label: about 170 per game rather than 1 outcome bit per game. Fit the same next-event head on a state-only model (sees sₜ) and on a history model (sees s₁…sₜ). If history gives no better next-event log loss than the state plus the clock, the dynamics are Markovian in the 52 features. This test doesn't depend on tournaments resembling the training games, which is what sank the win-probability comparison (the GRU's val gain at 25K reversed on both tournament sets).
2. **Dense auxiliary supervision for the win-probability models**, only if (1) shows that history matters.

## What seq_model already tried

The `origin/seq_model` branch (`sequence_model/`, Feb 2026) trained a GPT-2-style transformer on event tokens. Its main loss is next-token prediction, which is a next-event model, plus a win-probability head. See `PROGRESSION.md`, `sequence_model_design_plan.md` and `vocab.py` on that branch.

- **Its next-token loss kept improving with scale while win-probability accuracy stayed flat at about 67%** (LightGBM: 69%). Val LM loss went from 1.15 to 0.71 over 0.8M to 14.6M params, while WP accuracy stayed between 66.9% and 67.3%.
- **A "future prediction" auxiliary loss gave no WP gain** (10 features, K = 3, 5 or 15 tokens ahead, λ from 0.01 to 0.05). Expect the same for Step 2 unless Step 1 shows that history matters.
- **It never compared next-event prediction from history against a state-only model.** That comparison is the new part here.
- **Reuse:** its event vocabulary (14 event types; kill victim queen/soldier/worker; kick direction; maiden type; victory team × condition) and its time-gap buckets, fit on 598K gaps: [0.05, 0.15, 0.35, 0.65, 1.0, 1.5, 2.5] s.
- **Don't reuse:** its tokenizer (from CSV through the slow `preprocess.py` path, before the `.kqg` format and the berries fix) or its model code. Here the 52-feature caches are the input and events are labels only.

## Alignment: what row t means

The caches come from `event_codec.materialize_entries` → `walk_game_events`, which yields the state **before** each event's mutation. Only events after 5 s are kept, and none are dropped (`drop_state_probability=0`). So:

- **Row t's features** are the state just before event t. **Row t's timestamp** is the time of event t.
- **The next-event target for row t is event t itself:** its opcode and payload. No shift is needed.
- **Δt target:** tsₜ − tsₜ₋₁, the wait for event t since the previous event. For a game's first kept row, use the time since the previous event in the full stream, recorded at build time.
- **Leak to fix:** the GRU's per-step extras (`train_rnn.step_extras`) are log(tsₜ − tsₜ₋₁) and tsₜ/60, which contain the **target event's time**. That's harmless for win probability but gives the answer away for Δt. Next-event models must use lagged time inputs: log(tsₜ₋₁ − tsₜ₋₂) and tsₜ₋₁/60. Add an `--extras lagged` mode rather than changing the default.

## Targets

Built once per cache split as sidecar arrays (`events/` in each split folder):

| array | dtype | content |
|---|---|---|
| `ev_op` | int8 | opcode of event t (`OP_SPAWN` … `OP_VICTORY`) |
| `ev_team` | int8 | 0 blue, 1 gold, 2 none, for the team that does it (killer, depositor, kicker, rider, blesser, user) |
| `ev_sub` | int8 | subtype: kill victim (queen/soldier/worker), kick direction (own/opponent goal), maiden type (speed/wings), victory condition |
| `ev_dt_prev` | float32 | time since the previous event in the full stream (for the first kept row and the lagged extras) |

**v1 class set: op × team × subtype**, merged to about 25–30 classes with nonzero mass. The build step prints the class frequencies, and classes under 0.1% merge into "other". Δt is a separate 9-way head: the 8 seq_model buckets plus Δt = 0, because simultaneous events are common.

**Team swap:** under `symmetry.swap_teams` the event team flips blue↔gold, and so does the kick direction relative to the team. Add a `swap_event_class` table and test it: swapping twice gives the identity, and swapping a model's input should permute its predicted distribution accordingly (see Tests).

## Step 0: MLP bootstrap sanity check

Takes under a day. It proves the targets and the pipeline before any sequence code exists.

1. **Build event sidecars** for `cache_scale/n25000` (train, val, tourn_old, tourn2026).
2. **Baselines on val:**
   - the marginal event frequencies (log loss of always predicting the class mix);
   - **LightGBM multiclass on the 52 features**, a strong state-only reference that takes minutes to train;
   - the same with the lagged clock extras added.
3. **Probe the best fitted win-probability MLP.** Load `runs/scale_n25000_std_bo/1b_lam3.01_s0.pt` (25K logit-match) and `runs/scale_n200000_std_bo/1b_lam11.8_s0.pt` (200K). Freeze the trunk, take its last hidden layer h, and train only:
   - (a) a linear head h → event classes + Δt bucket (a linear probe);
   - (b) the same head on a fine-tuned trunk (unfrozen, lr ×0.1).
4. **Pass criteria:**
   - The probe beats the marginal clearly.
   - The per-class picture makes sense: snail events are likely when someone is on the snail, `use_maiden` when a carrier is near a gate, and victory shows up near game end.
   - Swap consistency holds.
   - (b) should get close to LightGBM.
   - If the frozen probe is far worse than LightGBM, the WP features don't encode much about dynamics. Note that as a finding, not a bug.

The CPU is enough for 25K (4.25M train states; a frozen-trunk forward pass is cheap). Use gpuq for 200K.

## Step 1: state-only vs history models

All arms share the head (event classes + Δt bucket), the encoder (`std`), the batching and the seeds. Only the information each arm sees differs:

| arm | sees | purpose |
|---|---|---|
| E0 | sₜ | state-only MLP (init from scratch, and from the WP MLP trunk) |
| E1 | sₜ + lagged clock | **the control**: state plus time, no history |
| E2 | sₜ, sₜ₋₁, …, sₜ₋ₖ (+ lagged clock), k = 4, 16 | windowed MLP: how far back the signal reaches |
| E3 | s₁…sₜ (+ lagged clock) | GRU over the game (`train_rnn.SeqModel` trunk, new head) |
| E4 | E3 with the trunk initialized from the WP GRU (2b/2a) checkpoints | bootstrap check |

**Verdict:** the next-event log loss gap E3 − E1 (and E2 − E1), with paired game-bootstrap 95% CIs, on val and both tournament sets.
- **E3 ≈ E1:** the game is Markovian in these features plus the clock. Close Phase 2.
- **E3 < E1:** history matters for dynamics. The E2 curve (k = 4 vs 16 vs full) shows how far back it reaches, and the per-class breakdown shows which events depend on history (respawn timing after kills is the likely candidate, since the 52 features don't record when a player died).

Search: reuse `seq_search.py`'s Bayesian loop with the objective switched to next-event val log loss, 12 trials per arm, then 3 seeds. Run 2K on CPU and 25K on gpuq; go to 200K only if E3 − E1 is significant at 25K.

## Step 2: next-event as an auxiliary loss

Only if Step 1 finds a history effect. Add the next-event head to 2a and 2b as `--aux next_event --aux-lambda λ`. Loss = BCE(outcome) + λ·(CE(event) + CE(Δt bucket)). Evaluate win probability on the tournaments as before. seq_model's result (no WP gain from future prediction) is the prior to beat.

## Files

- `state_seq/build_events.py`: for each split, re-walks the split's games from the source `.kqg` with `walk_game_events`, applies the same `rel_ts > 5` filter and writes `events/*.npy`. Asserts that per-game state counts and timestamps match the cache exactly (`game_offsets`, `timestamps`). Prints the class frequencies. Holds the class table and the `swap_event_class` permutation.
- `state_seq/next_event.py`: target loading (including virtual swap like `TrainStates`), heads, the arms E0–E4, the training loop (reusing `train_mlp`/`train_rnn` batching), metrics and the report.
- `state_seq/train_rnn.py`: add `--extras {wp,lagged}` to `step_extras` (default `wp`, so existing runs are unchanged).
- `state_seq/seq_search.py`: add `--objective {wp,next_event}`.
- Tests: `state_seq/tests/test_events.py`.

## Metrics and tests

**Metrics:** per-state next-event log loss (mn) and Δt-bucket log loss, top-1 accuracy, and a per-class-family breakdown (kills, berries, snail, maidens, victory). Deltas against E1 come with paired game-bootstrap CIs (reuse the bootstrap in `evaluate.py`).

**Tests:**
- Sidecar alignment: counts and timestamps equal the cache for every split.
- The class table covers every opcode that occurs.
- Swap is an involution.
- Swap equivariance: a model's predicted distribution on a swapped state equals the swapped distribution on the original, within tolerance after symmetric training.
- Lagged extras never use tsₜ: test this on a synthetic game.

## Gotchas

- **tourn2026 comes from a CSV** (`build_data.TOURN_2026_CSV` via `fast_materialize`), not from a `.kqg`. Build its sidecar by walking `late_tournament_games_2026/encoded/wide_gt7teams_last10.kqg` for the same game IDs, and check alignment. If any game disagrees, drop tourn2026 from next-event metrics and say so; don't patch rows.
- **The berries fix (2026-12-18) changed feature 51 in the current codec**, but the caches hold the old values. The sidecar builder re-walks with the new codec, so align on counts and timestamps only and never compare features. Events and timestamps didn't change.
- **Victory is the last kept row's event in each game.** Predicting it is nearly win probability. Report results with and without the victory class, so a WP-like effect can't pass for dynamics.
- **Simultaneous events (Δt = 0)** have a codec-defined order. Treat that order as given, with Δt = 0 as its own bucket.
- **Don't edit `train_rnn.py` or `seq_search.py` while a gpuq job that imports them is queued from this checkout.** Today the TD jobs run from `KQuity-td`, so this checkout is free once the 25K GRU job has finished.

## Order of work

1. `build_events.py` + tests, on 2K and then 25K (CPU, ~1 h of work plus a ~15 min build).
2. Step 0 at 25K: marginal, LightGBM multiclass, frozen and fine-tuned probes of the 25K and 200K WP MLPs (CPU, then gpuq for 200K).
3. Step 1 at 2K (CPU), then 25K (gpuq): E1 vs E3 first, then E2 and E4.
4. Step 2 only if E3 − E1 is significant on val and on a tournament set.

# State selection experiment

Contents: [Question](#question) · [Results](#results) · [Arms](#arms) · [Evaluation](#evaluation) · [Running](#running) · [Smoke test](#smoke-test)

Results sections: [Headline](#headline) · [Which arms beat A](#which-arms-beat-a) · [Novelty vs per-game weighting](#novelty-vs-per-game-weighting) · [Choosing alpha](#choosing-alpha) · [Selection diagnostics](#selection-diagnostics) · [Smoke-test claims](#smoke-test-claims) · [Scaling and the benchmark](#scaling-and-the-benchmark) · [Recommendation](#recommendation)

## Question

Training states come from keeping every event after 5 s with probability 1 − `drop_prob` (0.1 kept for training,
0.05 for test sets). A game's share of the data therefore grows with its event count, so long games and bursts of
events (gate-tag trades, kill trades) are over-weighted. With the number of training states held fixed, does a
different choice of *which* states to keep give a better model?

## Results

Full run: 20,000 training games from the quality-filtered pool (4.57M candidate events; every arm keeps about
457k states, p = 0.1), 10,000 games for the trial model, 5,000 dev games and the 693-game late-tournament holdout.
100 leaves / 100 trees, symmetry-augmented, 3 seeds. Raw output: [`results/summary.md`](results/summary.md) and
[`results/results.json`](results/results.json). Δ is log loss vs A from seed-averaged predictions; negative is
better, and a delta counts only if its 95% game-bootstrap CI excludes 0.

### Headline

- **What matters is how much weight each game gets, not which states are picked within a game.** Every arm that
  flattens per-game weight (B, Bp, D, C+w0.5, novelty+w) is significantly better than A under the game and
  game_time weightings, on both dev and the tournament holdout. Every arm that leaves per-game weight
  length-driven (C, all novelty arms without `+w`) is indistinguishable from A on every metric.
- **It is a trade, not a free win.** On dev, the arms that flatten fully (B, D, novelty+w) are significantly
  *worse* than A under event and time weighting. On the holdout, those event/time deltas are not significant. AUC
  does not move for any arm (0.743–0.744 dev, 0.771–0.773 holdout). The gains come from calibration: each model
  is best calibrated on the distribution it was trained on (see ECE below).
- **Novelty selection adds nothing.** Novelty arms match A, and novelty+w matches B/D.
- **α is a dial on that trade, with no interior optimum.** Event loss improves and game loss worsens steadily
  with α. α ≈ 0.25–0.5 keeps 75–90% of the game-weighted gain while bringing event-weighted loss back to
  parity with A.

### Which arms beat A

Log loss Δ vs A (game_time weighting, plus event weighting for the cost side):

| Arm | dev game_time | dev event | holdout game_time | holdout event |
|---|---|---|---|---|
| B | **−0.0035** | **+0.0037** | **−0.0079** | +0.0018 |
| Bp0.25 | **−0.0032** | **+0.0021** | **−0.0071** | +0.0003 |
| Bp0.5 | **−0.0026** | +0.0009 | **−0.0049** | +0.0002 |
| Bp0.75 | **−0.0014** | +0.0005 | **−0.0029** | −0.0007 |
| C | −0.0000 | **+0.0009** | −0.0004 | +0.0002 |
| D | **−0.0038** | **+0.0051** | **−0.0082** | +0.0034 |
| C+w0.5 | **−0.0029** | **+0.0025** | **−0.0057** | +0.0011 |
| E_leaf / E_frac / Ep_gain / Ep_value / Ep_edges | −0.0001 … +0.0002 | −0.0003 … +0.0001 | −0.0001 … +0.0009 | −0.0004 … +0.0007 |
| Ep_gain+w | **−0.0032** | **+0.0029** | **−0.0075** | −0.0000 |
| Ep_value+w | **−0.0036** | **+0.0025** | **−0.0072** | +0.0008 |
| Ep_gain+w0.5 | **−0.0017** | +0.0009 | **−0.0037** | −0.0010 |

Bold: CI excludes 0. The game weighting (events uniform within a game) gives the same picture as game_time at
about 80% of the size; time weighting tracks event weighting. No arm significantly beats A under event or time
weighting, on dev or holdout. The holdout game-weighted gains are about twice the dev gains (with wider CIs: 693 games). Tournament games
average about as many events as dev games (233 vs 227), so this is not simply a shorter-game effect. A has worse
game_time calibration on the holdout (ECE 0.045 vs 0.021 on dev), which leaves more room for the flattening arms
to gain.

**Calibration (ECE, 10 bins).** The flattening arms trade event-weighted calibration for game-weighted
calibration:

| Arm | dev ECE event | dev ECE game_time | holdout ECE event | holdout ECE game_time |
|---|---|---|---|---|
| A | 0.009 | 0.021 | 0.007 | 0.045 |
| B | 0.030 | 0.002 | 0.017 | 0.019 |
| Bp0.5 | 0.019 | 0.011 | 0.007 | 0.032 |
| D | 0.033 | 0.005 | 0.021 | 0.016 |
| Ep_gain | 0.008 | 0.021 | 0.009 | 0.045 |
| Ep_gain+w | 0.027 | 0.003 | 0.012 | 0.024 |
| Ep_gain+w0.5 | 0.016 | 0.013 | 0.005 | 0.037 |

### Novelty vs per-game weighting

Ep_gain+w vs D and B (Δ vs A, game_time):

| | dev | holdout |
|---|---|---|
| D | −0.0038 [−0.0051, −0.0024] | −0.0082 [−0.0126, −0.0037] |
| B | −0.0035 [−0.0048, −0.0023] | −0.0079 [−0.0116, −0.0037] |
| Ep_value+w | −0.0036 [−0.0048, −0.0023] | −0.0072 [−0.0110, −0.0034] |
| Ep_gain+w | −0.0032 [−0.0043, −0.0019] | −0.0075 [−0.0109, −0.0040] |

Novelty+w is, if anything, slightly behind D and B, well inside their CIs. (These are separate CIs vs A, not a
paired test of novelty+w against D. The point estimates are on the wrong side for novelty, so a paired test would
not change the conclusion.) Without `+w`, the five novelty distances are all within ±0.001 of A everywhere. The
novelty filter cuts the length dependence of the kept counts (long/short ratio 2.1–2.4 vs A's 3.2). That alone
does not change the model: the dedup-within-game effect of novelty is worth ≈ 0. The +w game reweighting is what
does the work, and it works the same on top of B, C, or novelty. The trial model also costs an extra 10k games
and a training run. **Drop the novelty arms.**

### Choosing alpha

| α | Bp dev event | Bp dev game_time | Bp holdout event | Bp holdout game_time | Long/short kept | Weight share, longest 25% |
|---|---|---|---|---|---|---|
| 0 (B) | **+0.0037** | **−0.0035** | +0.0018 | **−0.0079** | 1.00 | 0.25 |
| 0.25 | **+0.0021** | **−0.0032** | +0.0003 | **−0.0071** | 1.33 | 0.29 |
| 0.5 | +0.0009 | **−0.0026** | +0.0002 | **−0.0049** | 1.77 | 0.33 |
| 0.75 | +0.0005 | **−0.0014** | −0.0007 | **−0.0029** | 2.36 | 0.38 |
| A (≈1, random) | 0 | 0 | 0 | 0 | 3.19 | 0.43 |

Weighting arms at α = 0.5 agree: C+w0.5 (−0.0029 dev, −0.0057 holdout game_time) and Ep_gain+w0.5 (−0.0017, −0.0037)
sit between their α = 0 and α = 1 versions.

Both columns are monotone in α, so the best α depends on which yardstick you care about:
- **Game-weighted metrics** (each game counts once, as in a per-game win-probability display or tournament
  evaluation): α = 0 is best.
- **Event-weighted metrics:** α ≥ 0.5 is needed to stay at parity with A on dev.
- **Compromise:** α = 0.25–0.5. On the holdout, Bp0.25 is already at event parity (+0.0003, CI ±0.004) and keeps 90%
  of B's game_time gain. On dev, Bp0.5 is the smallest α whose event CI covers 0 and keeps 75% of the gain.

Sublinear *selection* and sublinear *weights* do about the same job. Bp0.5 (unit weights) and C+w0.5
(length-driven selection, reweighted) land at similar points: −0.0026 vs −0.0029 dev game_time, −0.0049 vs
−0.0057 holdout. The event cost is lower for Bp0.5 (+0.0009 vs +0.0025 dev), so put the length correction in
the sampler rather than the weights.

### Selection diagnostics

How strongly each arm still depends on game length (training fold, seed 0):

| Arm | Spearman(kept, events) | Long/short kept | Weight share, longest 25% | Median gap (s) |
|---|---|---|---|---|
| A | 0.89 | 3.19 | 0.43 | 4.96 |
| B | 0.00 | 1.00 | 0.25 | 6.13 |
| Bp0.25 | 0.99 | 1.33 | 0.29 | 6.51 |
| Bp0.5 | 1.00 | 1.77 | 0.33 | 6.82 |
| Bp0.75 | 1.00 | 2.36 | 0.38 | 7.00 |
| C | 0.96 | 3.69 | 0.45 | 7.42 |
| D | 0.96 | 3.69 | 0.25 | 7.42 |
| C+w0.5 | 0.96 | 3.69 | 0.33 | 7.42 |
| E_leaf | 0.70 | 2.36 | 0.37 | 5.31 |
| E_frac | 0.88 | 2.22 | 0.36 | 6.00 |
| Ep_gain | 0.86 | 2.28 | 0.37 | 5.03 |
| Ep_value | 0.83 | 2.13 | 0.36 | 5.91 |
| Ep_edges | 0.88 | 2.25 | 0.37 | 5.71 |
| Ep_gain+w | 0.85 | 2.28 | 0.25 | 5.03 |
| Ep_value+w | 0.83 | 2.13 | 0.25 | 5.91 |
| Ep_gain+w0.5 | 0.85 | 2.27 | 0.33 | 5.03 |

Long/short and the weight share use quartiles of game *duration*. A quarter of the weight (0.25) means games count
equally.
- **Spearman isn't informative for Bp.** For Bp it is ≈ 1 by construction: kept count is a deterministic
  increasing function of length, however flat. The long/short ratio is the better measure of strength.
- **The time grid is *more* length-driven than A** (3.69 vs 3.19), because long games are long in seconds even
  more than in events. On its own, C fixes bursts but not game weight.
- **Weight share, longest quartile, lines up with the game-weighted gains.** Across all arms, the share sorts
  them the same way as the game_time deltas: 0.25 gives the largest gains, 0.33 middling, 0.36–0.45 none. One
  exception is the novelty arms at 0.36–0.37, which gain nothing. Their reduced length dependence comes from
  dropping repeated states within long games, which does not seem to matter. Bp0.75 at 0.38 does gain.

### Smoke-test claims

- *B, D and novelty+w beat A on game-weighted metrics:* **confirmed** at full scale, on dev and on the tournament
  holdout, with CIs well clear of 0.
- *Novelty without `+w` has worse calibration error:* **refuted as a property of novelty.** Plain novelty arms have
  the same ECE as A (dev game_time 0.021 vs 0.021; holdout 0.045 vs 0.045). In the smoke run they only looked worse
  next to the `+w` arms. Under event-weighted ECE, the `+w` arms are the ones that look worse (0.027–0.033 vs
  0.009).
- *Not seen in the smoke run:* the flattening arms' significant event/time-weighted cost on dev.

### Scaling and the benchmark

[`run_scaling.py`](run_scaling.py) reruns arms A, B, Bp0.25/0.5/0.75, D and C+w0.5 on nested random samples of
the whole quality-filtered pool: 20k, 50k, 100k and all 264,605 games, 100 trees, 3 seeds. It adds a 600-tree
pass at full size for A, B, Bp0.25, Bp0.5 and D, with 2 seeds. Raw output is in
[`results/scaling_summary.md`](results/scaling_summary.md), [`results/scaling.json`](results/scaling.json) and
[`results/scaling_delta.png`](results/scaling_delta.png).

**Benchmark.** [`build_benchmark.py`](build_benchmark.py) builds a 5,651-game benchmark, stored in
KQ_hivemind_data as `selection_benchmark/`. All of its games are excluded from training. It has three parts:
- the 693 late-tournament games;
- the 1,238-game 2026 tournament set (tournaments with more than 7 teams, last 10 matches);
- a random half of games with at least 9 logged-in players: 3,720 games, chosen by login count, the dominant
  quality signal.

It is scored whole (`bench`), as tournament games only (`tourn`, 1,931 games) and as high-login games only
(`high_login`). Its CIs on event-weighted deltas are about ±0.0009–0.0018, against ±0.004 on the 693-game
holdout alone.

A first sweep, scored only on dev and the old holdout, was stopped at 100k. Its training pool contained most
of the benchmark's 2026-tournament and high-login games. Its results are kept in
[`results/scaling_v1_old_holdout.json`](results/scaling_v1_old_holdout.json) and agree with the sweep below.

Δ log loss vs A on the benchmark, full pool:

| Arm | 100 trees: event | 100 trees: game_time | 600 trees: event | 600 trees: game_time |
|---|---|---|---|---|
| B | **+0.0024** | **−0.0069** | **+0.0028** | **−0.0067** |
| Bp0.25 | +0.0010 | **−0.0059** | **+0.0014** | **−0.0058** |
| Bp0.5 | +0.0002 | **−0.0043** | +0.0004 | **−0.0043** |
| Bp0.75 | −0.0001 | **−0.0023** | — | — |
| D | **+0.0042** | **−0.0072** | **+0.0047** | **−0.0068** |
| C+w0.5 | **+0.0016** | **−0.0050** | — | — |

Bold: 95% CI over games excludes 0.

- **The game-weighted gain does not shrink with data or model size.** B gives −0.0075 on game_time at 20k
  games, −0.0069 at the full pool and −0.0067 with 600 trees. Bp0.5 gives −0.0048, −0.0043 and −0.0043.
- **The event-weighted cost grows with data, then plateaus.** On the benchmark, B goes from +0.0020 at 20k to
  +0.0025 from 100k on, and Bp0.25 from +0.0006 to +0.0010. At the full pool, Bp0.25's cost is significant
  on the tournament games (+0.0023), on dev (+0.0020), and on the whole benchmark with 600 trees (+0.0014).
- **Bp0.5 is the most game-weighted gain that stays event-neutral.** Its event delta covers 0 on the benchmark,
  on the tournament games and on the high-login games at every size, and with 600 trees. On dev at full
  scale it is +0.0010 to +0.0011, on the edge of significance.
- **Selection is worth more than 6× the trees for game-weighted loss.** Going from 100 to 600 trees improves A
  by 0.0009 event and 0.0023 game_time on the benchmark. Bp0.5 at 100 trees gains 0.0043 on game_time.
- **Tournament games gain less than high-login games.** At full pool with 100 trees, B gives −0.0044 on
  game_time for tournament games and −0.0082 for high-login games, and pays +0.0040 vs +0.0014 on event. A
  high-login benchmark alone would overstate the benefit for tournament evaluation.
- **AUC does not move.** It is 0.7827–0.7841 for every arm on the benchmark with 600 trees.

### Recommendation

The scaling sweep and the larger benchmark move the recommended exponent from 0.25 to 0.5.

- **Default: switch training selection to Bp0.5.**
  - On the benchmark at full scale, it cuts game_time log loss by 0.0043 with any event-weighted cost under
    about 0.001.
  - On the tournament games it gives −0.0029 to −0.0030 game_time; their event delta (+0.0011–0.0012) has a
    CI that covers 0.
- **If event-weighted metrics must be strictly neutral, use Bp0.75.** It gives about −0.002 game_time, with
  event deltas of 0 ± 0.0005.
- **Use Bp0.25 or B only if game-weighted accuracy is all that matters.** At full scale their event-weighted
  cost is significant.
- **Drop the novelty selectors.**
- **Report game-weighted metrics alongside event-weighted ones,** and score on the benchmark rather than the
  693-game holdout alone. Otherwise any sampler change is scored on the sampler's own distribution.

## Arms

All arms get the same number of states as arm A. Each arm's parameter (k, c, dt, tau) is calibrated on the first
chunk of training games. Selectors are in [`state_selection.py`](../../state_selection.py).

| Arm | Selection |
|---|---|
| A | Keep each event with probability p (the current scheme) |
| B | About k states per game, evenly spaced by event index |
| Bp\<α\> | About c · n_g^α states per game (n_g = the game's events), evenly spaced by event index. α=0 is B; α=1 is proportional to length, like A but evenly spaced |
| C | The state in force every dt seconds (random phase), weighted by the number of grid points it covers |
| D | C, then every game gets equal total weight |
| E_leaf | Novelty: L1 distance between the trial model's leaf values |
| E_frac | Novelty: number of trial trees whose leaves differ (the "c% of trees disagree" rule) |
| Ep_gain | Novelty, path-based: split gain of the node where the two root-to-leaf paths part |
| Ep_value | Novelty, path-based: gap between the two subtrees' values at the node where the paths part |
| Ep_edges | Novelty, path-based: number of edges between the two leaves (split decisions that differ) |
| `<arm>+w` | Any arm, then every game gets equal total weight |
| `<arm>+w<α>` | Any arm, then each game's total weight is proportional to n_g^α (`+w` = `+w0`); e.g. `C+w0.5` |

**Novelty arms.** A trial LightGBM model is trained with scheme A on a separate fold of games. Within a game, a
state is kept when its distance to each of the last `--window` (default 8) kept states is above tau. Each state
is also kept with probability `--floor` (default 0.01), so states the trial model can't tell apart still get
sampled. The window is what stops an A→B→A gate trade from being kept at every flip. A test checks this:
comparing only against the last kept state keeps every flip.

**Distance.** The distance between two states is Σ_t D[t, leaf_t(s), leaf_t(s′)], with one leaf-pair table per
tree built from `dump_model()`. That makes it one table lookup per tree. The path-based (E′) kinds look at the
lowest common ancestor of the two leaves:
- **gain:** splits near the root of strong early trees count most, and splits just above the leaves of late
  residual trees count little.
- **value:** compares the two subtrees' mean outputs, which is less noisy than comparing leaf values.

## Evaluation

The dev fold (unseen games from the same pool) and the late-tournament holdout, using every state,
symmetry-augmented. Each is scored under four weightings of the eval states, because changing the sampler also
changes which yardstick is fair:

| Weighting | Meaning |
|---|---|
| event | Every event state once: what scheme A, and the old metrics, assume |
| time | Uniform in game time |
| game | Every game counts equally; events uniform within a game |
| game_time | Every game counts equally; uniform in time within a game |

Each delta against A uses predictions averaged over seeds, paired by eval state, with a 95% bootstrap CI that
resamples games. The selection table shows how far each arm is still driven by game length: Spearman correlation
of states kept with events per game, the kept-state ratio of the longest to the shortest quartile of games, and
the weight share of the longest quartile.

## Running

Needs `lightgbm`, `scikit-learn`, `scipy`, and `numba` (the novelty kernel falls back to pure Python without it,
which is far too slow for real runs).

```
python model_experiments/state_selection/run_state_selection.py --train-games 20000 --seeds 3
```

Results go to `model_experiments/state_selection/results/` (`results.json`, `summary.md`).

**Memory.** Training games are materialized in full (every event), one chunk of `--chunk-games` at a time. The
states every arm and seed keep are held in memory, which comes to about arms × seeds × p × events × 208 bytes.
With the default 16 arms and 3 seeds at 20k games the process peaked at about 7 GB RSS (the full dev and holdout
sets are also held, symmetry-augmented). The full run took 13 minutes on 4 cores with the Rust `.kqg` decoder built.

## Smoke test

`--csv-glob 'tests/benchmark_events_*.csv.gz' --trial-games 400 --train-games 1000 --dev-games 400 --chunk-games 500
--seeds 2 --num-trees 30 --trial-trees 30` runs in about 70 s with the default 16 arms. It checks that the plumbing works and says nothing
reliable about which arm is better: 1,000 training games, 30 trees, the benchmark CSVs rather than the QF pool,
and no tournament holdout. For what it's worth (see [Smoke-test claims](#smoke-test-claims) for how these held up at full scale):
- B, D, and the `+w` novelty arms beat A on the game-weighted metrics.
- Novelty without `+w` still gives the longest quartile of games 36% of the weight (A: 44%, B/D: 25%) and had
  worse calibration error (ECE).

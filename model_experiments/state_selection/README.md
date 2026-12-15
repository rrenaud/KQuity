# State selection experiment

Contents: [Question](#question) · [Arms](#arms) · [Evaluation](#evaluation) · [Running](#running) · [Smoke test](#smoke-test)

## Question

Training states come from keeping every event after 5 s with probability 1 − `drop_prob` (0.1 kept for training,
0.05 for test sets). A game's share of the data therefore grows with its event count, so long games and bursts of
events (gate-tag trades, kill trades) are over-weighted. With the number of training states held fixed, does a
different choice of *which* states to keep give a better model?

## Arms

All arms get the same number of states as arm A. Each arm's parameter (k, dt, tau) is calibrated on the first
chunk of training games. Selectors are in [`state_selection.py`](../../state_selection.py).

| Arm | Selection |
|---|---|
| A | Keep each event with probability p (the current scheme) |
| B | About k states per game, evenly spaced by event index |
| C | The state in force every dt seconds (random phase), weighted by the number of grid points it covers |
| D | C, then every game gets equal total weight |
| E_leaf | Novelty: L1 distance between the trial model's leaf values |
| E_frac | Novelty: number of trial trees whose leaves differ (the "c% of trees disagree" rule) |
| Ep_gain | Novelty, path-based: split gain of the node where the two root-to-leaf paths part |
| Ep_value | Novelty, path-based: gap between the two subtrees' values at the node where the paths part |
| Ep_edges | Novelty, path-based: number of edges between the two leaves (split decisions that differ) |
| `<arm>+w` | Any arm, then every game gets equal total weight |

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
That is roughly 2–3 GB at 20k games with the default 11 arms and 3 seeds.

## Smoke test

`--csv-glob 'tests/benchmark_events_*.csv.gz' --trial-games 400 --train-games 1000 --dev-games 400 --chunk-games 500
--seeds 2 --num-trees 30 --trial-trees 30` runs in about 10 s. It checks that the plumbing works and says nothing
reliable about which arm is better: 1,000 training games, 30 trees, the benchmark CSVs rather than the QF pool,
and no tournament holdout. For what it's worth:
- B, D, and the `+w` novelty arms beat A on the game-weighted metrics.
- Novelty without `+w` still gives the longest quartile of games 36% of the weight (A: 44%, B/D: 25%) and had
  worse calibration error (ECE).

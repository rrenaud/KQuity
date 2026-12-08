# scene_ablation/

Leave-one-scene-out and leave-one-cabinet-out ablation: which training data hurts
late-tournament holdout log loss the most?

[Findings](#findings) · [Method](#method) · [Running](#running) · [Files](#files)

## Findings

Scene run, 3 seeds, 18 scenes with at least 1K games. Full table in [`results_scene.md`](results_scene.md);
plot in `results_scene.png`. Baseline holdout log loss is 0.56680 (seeds 0.56695 / 0.56642 / 0.56702).

- **fpkql is the only scene whose data clearly hurts.** Dropping its 27K games (15% of the pool)
  lowers tournament loss on every seed (-0.36 / -0.47 / -0.55 milli-nats). Dropping a similar
  number of random games raises loss by about +0.2. The improvement comes from tournaments in other
  scenes (d_out -0.53). fpkql's own 59 holdout games get worse (d_in +0.35).
- **fpkql isn't obviously low quality by the existing measures.** Its median quality-classifier rank
  is the 47th percentile, about the pool average, and its 2023–2025 date range matches everyone else.
  Whatever hurts is something the quality score doesn't capture.
- **chi, sf and kqpdx are the most useful scenes.** Dropping them raises loss on all 3 seeds
  (chi +0.46, sf +0.53, kqpdx +0.33 mean).
- **The rest is noise.** The other scenes (cha, nyc, cbus, …) have seed spreads of ±0.3–0.8, larger
  than their means. The random-drop curve is itself noisy below 20K games, so `excess` for small
  scenes is unreliable.
- **Effects are small.** The biggest is about 0.1% of the loss. Confirm fpkql with more seeds and a
  direct retrain without it before changing the data recipe.

## Method

- Recipe matches the preferred model: top 200K games of `quality_filtered/encoded/all_games.bin`
  (holdout excluded), drop_prob=0.9, symmetry augmentation, 100 leaves / 100 trees.
- For each scene (or cabinet) with at least `--min-train-games` games, retrain without it and
  measure `delta = loss(without) - loss(baseline)` on `late_tournament_games`.
  **Negative delta means the group's data hurts tournament loss.**
- **Paired runs.** The pool is materialized once per seed and ablations are row masks applied
  through `lgb.Dataset.subset`. Each ablation therefore sees exactly the same sampled states and
  bin edges as its baseline. Re-materializing would resample every game, because the
  drop_prob RNG is one global stream, and that resampling noise is about ±0.4 milli-nats.
- **Size control.** Dropping a big scene costs data regardless of quality. `drop_random` runs drop
  1/3/6/12/25% of games at random. The report interpolates the expected size-only delta and shows
  `excess = delta - rand`, the scene-specific effect.
- **In-scene vs out-of-scene.** Per-holdout-game losses are saved, so the report splits each
  delta into holdout games played in that scene (`d_in`) and all others (`d_out`). This separates
  "this scene's data is bad" from "this scene's data only helps its own tournaments".
- Game → cabinet comes from `game.csv` (`cabinet_id`). Cabinet → scene comes from
  `cabinet_scene_map.json`, which was fetched from the public Hivemind API
  (`/api/game/cabinet/`, `/api/game/scene/`). Cabinet names are not unique, so the join uses ids.

## Running

From the repo root (needs the untracked data directories):

```
python scene_ablation/leave_one_out.py --group-by scene                            # ~36 runs/seed
python scene_ablation/leave_one_out.py --group-by cabinet --min-train-games 2000
python scene_ablation/report.py scene_ablation/results_scene.json                  # -> .md + .png
```

Results are saved after every run. Re-running the same command resumes. Add seeds with
`--seeds 3 4`. Each run is one LightGBM fit on about 6M rows, roughly 30–60s at 16 threads.

## Files

- `leave_one_out.py`: runs baseline, per-group and random-drop trainings; writes `results_<group>.json`.
- `report.py`: paired deltas, size-matched control, in/out-of-scene split, markdown table, plot.
- `cabinet_scene_map.json`: cabinet id/name → scene snapshot from Hivemind (153 cabinets, 39 scenes).

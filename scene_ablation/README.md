# scene_ablation/

Leave-one-scene-out and leave-one-cabinet-out ablation: which training data hurts
late-tournament holdout log loss the most?

[Findings](#findings) · [fpkql by cabinet](#fpkql-by-cabinet) · [Method](#method) · [Running](#running) · [Files](#files)

## Findings

Scene run, 3 seeds (5 for fpkql, chi, sf, kqpdx), 18 scenes with at least 1K games. Full table in [`results_scene.md`](results_scene.md);
plot in `results_scene.png`. Baseline holdout log loss is 0.56680 (seeds 0.56695 / 0.56642 / 0.56702).

- **fpkql is the only scene whose data clearly hurts.** Dropping its 27K games (15% of the pool)
  lowers tournament loss on all 5 seeds (-0.35 / -0.47 / -0.55 / -0.19 / -0.62 milli-nats). Dropping a similar
  number of random games raises loss by about +0.2. The improvement comes from tournaments in other
  scenes (d_out -0.53). fpkql's own 59 holdout games get worse (d_in +0.35).
- **fpkql isn't obviously low quality by the existing measures.** Its median quality-classifier rank
  is the 47th percentile, about the pool average, and its 2023–2025 date range matches everyone else.
  Whatever hurts is something the quality score doesn't capture.
- **chi and sf are the most useful scenes.** Dropping either raises loss on all 5 seeds
  (chi +0.63, sf +0.70 mean). kqpdx is +0.31 on 4 of 5 seeds, about what a same-size random drop costs.
- **The rest is noise.** The other scenes (cha, nyc, cbus, …) have seed spreads of ±0.3–0.8, larger
  than their means. The random-drop curve is itself noisy below 20K games, so `excess` for small
  scenes is unreliable.
- **Effects are small.** The biggest is about 0.1% of the loss.

## fpkql by cabinet

5 seeds. Table in [`results_cabinet_fpkql.md`](results_cabinet_fpkql.md); plot in
`results_cabinet_fpkql.png`. Each run drops either one cabinet, all of fpkql, or all of fpkql
except one cabinet.

- **No single cabinet is the culprit.** Dropping any one cabinet (3–6K games) gives a change
  between -0.15 and +0.27, with seeds disagreeing in sign. A same-size random drop is noisy at
  about ±0.5 per seed, so per-cabinet effects under about 0.4 can't be detected.
- **The harm needs most of fpkql together.** Dropping all of fpkql gives -0.44. Keeping any one
  cabinet back gives back part of the gain (-0.29 to +0.05) but none brings it all back. The effect
  looks spread across the scene rather than concentrated in one cabinet.
- **kqntx is the weak lead.** It has the most negative single drop (-0.15), and keeping it back
  erases nearly the whole gain (+0.05). Neither number is significant on its own.
- **kqagg helps its own tournaments.** It has 46 of fpkql's 59 tournament holdout games, and dropping
  it raises loss on them (d_in +1.26). Dropping all of fpkql also hurts fpkql's own tournaments
  (d_in +0.53) while helping everyone else's (d_out -0.52).
- **Interpretation:** fpkql likely plays differently from other scenes. 27K games of it pull the
  model toward fpkql patterns at the expense of other tournaments. Down-weighting fpkql, rather than
  dropping it, might keep the in-scene benefit and remove the out-of-scene cost.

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

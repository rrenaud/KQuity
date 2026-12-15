# scene_tiers/

Follow-up to Asher's tournament-tier suggestion (locals / regionals / majors by scene count).
Report for Asher: `report.html` (published as an artifact).

[Findings](#findings) · [Files](#files) · [Running](#running)

## Findings

- Tier labels from KQTrueSkill's `kqtrueskill/tiers.py` (branch `claude/hopeful-brahmagupta-vw2cry`) sort events sensibly:
  7@7s, PDX monthlies and FPKQL seasons are local; West Circuits regional or major; KQ 45, Camp KQ, GDC, BumbleBash major.
- Ratings are calibrated across scenes: on 2,293 cross-scene regional/major games (2023+, 51 events), no home scene's
  actual-minus-predicted win rate has a 95% interval excluding 0; favourites predicted 69.4%, won 69.7%. Teams with the least
  away experience are not overrated (won 53.4% vs 51.2% predicted).
- Weighting cross-scene games: best fixed weight (1.25-1.5x, hindsight) -1.5 to -1.9 millibits on cross-scene games, CI spans 0;
  chosen per half-year it is +3.0 [+1.3, +4.8] on all regional + major games. Tier weight major x2 helps cross-scene games
  (-2.3, n.s.) but hurts same-scene games at majors (+6.8 [+3.7, +10.0]), which are 74% of them.

## Files

- `cross_scene.py` → `cross_scene.json`: calibration by home scene and by away experience.
- `cross_weight.py` → `cross_weight.json`: cross-scene weight sweep and rolling choice; tier weights split by cross/same-scene.

## Running

From a KQTrueSkill checkout on that branch, with the Rust kernel built and `kq_tournament_sheets` beside it:

```bash
KQ_DATA_ROOT=.. KQ_HM=slim python path/to/cross_scene.py cross_scene.json
```

Uses the slim snapshot (352 / 56 / 34 tournaments vs 458 / 68 / 45 on the full export).

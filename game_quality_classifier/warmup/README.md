# Warmup labels and model

Copied from KQTrueSkill (`data/warmup_model.lgb`, `data/warmup_model.json`, built by
`scripts/warmup_classifier.py`). The model scores a game's chance of being a tournament warmup from
FEATURE_COLUMNS plus warrior- and speed-gate tag counts (`wings_tags`, `speed_tags`).

`labels.csv` holds the golden labels from HiveMind tournament match records:
- label 1, why `over_score`: the first game of a complete match with more games than its score.
- label 0, why `adds_up`: games of matches whose game count equals their score.

Matches flagged `is_warmup` are left out, because their games look like real games.

`../warmup_aware.py` uses these to build and compare the warmup-aware quality filter.

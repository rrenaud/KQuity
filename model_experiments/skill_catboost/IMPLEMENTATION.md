# Skill-aware CatBoost win model and martingale checks: implementation plan

[Goal](#goal) · [What exists](#what-exists) · [Setup](#setup) · [Tasks](#tasks) · [Decision rules](#decision-rules) · [Traps](#traps) · [Deliverables](#deliverables)

## Goal

Find the best KQuity win-probability model. Start from the 54-feature berry CatBoost (`models/catboost_599`, 599 trees, the strongest model so far). Then answer two questions:

1. Do pregame player-skill features (KQTrueSkill) improve it robustly?
2. Is the model's win probability a martingale, and which features fix the places where it is not?

The first run ([RESULTS_2026-12-15.md](RESULTS_2026-12-15.md)) found:

- Two skill features (team skill gap + known seats) cut tournament log loss by 0.026, and by 0.048 on rated games.
- The martingale violations depend on the population. Tournament and competitive games overreact near 50% (R 1.04–1.09, mean reversion). Casual games under-react (R 0.87, momentum).

The working hypothesis: a model averaged over all populations has the wrong volatility for each one. If so, a lobby-level feature (absolute skill, not only the gap) should flatten R across populations and improve loss.

## What exists

- `models/catboost_599/`: the reference model (`model.cbm`, P(blue wins)), its frozen berry weights (`berry_weights.json`, **different from** the repo's `berry_difficulty_weights.json`) and its original evaluation.
- `model_experiments/skill_catboost/run.py`: the whole experiment.
  - Python materialization, parallel over game chunks, with catboost_599's weights installed into `fast_materialize.BERRY_DIFFICULTY_WEIGHTS`.
  - Training of any feature set in `MODELS`, plus scoring.
  - Martingale statistics: R with a game-bootstrap CI, binned drift, drift slope, lag-1 step correlation, and R by lobby-skill tercile among rated games.
  - `--check` verifies parity: pref599 must score **0.508112** on the tournament holdout (it does: bit-identical to the Rust materializer).
- `model_experiments/skill_catboost/fetch_data.sh`: downloads the data bundle (GitHub release `skill-catboost-data-v1`, 94 MB) into `data/skill_catboost/` and checks sha256:
  - `train_pre2026.kqg`: the exact 182,447 pre-2026-01-16 quality-ranked training games of catboost_599.
  - `eval2026_{tourn,competitive,casual,late_tourn26_wide}.kqg`: the fresh-2026 holdouts (10,168 / 10,000 / 10,000 / 1,238 games).
  - `pregame_ratings.parquet`: KQTrueSkill production pregame replay for 220,064 games. Per seat: `mu`, `sigma`, `games`, `anon`. Per game: `skill_logit_blue` = (μ_blue − μ_gold)/√(σ²_b + σ²_g + 2β²) and `side_logit_blue`. Player ids are removed. Ratings are strictly pregame: no game updates its own row.

Feature sets already defined in `run.py`:

| name | features after the 54 | swap rule under blue/gold augmentation |
|---|---|---|
| cb54 | none (control: retrain of catboost_599's recipe) | |
| cb56 | skill_logit_blue, known_seats | logit negated, seats same |
| cb58 | + lobby_mu (mean μ of known seats), lobby_sigma (mean σ of all 10 seats) | both same |
| cb58t | skill_logit_blue, known_seats, blue_mu, gold_mu (mean μ of each team's known seats) | blue_mu ↔ gold_mu |

## Setup

```bash
pip install catboost pandas pyarrow zstandard numpy   # Python 3.11–3.13: on 3.14 the stdlib _types shadows the repo's _types.py
bash model_experiments/skill_catboost/fetch_data.sh
python model_experiments/skill_catboost/run.py --check
python model_experiments/skill_catboost/run.py --limit 3000 --rounds 30 --models cb54,cb58 --out /tmp/smoke   # ~15 s
```

If `fetch_data.sh` cannot reach `github.com/.../releases/download` (blocked by network policy), stop and report it. Do not substitute other data.

A full run (`--models cb54,cb56,cb58,cb58t`) took a few minutes on 32 cores. Each CatBoost fit is about 2 minutes at 16 threads on ~5.4M augmented states, and peak memory is about 4 GB. On a small container, expect 10–20 minutes per model: run models in separate invocations (`--out` per seed) if time limits bite. `nproc` and `free -g` first.

## Tasks

1. **Reproduce.** `run.py --models cb54,cb56 --seed 0`.
   - cb54 must match pref599 within noise (|Δ| ≲ 0.0003 on every set).
   - cb56 must reproduce RESULTS_2026-12-15 (tournament Δ ≈ −0.026, competitive ≈ −0.006).
   - Its state sample differs slightly from the prune run (Python RNG vs Rust).
2. **Seeds.** Seeds 1 and 2 for cb54 and cb56 (`--seed 1 --out .../seed1`). Report mean ± spread of Δ across seeds next to the per-seed game-level SE.
3. **Is volatility tied to lobby level?** For pref599 and cb56, read `mart_lobby_t0..t2` (R by lobby_mu tercile among rated games) on tournament and competitive games.
   - If R rises with lobby level, the hypothesis holds.
   - Also compute binned drift per tercile from `preds_*.npz` plus the ratings parquet, to see whether the mean reversion near 50% is concentrated in strong lobbies.
4. **Absolute skill.** Seeds 0–2 for cb58 and cb58t.
   - Does either beat cb56 on log loss (tournament, competitive, rated slice)?
   - Does either flatten R across terciles and move overall R toward 1?
   - Check `_hidden` scores too: they must stay within ~0.001 of cb54.
5. **Population signal for unrated games (optional, only if 3–4 support the hypothesis).** Casual games are almost never rated, so their momentum can't be fixed by ratings.
   - Try known_seats = 0 instead of NaN for unrated games.
   - Note which signals would need new data (the game-quality classifier score; the cabinet/scene). Don't build them here.
6. **Write up** `RESULTS_<date>.md` in the same format as RESULTS_2026-12-15.md, with a linkable table of contents. Name the recommended model and save its `.cbm` alongside. Do not repoint `current_preferred_model.mdl`.

## Decision rules

- A variant beats another only if its mean Δ log loss is negative on tournament **and** competitive games across 3 seeds, and larger than both the seed spread and 2 game-level SE.
- Count a martingale improvement (R closer to 1, smaller binned drift, lag-1 closer to 0) only together with equal or better log loss. Smoothing lowers R without adding information: cb56_hidden has R nearer 1 than cb54 and slightly worse loss.
- Report per-game log loss: event losses are averaged within each game, then games are averaged (`game_loss`). This matches catboost_599's evaluation.json.
- The 2026 holdouts have already informed earlier choices, so say so. They are not an untouched final test.

## Traps

- **Berry weights.** `run.py` overwrites `fast_materialize.BERRY_DIFFICULTY_WEIGHTS` at import time. Any other materialization of states for catboost-family models must do the same, or the 54 columns are wrong without any error. `--check` catches this.
- **NaN means "unknown".** Unrated games and dropout games both have all skill features NaN; CatBoost's default `nan_mode=Min` handles it. Drop all of a model's skill features together, never one at a time.
- **Swap augmentation.** Every new pregame feature needs a `SWAP` entry: antisymmetric (negate), symmetric (same), or a blue/gold pair (swap). A wrong rule leaks a side bias into the model.
- **No leakage.** Use only `pregame_ratings.parquet` columns: they are computed before each game. Never use ratings updated by the target game or later ones. Do not use `side_logit_blue` without thinking through the swap rule. After team-swap augmentation it is the advantage of the side the relabelled team actually stood on, so it is negated.
- **Drift z-scores** in `results.json` treat steps as independent. Within-game correlation makes them overconfident: use the game-bootstrap R CI for inference.
- `pref599` is P(blue wins), like every model here.

## Deliverables

Commit to this branch (`skill-catboost-cloud`):

- `run.py` changes and any new analysis script;
- `RESULTS_<date>.md`;
- the recommended model `.cbm` (small: ~1.3 MB);
- `results.json` per seed.

Do not commit `data/` or the full `out/` (the npz predictions are large).

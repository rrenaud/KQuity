# Handoff: temporal-quality data selection (moved from laptop to prune, 2026-12-08)

> **Superseded 2026-12-09:** the generalization run finished (with the `set_weight` fix), and the work moved to a fresh
> 2026 holdout. The current state is in [README.md](README.md#fresh-2026-holdout). The notes below are the 2026-12-08 handoff.

[Where things are](#where-things-are) · [State of results](#state-of-results) · [Resume](#resume) · [Open questions](#open-questions)

Work continues in **prune:~/projects/KQuity-tq**, a full copy of the laptop's KQuity working tree
(git at main `7807fa1` plus uncommitted work). Nothing from this project is committed yet. Commit from prune.
The laptop copy is frozen; its disk was full.

## Where things are

- Python: `~/envs/kquity/bin/python` (lightgbm 4.7.0, pandas 3.0.6). Rust: `kq-rs/target/release/kq` (built on prune; needs `~/.cargo/bin` on PATH).
- Data symlinks point to `~/projects/KQ_hivemind_data/` (checksums match the laptop).
- `temporal_quality/README.md` is the write-up. Published page: https://claude.ai/artifact/HhKua2JCgJFGtGDL6Prcah (source `temporal_quality/report.html`).
- `temporal_quality/cache/` (gitignored, regenerable): retrained quality classifier (`quality_model_bag*.mdl`), `scores.csv` for all 925K games,
  `unfiltered_all.bin` (917K encoded games), `games_feat.parquet` (sessions, ctx, tow), `sel_*.bin` selections,
  `pregame_ratings.parquet` (KQTrueSkill pregame ratings, 61K games, made on prune with `player_ratings/kqtrueskill_pregame.py`
  using `~/projects/KQTrueSkill/.venv/bin/python`).
- `temporal_quality/models/`: capacity sweep models (`<sel>_<L>l_<T>t_s<seed>.mdl` + metrics json), `gen_*` generalization models.

## State of results

- Selection runs 1–3 (`results_selection*.json`): smaller is better (60K beats 120K beats 180K beats 250K); light session context
  (`z + 0.5·ctx`) helps; time-of-week prior mostly swaps fpkql out for sf/kqpdx.
- Capacity sweep (`models/*.json`): 100×100 is fine for small sets. Best: `b05tow1_60k` 100×100, holdout 0.56581 (seed 0),
  3-seed average 0.56546 vs current preferred 0.56705.
- **Generalization run interrupted at 16/31** (`results_generalization.json`, resumable): 10% of cabinet-days held out from
  training; eval sets late_tourn / tourn (all rounds) / competitive / casual; per-game losses for skill cuts.
  Arms include instance weighting (top N0 weight 1, then `exp(-(rank-N0)/D)` to 300K games).

## Resume

```
cd ~/projects/KQuity-tq
export PATH=$HOME/.cargo/bin:$PATH
cw-job run --name "KQuity generalization: held-out days, skill, instance weighting" --total 30 --detach -- \
  env PYTHONUNBUFFERED=1 ~/envs/kquity/bin/python temporal_quality/generalization.py --seeds 0 1 2
~/envs/kquity/bin/python temporal_quality/skill_breakdown.py   # -> results_generalization.md
```

Then answer the user's open question: are the small, tournament-tuned selections overfitting late-tournament play at
the cost of general performance (competitive/casual eval sets, skill quartiles)? Does instance weighting keep the gain without that cost?

## Open questions

- **Newer tournament holdout (needs the user's go-ahead to fetch).** `kq_tournament_sheets/cache/hivemind/games_by_match/` lists
  9,737 tournament games newer than our data (Jan–Nov 2026); only 570 have event logs. The fetcher `scripts/update_export.py`
  is on the unmerged local branch `worktree-agent-add3a9982cc923203` of `~/projects/KQTrueSkill` (2 req/s, ~1.5–3 h).
- Use each cabinet's real `time_zone` (in the cached HiveMind game records) instead of `SCENE_TZ` in `time_of_week.py`.
- Size curve below 60K; fit context weights to a held-out label instead of hand-set β/γ.
- The current preferred model only excluded holdout game ids (not same-day games), so head-to-heads slightly favor it.

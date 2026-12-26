#!/bin/bash
# Queen style on the 26-action targets (intents_skd: speed kills split out and deaths by killer: die_by_soldier |
# queen | speed_soldier | snail; build_speed_kills.py --set intents_skd), with the 3-tier skill + scene context built
# from Pacific-dated pre-game ratings (the earlier UTC dating leaked same-night results; fixed 2026-12-23), and the
# time context (+time: era trend in years since 2022-09-01 plus a game-version-group vector).
# The pretrained next-action head is widened: each new class starts as a copy of its parent, the parent's
# probability split evenly. Settings: the queens_search_ctx best.
# 1. Fold 0: anon, ids, anon+ctx, ids+ctx, anon+ctx+time, ids+ctx+time.
# 2. All games, 3 epochs: ids+ctx+time embedding map.
set -euo pipefail
cd /home/rrenaud/.t3/worktrees/KQuity/t3-001cf8da-4a825b0cd9c1b9d0
P=/home/rrenaud/envs/pytorch/bin/python
H=state_seq/runs/queens_search_ctx/search.json
X="--context-file context_t3 --intents intents_skd --hp-from $H"
$P -u state_seq/queen_style.py --tag queens_v6_skd --folds 0 --epochs 2 --configs anon,ids,anon+ctx,ids+ctx,anon+ctx+time,ids+ctx+time $X
$P -u state_seq/queen_style.py --tag queens_all_skd --folds -1 --configs ids+ctx+time --epochs 3 $X

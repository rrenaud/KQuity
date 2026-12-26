#!/bin/bash
# Queen style with speed kills split out (intents_sk, 23 actions: kill_speed_soldier, kill_speed_worker; build_speed_kills.py)
# and the 3-tier skill context. The pretrained next-action head is widened: each new class starts as a copy of its
# parent with the parent's probability split in half. Settings: the queens_search_ctx best.
# 1. Fold 0: anon, ids, anon+ctx, ids+ctx (a fresh no-identity baseline, since the target set changed).
# 2. All games, 3 epochs: ids+ctx embedding map.
set -euo pipefail
cd /home/rrenaud/.t3/worktrees/KQuity/t3-001cf8da-4a825b0cd9c1b9d0
P=/home/rrenaud/envs/pytorch/bin/python
H=state_seq/runs/queens_search_ctx/search.json
$P -u state_seq/queen_style.py --tag queens_v5_sk --folds 0 --epochs 2 --configs anon,ids,anon+ctx,ids+ctx --context-file context_t3 --intents intents_sk --hp-from $H
$P -u state_seq/queen_style.py --tag queens_all_sk --folds -1 --configs ids+ctx --epochs 3 --context-file context_t3 --intents intents_sk --hp-from $H

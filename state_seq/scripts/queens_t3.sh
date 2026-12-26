#!/bin/bash
# Queen style with coarse context: queen rating and each team's drone mean rating in 3 tiers each, plus scene
# (cache_scale/queens/all/context_t3.npy, build_queen_context.py --tiers 3). Exact ratings let the context identify
# the queen (87% top-1 with scene, fold 0); tiers bring that to 40%. Settings: the queens_search_ctx best.
# 1. Fold 0: anon+ctx, ids+ctx (anon and ids are queens_v3's, copied into runs/queens_v4).
# 2. All games, 3 epochs: ids+ctx embedding map for clustering.
set -euo pipefail
cd /home/rrenaud/.t3/worktrees/KQuity/t3-001cf8da-4a825b0cd9c1b9d0
P=/home/rrenaud/envs/pytorch/bin/python
H=state_seq/runs/queens_search_ctx/search.json
$P -u state_seq/queen_style.py --tag queens_v4 --folds 0 --epochs 2 --configs anon,ids,anon+ctx,ids+ctx --context-file context_t3 --hp-from $H
$P -u state_seq/queen_style.py --tag queens_all_t3 --folds -1 --configs ids+ctx --epochs 3 --context-file context_t3 --hp-from $H

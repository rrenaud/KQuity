#!/bin/bash
# Queen style with skill and scene context (build_queen_context.py) and a queen-inference head.
# 1. Search (fold 0, 40% of its training games, 1 epoch, 12 GP trials): objective = identity gain,
#    CE(ids+ctx) - CE(anon+ctx) on fold 0's early-stopping games; wider learning rates; w_ne >= 0.1.
# 2. Best settings at full scale on fold 0 (held-out test games): anon, ids, anon+ctx, ids+ctx, ids+ctx+id, ids+ctx+id+noscene (scene also hidden).
#    Context gain, identity gain with and without context, queen inference from games with the queen hidden.
# 3. All-games fits (3 epochs; the 2-epoch fit was still improving): ids+ctx, ids+ctx+id and ids+ctx+id+noscene embedding maps.
set -euo pipefail
cd /home/rrenaud/.t3/worktrees/KQuity/t3-001cf8da-4a825b0cd9c1b9d0
P=/home/rrenaud/envs/pytorch/bin/python
$P -u state_seq/queen_search.py --tag queens_search_ctx --trials 12 --n-init 5 --train-frac 0.4 --epochs 1
H=state_seq/runs/queens_search_ctx/search.json
$P -u state_seq/queen_style.py --tag queens_v3 --folds 0 --epochs 2 --configs anon,ids,anon+ctx,ids+ctx,ids+ctx+id,ids+ctx+id+noscene --hp-from $H
$P -u state_seq/queen_style.py --tag queens_all_ctx --folds -1 --configs ids+ctx,ids+ctx+id,ids+ctx+id+noscene --epochs 3 --hp-from $H

#!/bin/bash
# The strongest non-identity worker model on the 29-action targets (PLAYER_EMBEDDINGS_VALIDITY.md section 3): queen
# embeddings, context, time, head and seat state but no worker identity (q+ctx+time+head+seat), fold 0, tag
# players_skdbg, so identity gains (single, wd24, forms) are measured per form on top of it.
set -euo pipefail
cd /home/rrenaud/.t3/worktrees/KQuity/t3-001cf8da-4a825b0cd9c1b9d0
P=/home/rrenaud/envs/pytorch/bin/python
H=state_seq/runs/queens_search_ctx/search.json
echo "git $(git rev-parse HEAD) (+ uncommitted state_seq/*.py); start $(TZ=America/Los_Angeles date)"
$P -u state_seq/player_style.py --tag players_skdbg --folds 0 --epochs 2 --intents intents_skdbg \
  --configs 'q+ctx+time+head+seat,qw+ctx+time+head+seat,qw+ctx+time+head+seat+wd24,qw+ctx+time+head+seat+forms+wd8' \
  --init-queen 'state_seq/runs/queens_v7_skdbg/ids+ctx+time_f{k}.pt' --compare-tag queens_v7_skdbg --hp-from $H
echo "end $(TZ=America/Los_Angeles date)"

#!/bin/bash
# Per-player style: queen and worker embeddings (player_style.py; worker seats from build_worker_ids.py).
# 26-action targets, 3-tier skill + scene + time context, queens_search_ctx hyperparameters.
# 1. Fold 0, 2 epochs: anon, q (queens known), w (workers known), qw (both), all +ctx+time.
# 2. All games, 3 epochs: qw+ctx+time, for the queen and worker embedding maps.
set -euo pipefail
cd /home/rrenaud/.t3/worktrees/KQuity/t3-001cf8da-4a825b0cd9c1b9d0
P=/home/rrenaud/envs/pytorch/bin/python
X="--hp-from state_seq/runs/queens_search_ctx/search.json"
$P -u state_seq/player_style.py --tag players_v1 --folds 0 --epochs 2 --configs anon+ctx+time,q+ctx+time,w+ctx+time,qw+ctx+time $X
$P -u state_seq/player_style.py --tag players_all --folds -1 --epochs 3 --configs qw+ctx+time $X

#!/bin/bash
# All-games fit (fold -1, 3 epochs) of the full seat model with worker identity, for the worker style map.
# Starts from the all-games queen-only model queens_all_skd/ids+ctx+time_f-1 (the queen map's).
set -euo pipefail
cd /home/rrenaud/.t3/worktrees/KQuity/t3-001cf8da-4a825b0cd9c1b9d0
P=/home/rrenaud/envs/pytorch/bin/python
D=state_seq/runs/players_all_seat; mkdir -p $D
cp state_seq/player_style.py $D/player_style.py.snapshot
echo "git $(git rev-parse HEAD) (+ uncommitted state_seq/player_style.py); start $(TZ=America/Los_Angeles date)"
$P -u state_seq/player_style.py --tag players_all_seat --folds -1 --epochs 3 --configs 'qw+ctx+time+head+seat' \
  --init-queen 'state_seq/runs/queens_all_skd/ids+ctx+time_f{k}.pt' \
  --hp-from state_seq/runs/queens_search_ctx/search.json
echo "end $(TZ=America/Los_Angeles date)"

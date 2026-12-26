#!/bin/bash
# Out-of-fold seat model: qw+ctx+time+head+seat on folds 1-4 (fold 0 is players_v2), same recipe as fold 0:
# per fold, first the queen-only model (queen_style.py ids+ctx+time, the queens_v6_skd recipe), then the seat model
# started from it. Together with fold 0 this gives held-out predictions on every game.
set -euo pipefail
cd /home/rrenaud/.t3/worktrees/KQuity/t3-001cf8da-4a825b0cd9c1b9d0
P=/home/rrenaud/envs/pytorch/bin/python
H=state_seq/runs/queens_search_ctx/search.json
mkdir -p state_seq/runs/players_v2
cp state_seq/player_style.py state_seq/runs/players_v2/player_style.oof.py.snapshot
cp state_seq/queen_style.py state_seq/runs/players_v2/queen_style.oof.py.snapshot
echo "git $(git rev-parse HEAD) (+ uncommitted state_seq/*.py); start $(TZ=America/Los_Angeles date)"
for k in 1 2 3 4; do
  echo "== fold $k queen-only $(TZ=America/Los_Angeles date)"
  $P -u state_seq/queen_style.py --tag queens_v6_skd --folds $k --epochs 2 --configs ids+ctx+time \
    --context-file context_t3 --intents intents_skd --hp-from $H
  echo "== fold $k seat model $(TZ=America/Los_Angeles date)"
  $P -u state_seq/player_style.py --tag players_v2 --folds $k --epochs 2 --configs 'qw+ctx+time+head+seat' \
    --init-queen 'state_seq/runs/queens_v6_skd/ids+ctx+time_f{k}.pt' --hp-from $H
done
echo "end $(TZ=America/Los_Angeles date)"

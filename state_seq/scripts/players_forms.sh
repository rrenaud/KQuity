#!/bin/bash
# Worker forms (fold 0, 2 epochs, whole model trains from queens_v6_skd/ids+ctx+time_f0): '+forms' gives each worker
# three embeddings, picked at each state by the worker's seat flags: drone (with or without speed), warrior, speed
# warrior. Compared with the single-embedding runs, linked in (not rerun):
#   qw+ctx+time+head+seat        16 numbers (players_v2)
#   ...+wd8 / ...+wd32           8 / 32 numbers (players_v3)
#   ...+forms+wd8                3 x 8
#   ...+forms                    3 x 16
set -euo pipefail
cd /home/rrenaud/.t3/worktrees/KQuity/t3-001cf8da-4a825b0cd9c1b9d0
P=/home/rrenaud/envs/pytorch/bin/python
D=state_seq/runs/players_forms; mkdir -p $D
for f in 'qw+ctx+time+head+seat_f0.npz' 'qw+ctx+time+head+seat_f0.json' 'emb_qw_ctx_time_head_seat_f0.npz'; do
  [ -e "$D/$f" ] || ln -s "../players_v2/$f" "$D/$f"
done
for w in wd8 wd32; do
  for f in "qw+ctx+time+head+seat+${w}_f0.npz" "qw+ctx+time+head+seat+${w}_f0.json" "emb_qw_ctx_time_head_seat_${w}_f0.npz"; do
    [ -e "$D/$f" ] || ln -s "../players_v3/$f" "$D/$f"
  done
done
cp state_seq/player_style.py $D/player_style.py.snapshot
echo "git $(git rev-parse HEAD) (+ uncommitted state_seq/player_style.py); start $(TZ=America/Los_Angeles date)"
$P -u state_seq/player_style.py --tag players_forms --folds 0 --epochs 2 \
  --configs 'qw+ctx+time+head+seat+forms+wd8,qw+ctx+time+head+seat+forms' \
  --init-queen 'state_seq/runs/queens_v6_skd/ids+ctx+time_f{k}.pt' \
  --hp-from state_seq/runs/queens_search_ctx/search.json
echo "end $(TZ=America/Los_Angeles date)"

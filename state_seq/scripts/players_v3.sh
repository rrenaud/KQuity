#!/bin/bash
# players_v3 (fold 0, 2 epochs, whole model trains from the queen-only model queens_v6_skd/ids+ctx+time_f0):
#   q+ctx+time+head+seat           seat state in and out, workers anonymous: what worker identity adds on top of it
#   qw+ctx+time+head+seat          (players_v2, dim 16, linked in, not rerun)
#   qw+ctx+time+head+seat+wd{4,8,32,64}  worker embedding size sweep (queens stay at 16, the checkpoint's)
set -euo pipefail
cd /home/rrenaud/.t3/worktrees/KQuity/t3-001cf8da-4a825b0cd9c1b9d0
P=/home/rrenaud/envs/pytorch/bin/python
D=state_seq/runs/players_v3; mkdir -p $D
for f in 'qw+ctx+time+head+seat_f0.npz' 'qw+ctx+time+head+seat_f0.json' 'qw+ctx+time+head+seat_f0.pt' \
         'emb_qw_ctx_time_head_seat_f0.npz'; do
  [ -e "$D/$f" ] || ln -s "../players_v2/$f" "$D/$f"
done
cp state_seq/player_style.py $D/player_style.py.snapshot
echo "git $(git rev-parse HEAD) (+ uncommitted state_seq/player_style.py); start $(TZ=America/Los_Angeles date)"
$P -u state_seq/player_style.py --tag players_v3 --folds 0 --epochs 2 \
  --configs 'q+ctx+time+head+seat,qw+ctx+time+head+seat+wd8,qw+ctx+time+head+seat+wd32,qw+ctx+time+head+seat+wd4,qw+ctx+time+head+seat+wd64' \
  --init-queen 'state_seq/runs/queens_v6_skd/ids+ctx+time_f{k}.pt' \
  --hp-from state_seq/runs/queens_search_ctx/search.json
echo "end $(TZ=America/Los_Angeles date)"

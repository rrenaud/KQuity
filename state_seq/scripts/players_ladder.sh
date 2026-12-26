#!/bin/bash
# Embedding-size ladder for workers (fold 0, 2 epochs, whole model trains from queens_v6_skd/ids+ctx+time_f0):
# '+ladder': a worker with n seat-games uses only the first 2 * 2^floor(log2(n / 20)) embedding numbers (capped
# at the embedding size), the rest held at 0; '+mwN': workers with >= N seat-games get an embedding (default 50).
#   qw+ctx+time+head+seat                 baseline (players_v2, linked in, not rerun)
#   ...+ladder                            same workers, fewer numbers for the thinner ones
#   ...+mw20                              more workers (>= 20 games), all with 16 numbers
#   ...+ladder+mw20                       more workers, ladder
#   ...+ladder+mw20+wd32                  ladder up to 32 numbers for the heaviest (>= 320 games)
# The report's "workers known" uses the baseline's known set (>= 50 games), so all rows compare the same slots.
set -euo pipefail
cd /home/rrenaud/.t3/worktrees/KQuity/t3-001cf8da-4a825b0cd9c1b9d0
P=/home/rrenaud/envs/pytorch/bin/python
D=state_seq/runs/players_ladder; mkdir -p $D
for f in 'qw+ctx+time+head+seat_f0.npz' 'qw+ctx+time+head+seat_f0.json' 'qw+ctx+time+head+seat_f0.pt' \
         'emb_qw_ctx_time_head_seat_f0.npz'; do
  [ -e "$D/$f" ] || ln -s "../players_v2/$f" "$D/$f"
done
cp state_seq/player_style.py $D/player_style.py.snapshot
echo "git $(git rev-parse HEAD) (+ uncommitted state_seq/player_style.py); start $(TZ=America/Los_Angeles date)"
$P -u state_seq/player_style.py --tag players_ladder --folds 0 --epochs 2 \
  --configs 'qw+ctx+time+head+seat+ladder,qw+ctx+time+head+seat+ladder+mw20,qw+ctx+time+head+seat+mw20,qw+ctx+time+head+seat+ladder+mw20+wd32' \
  --init-queen 'state_seq/runs/queens_v6_skd/ids+ctx+time_f{k}.pt' \
  --hp-from state_seq/runs/queens_search_ctx/search.json
echo "end $(TZ=America/Los_Angeles date)"

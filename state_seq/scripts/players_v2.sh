#!/bin/bash
# Queens first, then workers, with per-seat worker state (build_seat_state.py) -- fold 0, 2 epochs.
# All start from the queen-only model queens_v6_skd/ids+ctx+time_f0 (queens known throughout).
# Frozen queen model (only worker-side output parameters learn; queen predictions unchanged):
#   q+ctx+time            worker action prior only, workers anonymous (baseline)
#   qw+ctx+time           + worker identity through the action prior
#   q+ctx+time+head       shared worker head with seat flags + seat class, workers anonymous
#   qw+ctx+time+head      shared worker head with seat state and worker identity
# Whole model trains:
#   qw+ctx+time+head+seat seat state and worker identity also into the GRU input
set -euo pipefail
cd /home/rrenaud/.t3/worktrees/KQuity/t3-001cf8da-4a825b0cd9c1b9d0
P=/home/rrenaud/envs/pytorch/bin/python
$P -u state_seq/player_style.py --tag players_v2 --folds 0 --epochs 2 \
  --configs q+ctx+time,qw+ctx+time,q+ctx+time+head,qw+ctx+time+head,qw+ctx+time+head+seat \
  --init-queen 'state_seq/runs/queens_v6_skd/ids+ctx+time_f{k}.pt' \
  --hp-from state_seq/runs/queens_search_ctx/search.json

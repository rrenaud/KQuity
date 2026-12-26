#!/bin/bash
# Bump assists, snail resists and gate delays as new per-player actions (intents_skdbg, 29 actions; build_bump_assists.py,
# build_speed_kills.py --set intents_skdbg). Fold 0, the players_v2 recipe on the new targets:
# snail_resist: the rider bumps an opposing queen or warrior while riding or within 1 s of getting off, and survives
# the next second. gate_delay: a drone bumps an opposing drone out of a gate it had started to use.
#   1. queen-only model, queen_style.py ids+ctx+time (tag queens_v7_skdbg)
#   2. player_style.py qw+ctx+time+head+seat started from it, and the same with '+forms+wd8' (tag players_skdbg)
# The test npz files also keep each new action's predicted probability (p_new) for per-class evaluation.
set -euo pipefail
cd /home/rrenaud/.t3/worktrees/KQuity/t3-001cf8da-4a825b0cd9c1b9d0
P=/home/rrenaud/envs/pytorch/bin/python
H=state_seq/runs/queens_search_ctx/search.json
mkdir -p state_seq/runs/players_skdbg
cp state_seq/player_style.py state_seq/queen_style.py state_seq/build_intents.py state_seq/runs/players_skdbg/
echo "git $(git rev-parse HEAD) (+ uncommitted state_seq/*.py); start $(TZ=America/Los_Angeles date)"
echo "== queen-only $(TZ=America/Los_Angeles date)"
$P -u state_seq/queen_style.py --tag queens_v7_skdbg --folds 0 --epochs 2 --configs ids+ctx+time \
  --context-file context_t3 --intents intents_skdbg --hp-from $H
echo "== seat models $(TZ=America/Los_Angeles date)"
$P -u state_seq/player_style.py --tag players_skdbg --folds 0 --epochs 2 --intents intents_skdbg \
  --configs 'qw+ctx+time+head+seat,qw+ctx+time+head+seat+forms+wd8' \
  --init-queen 'state_seq/runs/queens_v7_skdbg/ids+ctx+time_f{k}.pt' --compare-tag queens_v7_skdbg --hp-from $H
echo "end $(TZ=America/Los_Angeles date)"

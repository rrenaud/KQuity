#!/bin/bash
# Disjoint-data stability: the fold-4 recipe (queen_style ids+ctx+time, then player_style qw+ctx+time+head+seat started
# from it) trained on only two of the five game parts. Parts {0,1} and {2,3} share no games; {1,2} shares half of
# each. All test on part 4 and start from the same pretrained GRU (ne+in+end_f4). See split_fit.py.
set -euo pipefail
cd /home/rrenaud/.t3/worktrees/KQuity/t3-001cf8da-4a825b0cd9c1b9d0
P=/home/rrenaud/envs/pytorch/bin/python
H=state_seq/runs/queens_search_ctx/search.json
mkdir -p state_seq/runs/players_halves
cp state_seq/player_style.py state_seq/queen_style.py state_seq/split_fit.py state_seq/runs/players_halves/
echo "git $(git rev-parse HEAD) (+ uncommitted state_seq/*.py); start $(TZ=America/Los_Angeles date)"
for parts in 01 23 12; do
  pp="${parts:0:1},${parts:1:1}"
  echo "== parts $pp queen-only $(TZ=America/Los_Angeles date)"
  $P -u state_seq/split_fit.py --parts $pp queen_style --tag queens_half$parts --folds 4 --epochs 2 \
    --configs ids+ctx+time --context-file context_t3 --intents intents_skd --hp-from $H
  echo "== parts $pp seat model $(TZ=America/Los_Angeles date)"
  $P -u state_seq/split_fit.py --parts $pp player_style --tag players_half$parts --folds 4 --epochs 2 \
    --configs 'qw+ctx+time+head+seat' --init-queen "state_seq/runs/queens_half$parts/ids+ctx+time_f{k}.pt" \
    --compare-tag queens_half$parts --hp-from $H
done
echo "end $(TZ=America/Los_Angeles date)"

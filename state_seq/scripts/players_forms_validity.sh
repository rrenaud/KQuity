#!/bin/bash
# Validity checks for the per-form worker embeddings (PLAYER_EMBEDDINGS_VALIDITY.md, "Applying this to per-role
# embeddings"), GPU parts:
#   5. stability per form on disjoint halves: the players_halves recipe (split_fit.py, parts {0,1} {2,3} {1,2}, test
#      part 4, intents_skd, started from queens_half*) with '+forms+wd8'. Tags players_half{01,23,12}_forms.
#   3. equal-capacity control: a single 24-d worker embedding (= 3 x 8) on fold 0, intents_skdbg, next to the
#      players_skdbg baseline (16-d) and +forms+wd8. Tag players_skdbg (that script skips finished configs).
set -euo pipefail
cd /home/rrenaud/.t3/worktrees/KQuity/t3-001cf8da-4a825b0cd9c1b9d0
P=/home/rrenaud/envs/pytorch/bin/python
H=state_seq/runs/queens_search_ctx/search.json
mkdir -p state_seq/runs/players_forms_validity
cp state_seq/player_style.py state_seq/queen_style.py state_seq/split_fit.py state_seq/runs/players_forms_validity/
echo "git $(git rev-parse HEAD) (+ uncommitted state_seq/*.py); start $(TZ=America/Los_Angeles date)"
for parts in 01 23 12; do
  pp="${parts:0:1},${parts:1:1}"
  echo "== parts $pp forms seat model $(TZ=America/Los_Angeles date)"
  $P -u state_seq/split_fit.py --parts $pp player_style --tag players_half${parts}_forms --folds 4 --epochs 2 \
    --configs 'qw+ctx+time+head+seat+forms+wd8' --init-queen "state_seq/runs/queens_half$parts/ids+ctx+time_f{k}.pt" \
    --compare-tag queens_half$parts --hp-from $H
done
echo "== fold 0 single wd24 $(TZ=America/Los_Angeles date)"
$P -u state_seq/player_style.py --tag players_skdbg --folds 0 --epochs 2 --intents intents_skdbg \
  --configs 'qw+ctx+time+head+seat,qw+ctx+time+head+seat+wd24,qw+ctx+time+head+seat+forms+wd8' \
  --init-queen 'state_seq/runs/queens_v7_skdbg/ids+ctx+time_f{k}.pt' --compare-tag queens_v7_skdbg --hp-from $H
echo "end $(TZ=America/Los_Angeles date)"

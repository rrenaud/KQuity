#!/bin/bash
# '+anonsc': unknown workers get the shared unknown row plus a learned offset per scene x seat class (x form with
# '+forms'), zero-initialised. Fold 0, intents_skdbg, tag players_skdbg (next to the baseline, wd24, forms and the
# no-worker-identity model; finished configs are skipped). Compare on workers all and on unknown slots.
set -euo pipefail
cd /home/rrenaud/.t3/worktrees/KQuity/t3-001cf8da-4a825b0cd9c1b9d0
P=/home/rrenaud/envs/pytorch/bin/python
H=state_seq/runs/queens_search_ctx/search.json
mkdir -p state_seq/runs/players_skdbg/anonsc_src
cp state_seq/player_style.py state_seq/queen_style.py state_seq/runs/players_skdbg/anonsc_src/
echo "git $(git rev-parse HEAD) (+ uncommitted state_seq/*.py); start $(TZ=America/Los_Angeles date)"
$P -u state_seq/player_style.py --tag players_skdbg --folds 0 --epochs 2 --intents intents_skdbg \
  --configs 'q+ctx+time+head+seat,qw+ctx+time+head+seat,qw+ctx+time+head+seat+wd24,qw+ctx+time+head+seat+forms+wd8,qw+ctx+time+head+seat+anonsc,qw+ctx+time+head+seat+forms+wd8+anonsc' \
  --init-queen 'state_seq/runs/queens_v7_skdbg/ids+ctx+time_f{k}.pt' --compare-tag queens_v7_skdbg --hp-from $H
echo "end $(TZ=America/Los_Angeles date)"

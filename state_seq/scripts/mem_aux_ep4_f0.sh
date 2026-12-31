#!/bin/bash
# Is the aux heads' gain a head start? Current online recipe (seat session memory, per-player stat attention, online
# ridge pregame logit), control (win probability only) vs aux1 (ne+in+end: next_event 0.3, intent_next 1, game_end 0.3),
# trained 4 epochs instead of 2 (4 evaluations per epoch). Fold 0, seeds 0 and 1, tag mem_aux_ep4.
# Compare with the 2-epoch arms in runs/mem_aux_scale (same seeds).
# usage: state_seq/scripts/mem_aux_ep4_f0.sh [extra train_gru_fast args, e.g. --limit-games 2000]   (through gpuq)
set -euo pipefail
cd "$(dirname "$0")/../.."
P=/home/rrenaud/envs/pytorch/bin/python
C=state_seq/cache_scale/queens
CFG="control=,aux1=next_event:0.3+intent_next:1+game_end:0.3"
echo "git $(git rev-parse HEAD) (+ uncommitted: $(git status --short | tr '\n' ' ')); start $(TZ=America/Los_Angeles date)"
$P -u state_seq/train_gru_fast.py --cache $C --folds 0 --seeds 0,1 --configs "$CFG" --memory seat --predict-cells 100000 \
  --tag mem_aux_ep4 --pregame oridge --rates attn --epochs 4 "$@"
echo "end $(TZ=America/Los_Angeles date)"

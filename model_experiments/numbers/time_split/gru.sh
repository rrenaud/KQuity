#!/bin/bash
# The GRU ablations of the numbers page on the causal split, one seed: gru.sh <seed> [smoke]
set -euo pipefail
cd ~/KQuity-causal; P=~/envs/pytorch/bin/python; s=$1
A="--cache state_seq/cache_scale/queens --tag causal --folds 0 --fold-by time --seeds $s --configs ne+in+end=next_event:0.3+intent_next:1+game_end:0.3 --predict-cells 100000"
[ "${2:-}" = smoke ] && A="$A --limit-games 2000 --epochs 1"
echo "seed $s start $(TZ=America/Los_Angeles date)"
$P -u state_seq/train_gru_fast.py $A --memory seat --pregame statsid --rates none,attn
$P -u state_seq/train_gru_fast.py $A --memory seat --pregame none --rates none,attn
$P -u state_seq/train_gru_fast.py $A --memory none --pregame none,strength
[ "${2:-}" = smoke ] || $P -u state_seq/train_gru_fast.py $A --memory seat --pregame strength,stats
echo "end $(TZ=America/Los_Angeles date)"

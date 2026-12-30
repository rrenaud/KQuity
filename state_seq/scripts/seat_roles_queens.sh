#!/bin/bash
# Does the seat-role encoding (seat_roles.py) help the session-memory GRU with seat attention? Queen cache, fold 0,
# online holdout (the committed results used the strict one that came before it). Arms: pid order (as before), role order, role order + side / place inputs to the attention tokens.
# Seeds are interleaved so a partial run still compares the arms. usage: seat_roles_queens.sh smoke | seat_roles_queens.sh "0 1 2"
set -euo pipefail
cd "$(dirname "$0")/../.."
P=/home/rrenaud/envs/pytorch/bin/python
A="--cache state_seq/cache_scale/queens --folds 0 --configs ne+in+end=next_event:0.3+intent_next:1+game_end:0.3 --memory seat --predict-cells 100000 --tag seat_roles"
echo "start $(TZ=America/Los_Angeles date)"; sha256sum seat_roles.py state_seq/train_gru_fast.py state_seq/session_memory.py
S=$1; X=""
[ "$S" = smoke ] && { S=0; X="--limit-games 2000 --epochs 1"; }
for s in $S; do
  $P -u state_seq/train_gru_fast.py $A $X --seeds $s --seat-order pid --rates attn
  $P -u state_seq/train_gru_fast.py $A $X --seeds $s --seat-order role --rates attn,attn-role
done
echo "end $(TZ=America/Los_Angeles date)"

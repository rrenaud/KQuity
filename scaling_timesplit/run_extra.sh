#!/bin/bash
# Second pass (after run_all.sh): 3rd seed at 100K/full for the main models, and the
# early-stopped LightGBM-54 control (num_leaves picked on val at 100K seed 0).
set -e
cd "$(dirname "$0")/.."
R="python scaling_timesplit/run.py"
for m in lgb52 lgb54 cb54; do for n in 100000 0; do $R train --model $m --size $n --seed 2; done; done
$R train --model lgb54es --size 100000 --seed 0 --hp 31
$R train --model lgb54es --size 100000 --seed 0 --hp 127
for s in 0 1 2; do for n in 10000 30000 100000 0; do $R train --model lgb54es --size $n --seed $s; done; done
$R predict
$R analyze

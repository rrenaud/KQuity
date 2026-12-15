#!/bin/bash
# Full pipeline, one model at a time (peak RSS stays ~4 GB). Re-running skips finished steps.
set -e
cd "$(dirname "$0")/.."
R="python scaling_timesplit/run.py"
$R split
$R materialize --seeds 0 1 2
# CatBoost depth selection on validation at 100K, seed 0
$R train --model cb54 --size 100000 --seed 0 --depth 6
$R train --model cb54 --size 100000 --seed 0 --depth 8
for m in lgb52 lgb54; do
  for s in 0 1; do for n in 10000 30000 100000 0; do $R train --model $m --size $n --seed $s; done; done
  for n in 10000 30000; do $R train --model $m --size $n --seed 2; done
done
for s in 0 1; do for n in 10000 30000 100000 0; do $R train --model cb54 --size $n --seed $s; done; done
for n in 10000 30000; do $R train --model cb54 --size $n --seed 2; done
$R predict
$R analyze

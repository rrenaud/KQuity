#!/bin/bash
# Quality check of the GRU speed options (bench_gru.py) at n25000, arm 2b, the scale_n25000_std_gru HPs.
# Reference: runs/scale_n25000_std_gru/2b_s{0,1,2} (original path).
set -euo pipefail
cd /home/rrenaud/KQuity-gru-rocm
P=/home/rrenaud/envs/train-rocm/bin/python
HP="--cache state_seq/cache_scale/n25000 --arms 2b --lr 0.0008374496868436813 --wd 0.007991823454611505 --dropout 0.04730977034757329 --max-epochs 11"
$P -u state_seq/train_rnn.py $HP --seeds 0 --tag gruopt_base_n25000
$P -u state_seq/train_rnn.py $HP --seeds 0,1,2 --tag gruopt_fast_n25000 --fast-data 1 --rnn-mode padded --amp fp16 --bucket 64
$P -u state_seq/train_rnn.py $HP --seeds 0,1,2 --tag gruopt_b64fp32_n25000 --fast-data 1 --rnn-mode padded --bucket 64

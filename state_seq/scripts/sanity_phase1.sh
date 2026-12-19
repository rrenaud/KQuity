#!/bin/bash
set -e
cd /home/rrenaud/KQuity
for INP in std ple-t; do
  /home/rrenaud/envs/pytorch/bin/python -u state_seq/train_mlp.py --arms 1a,1b,1c,1d,1e,1f,1g:1c --input $INP \
    --seeds 0 --lambdas 0.3 --max-epochs 1 --tag sanity_$INP
done

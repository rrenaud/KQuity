#!/bin/bash
# CatBoost-60, plain and with the causal strength + session numbers, on the same split; three seeds (CPU)
set -euo pipefail
cd ~/KQuity-causal
for s in 0 1 2; do CB_SEED=$s nice ~/envs/kquity/bin/python -u state_seq/catboost_pregame.py --arms cb60,cb60+pre --threads 24 --tag causal_s$s; done
echo ALLDONE

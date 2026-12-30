#!/bin/bash
# Online inputs of train_gru_fast.py for fold K (CPU, ~12 GB, run one fold at a time): player rates, the online ridge
# (pregame_online_fK.npz, online_ridge_online_fK.npz), then the causality test.
# usage: state_seq/scripts/prep_online.sh [K]
set -euo pipefail
cd "$(dirname "$0")/.."
K=${1:-0}
P=/home/rrenaud/envs/kquity/bin/python
echo "fold $K start $(TZ=America/Los_Angeles date)"
$P -u build_player_rates.py --fold $K
$P -u online_ridge.py --fold $K
$P -u test_online_inputs.py --fold $K
echo "end $(TZ=America/Los_Angeles date)"

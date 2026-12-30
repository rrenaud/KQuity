#!/bin/bash
# Win-probability-optimised player GRU (player_style.py --objective wp): same model, inputs and pretrained start
# (cv_n200000_cont ne+in+end_f<k>) as the intent-focused player runs, but the loss is the pretrained GRU's own
# (wp 1, players 1, ne 0.3, end 0.3; per-role queen / worker CE off) and early stopping is on WP log loss.
#   anon                                      WP fine-tune on the queen pool, no new inputs (control for more training)
#   anon+ctx+time                             + rating / scene / era context
#   qw+ctx+time                               + queen and worker identity embeddings
#   qw+ctx+time+head+seat+forms+wd8+anonsc    the best intent-objective config (players_skdbg)
# Reference: the same best config under --objective intent (players_wp_intentref), for its held-out WP log loss.
# usage: state_seq/scripts/players_wp.sh [folds, default 0]
set -euo pipefail
cd "$(dirname "$0")/../.."
P=/home/rrenaud/envs/pytorch/bin/python
F=${1:-0}
BEST='qw+ctx+time+head+seat+forms+wd8+anonsc'
echo "git $(git rev-parse HEAD); folds $F; start $(TZ=America/Los_Angeles date)"
$P -u state_seq/player_style.py --objective wp --tag players_wp --folds "$F" \
  --configs "anon,anon+ctx+time,qw+ctx+time,$BEST"
$P -u state_seq/player_style.py --objective intent --tag players_wp_intentref --folds "$F" --configs "$BEST"
echo "end $(TZ=America/Los_Angeles date)"

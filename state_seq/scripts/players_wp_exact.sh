#!/bin/bash
# The best player GRU config (WP objective) without coarsened inputs, against CatBoost-60 + pregame logits
# (catboost_pregame.py), fold 0:
#   players_wp_exact     --context-file context         exact KQTrueSkill ratings instead of the 3-4 tiers of context_t3
#   players_wp_pre       --context-file context_pre_f0  exact ratings + the strength and session pregame logits
#                                                        (pregame_logits.py, fitted on fold-0 training games only)
# A smoke test (--limit-games 600, tag *_smoke_limit600) runs first, so a broken input fails in a minute.
# usage: state_seq/scripts/players_wp_exact.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
P=/home/rrenaud/envs/pytorch/bin/python
BEST='qw+ctx+time+head+seat+forms+wd8+anonsc'
echo "git $(git rev-parse HEAD) (+ uncommitted: $(git status --short | tr '\n' ' ')); start $(TZ=America/Los_Angeles date)"
$P -u state_seq/player_style.py --objective wp --tag players_wp_pre_smoke_limit600 --folds 0 --configs "$BEST" \
  --context-file context_pre_f0 --limit-games 600 --epochs 1
$P -u state_seq/player_style.py --objective wp --tag players_wp_pre --folds 0 --configs "$BEST" --context-file context_pre_f0
$P -u state_seq/player_style.py --objective wp --tag players_wp_exact --folds 0 --configs "$BEST" --context-file context
echo "end $(TZ=America/Los_Angeles date)"

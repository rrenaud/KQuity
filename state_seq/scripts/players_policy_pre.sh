#!/bin/bash
# The best player-intent GRU config (policy objective: next-action NCE), fold 0, with the pregame inputs of the WP work:
#   players_pol_exact    --context-file context              exact KQTrueSkill ratings
#   players_pol_pre      --context-file context_pre_f0       + strength and session pregame logits
#   players_pol_sidteam  --context-file context_sidteam_f0   + statsid and session logits + 46 team-history inputs/team
# All fitted on fold-0 training games only. A smoke test (--limit-games 600, *_smoke_limit600) runs first.
# usage: state_seq/scripts/players_policy_pre.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
P=/home/rrenaud/envs/pytorch/bin/python
BEST='qw+ctx+time+head+seat+forms+wd8+anonsc'
echo "git $(git rev-parse HEAD) (+ uncommitted: $(git status --short | tr '\n' ' ')); start $(TZ=America/Los_Angeles date)"
$P -u state_seq/player_style.py --tag players_pol_sidteam_smoke_limit600 --folds 0 --configs "$BEST" \
  --context-file context_sidteam_f0 --limit-games 600 --epochs 1
$P -u state_seq/player_style.py --tag players_pol_sidteam --folds 0 --configs "$BEST" --context-file context_sidteam_f0
$P -u state_seq/player_style.py --tag players_pol_exact --folds 0 --configs "$BEST" --context-file context
$P -u state_seq/player_style.py --tag players_pol_pre --folds 0 --configs "$BEST" --context-file context_pre_f0
echo "end $(TZ=America/Los_Angeles date)"

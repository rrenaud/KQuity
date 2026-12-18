#!/bin/bash
# Headless Claude session that drives the Optuna MCP search (see prompt.md). Launched under cw-job.
cd /home/rrenaud/KQuity
export TRIAL_DEVICE=cpu TRIAL_TIMEOUT_MIN=15  # 2K trials: CPU, no GPU queue wait
export BASH_DEFAULT_TIMEOUT_MS=14400000 BASH_MAX_TIMEOUT_MS=14400000
exec /home/rrenaud/.local/bin/claude -p "$(cat state_seq/optuna/prompt.md)" \
  --mcp-config state_seq/optuna/mcp.json --strict-mcp-config \
  --allowedTools "mcp__optuna" "Skill" "Read" "Glob" "Grep" \
    "Write(state_seq/optuna/**)" "Edit(state_seq/optuna/**)" \
    "Bash(state_seq/scripts/run_trial.sh:*)" "Bash(/home/rrenaud/KQuity/state_seq/scripts/run_trial.sh:*)" \
    "Bash(~/envs/pytorch/bin/python state_seq/trial.py --report:*)" \
    "Bash(/home/rrenaud/envs/pytorch/bin/python state_seq/trial.py --report:*)" \
    "Bash(cw-job step:*)" \
  --output-format stream-json --verbose

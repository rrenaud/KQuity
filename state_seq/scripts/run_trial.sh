#!/bin/bash
# Run one state_seq trial on the GPU through gpuq, wait for it, and print its result as one JSON line.
#   state_seq/scripts/run_trial.sh --arm 1c --lam 1.0 --lr 1e-3 --wd 1e-4 --dropout 0.1 --hidden 256 --layers 3
# Arguments go to state_seq/trial.py unchanged. Env: TRIAL_TIMEOUT_MIN (default 20; the run is cancelled
# after that), GPUQ_EXPERIMENT (default state-seq-optuna-mcp), TRIAL_DEVICE=cpu (run locally on CPU, no gpuq).
# Output (stdout, last line): the trial's JSON, with "status" ok | diverged | failed | timeout, and "run_id".
set -u
REPO=/home/rrenaud/KQuity
PY=/home/rrenaud/envs/pytorch/bin/python
EXP=${GPUQ_EXPERIMENT:-state-seq-optuna-mcp}
TIMEOUT_MIN=${TRIAL_TIMEOUT_MIN:-20}

if [ "${TRIAL_DEVICE:-gpu}" = cpu ]; then
  # Small-N trials train in seconds: run them on CPU, outside the shared GPU queue (no per-trial queue wait).
  out=$(cd "$REPO" && STATE_SEQ_DEVICE=cpu timeout $(( TIMEOUT_MIN * 60 )) "$PY" -u state_seq/trial.py "$@" 2>/tmp/run_trial_cpu.$$.err)
  rc=$?
  line=$(echo "$out" | grep '^TRIAL_RESULT ' | tail -1)
  if [ -n "$line" ]; then echo "${line#TRIAL_RESULT }" | "$PY" -c "import json,sys; d=json.load(sys.stdin); d['device']='cpu'; print(json.dumps(d))"
  elif [ $rc = 124 ]; then echo "{\"status\": \"timeout\", \"device\": \"cpu\", \"timeout_min\": $TIMEOUT_MIN}"
  else err=$(tail -n 3 /tmp/run_trial_cpu.$$.err | tr '"\n' "' "); echo "{\"status\": \"failed\", \"device\": \"cpu\", \"stderr_tail\": \"$err\"}"; fi
  rm -f /tmp/run_trial_cpu.$$.err; exit 0
fi
desc="optuna-mcp trial: $*"
RUN=$(gpuq submit --experiment "$EXP" --description "${desc:0:200}" --expected-minutes 5 --cwd "$REPO" \
      -- "$PY" -u "$REPO/state_seq/trial.py" "$@" 2>&1 | grep -o 'run-[0-9TZ]*-[0-9a-f]*' | tail -1)
if [ -z "$RUN" ]; then
  echo '{"status": "failed", "error": "gpuq submit failed"}'; exit 1
fi
deadline=$(( $(date +%s) + TIMEOUT_MIN * 60 ))
started=0
while :; do
  state=$(gpuq show "$RUN" 2>/dev/null | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["run"]["state"])' 2>/dev/null)
  case "$state" in
    completed|failed|cancelled) break ;;
    running) [ $started = 0 ] && { started=1; deadline=$(( $(date +%s) + TIMEOUT_MIN * 60 )); } ;;
  esac
  # the timeout counts from the start of the run, not from submission (the queue is shared)
  if [ $started = 1 ] && [ "$(date +%s)" -gt $deadline ]; then
    gpuq cancel "$RUN" >/dev/null 2>&1
    echo "{\"status\": \"timeout\", \"run_id\": \"$RUN\", \"timeout_min\": $TIMEOUT_MIN}"; exit 0
  fi
  sleep 5
done
LOG=$(ls -d /home/rrenaud/gpuq-runs/"$EXP"/"$RUN"/logs 2>/dev/null)/stdout.log
line=$(grep '^TRIAL_RESULT ' "$LOG" 2>/dev/null | tail -1)
if [ -n "$line" ]; then
  echo "${line#TRIAL_RESULT }" | "$PY" -c "import json,sys; d=json.load(sys.stdin); d['run_id']='$RUN'; print(json.dumps(d))"
else
  err=$(tail -n 3 /home/rrenaud/gpuq-runs/"$EXP"/"$RUN"/logs/stderr.log 2>/dev/null | tr '"\n' "' ")
  echo "{\"status\": \"failed\", \"run_id\": \"$RUN\", \"gpuq_state\": \"$state\", \"stderr_tail\": \"$err\"}"
fi

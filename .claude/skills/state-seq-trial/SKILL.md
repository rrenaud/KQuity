---
name: state-seq-trial
description: Run and score state_seq MLP hyperparameter trials on the GPU (through gpuq) for an agent-driven search, e.g. with the Optuna MCP server. Use when asked to sweep, tune or search hyperparameters for state_seq Phase 1 arms (1a, 1b, 1c, 1s, ...), or to run a single state_seq trial.
---

# state_seq trials for agent-driven hyperparameter search

A trial trains one state_seq Phase 1 MLP (`state_seq/train_mlp.py` `train_one`) and scores it by **best val log
loss in milli-nats (lower is better)**. That is the only objective. Never select on tourn2026 / tourn_old:
those are the held-out eval sets.

## Launch a trial

```
state_seq/scripts/run_trial.sh --arm 1c --lam 1.0 --lr 1e-3 --wd 1e-4 --dropout 0.1 --hidden 256 --layers 3
```

- Submits to the shared GPU queue (`gpuq`, experiment `state-seq-optuna-mcp`), waits, and prints one JSON line
  on stdout as its last line: `{"status": "ok", "val_logloss": 568.4, ..., "run_id": "run-..."}`.
- It blocks for the queue wait plus the run (~1-3 min at N=2000; longer if other jobs are queued). Run trials
  **one at a time**; the GPU is a single FIFO slot, so parallel submissions only queue.
- Defaults: cache `state_seq/cache_scale/n2000` (2,000 training games, size-matched LightGBM teacher), input
  `std`, seed 0, epoch cap from `scaling.epochs_for` with early stopping on val. Pass `--cache`, `--input`,
  `--seed` only if the task says to.
- Small-N trials (N=2000) run on CPU outside the GPU queue when the environment has `TRIAL_DEVICE=cpu`
  (the launcher sets it); run_trial.sh handles both modes, so call it the same way. Each CPU trial takes
  ~10-90 s.
- Never call `gpuq` directly, never start GPU training outside gpuq, never cancel other people's or other
  sessions' gpuq runs.

## Parameters and ranges

| flag | meaning | range |
|---|---|---|
| `--arm` | 1a labels only; 1b teacher-logit MSE; 1c per-tree contrib MSE; 1e leaf SVD-32; 1s soft-label KD | fixed per study |
| `--lam` | teacher weight: lambda for 1b/1c/1e (log scale) ; **alpha in [0, 1] for 1s** ; 0 for 1a | 0.1 to 300 (log) ; 0 to 1 |
| `--lr` | AdamW learning rate (log) | 1e-4 to 3e-2 |
| `--wd` | weight decay (log; use 1e-7 as "off") | 1e-7 to 1e-1 |
| `--dropout` | dropout | 0 to 0.5 |
| `--hidden` | width | 128, 256, 512, 1024 |
| `--layers` | depth | 1 to 5 |

## Results

- `status: ok`: use `val_logloss`.
- `status: diverged` (NaN/inf), `failed` (crash) or `timeout` (run over 20 min): the trial is bad. Report it to
  the sampler as **700** (worse than any sane run, which land at 565-600), and record the status as a trial
  user attribute. If 3 trials in a row fail with `failed`, stop and report the `stderr_tail`; it's a bug, not
  a bad config.

## Confirm and report

For the best config of each arm, rerun seeds 0, 1, 2 with `--save-tag <tag>` (the same tag for every arm of
the study), then

```
~/envs/pytorch/bin/python state_seq/trial.py --report <tag>
```

prints and writes `state_seq/results_<tag>.{txt,json}`: per-arm log loss vs the teacher and vs 1a, with paired
game-bootstrap 95% CIs, on tourn2026, tourn_old and val. The teacher's tree count was early-stopped on val, so
its val number is optimistic; compare on tourn2026/tourn_old.

## Guardrails

- Budget: at most the trials the task gives, per arm. Stop an arm early if the best val has not improved by
  more than 0.3 mn in the last 12 trials (diminishing returns; seed noise is about 0.5-1.5 mn at N=2000).
- Wall clock: stop launching new trials after the task's time limit (default 6 hours), finish the confirm
  step for whatever is best so far, and report.
- Do not edit repo code, commit or push. Write notes and reports only under `state_seq/optuna/`.

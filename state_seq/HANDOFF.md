# state_seq handoff (2026-12-18)

[Summary](#summary) · [Running now](#running-now) · [Results](#results) · [Branches and files](#branches-and-files) · [Arm names](#arm-names) · [How to resume](#how-to-resume) · [Open questions and next steps](#open-questions-and-next-steps) · [Gotchas](#gotchas)

Results page (charts, significance tests, model description, inference cost): https://claude.ai/artifact/FFEYHH1kcxs655oiL1K479

## Summary

Goal (`PLAN.md`): learn Killer Queen win probability with neural students distilled from the LightGBM model, then test whether game history (sequence models) adds signal.

- **Distillation is a small-data effect.** With every model Bayesian-tuned the same way, matching the teacher's logit beats the labels-only MLP by 14.6 mn of val log loss at 2K training games, 5.5 at 5K, 4.6 at 10K, 2.9 at 25K and 0.4 (not significant) at 200K.
- **At 200K games a plain MLP ties LightGBM.** No student is significantly better than the production model (`current_preferred_model.mdl`) on any split; the best is −1.3 mn on the 2026 tournaments, CI [−2.7, +0.1]. Against a val-tuned teacher on the same 200K games, a few arms are significantly better by about 1 mn.
- **The older-tournament holdout (`tourn_old`, 693 games) never confirms a student beating the teacher**, at any size. Under the plan's rule (CI excludes 0 on tourn2026 and same sign on tourn_old), there is no win yet.
- **TD(λ) targets from the out-of-fold teacher are the strongest small-data method.** At 2K: TD alone (1a+t) is 565.6 on tourn2026 (−5.4\* vs teacher) and 569.6 on tourn_old (−2.7, n.s.); TD + logit-match (1b+t) is 565.2 on tourn2026 and the best val (568.2). The search picked β=1.0 (pure TD target), 15 s half-life.
- **Three hyperparameter searches agree** (tune.py, in-process Bayesian, Optuna agent): same arm ranking, within ~1.5 mn for distilled arms. The fact-check the owner asked for is done at 2K.
- **Inference:** the 512×5 MLP is ~8× slower than the production trees for one state on one core (83 µs vs 11 µs) and ~20× slower in bulk on 32 threads.

## Running now

| What | Where | Notes |
|---|---|---|
| TD search 1a+t / 1b+t at 5K, 10K, 25K | gpuq `state-seq-td`: run-20261219T014827Z-{7e99e278db, 216fd4a442, e097d5600f} | cwd `/home/rrenaud/KQuity-td` (branch `state_seq_td`). Retry after the td-array fix; ~6.5 h total. Results: `KQuity-td/state_seq/results_scale_n<N>_std_bo_td.txt` |
| GRU search smoke test | CPU, this session | `seq_search.py` on 2K, 2 trials; validates the new code before GPU runs |

Check with `gpuq status`, `gpuq show <run>`, logs in `~/gpuq-runs/<experiment>/<run>/logs/stdout.log`.

## Results

All tables: log loss in milli-nats per state (lower is better; 693 = coin flip), 3 seeds, Δ vs the size-matched val-tuned LightGBM teacher with paired game-bootstrap 95% CIs (* = excludes 0).

- `results_scaling_std_bo.txt`: the main scaling table (2K–200K, 8 arms, Bayesian-tuned, fixed protocol). Plot: `scaling.py summary --input std --hp-tag bo`.
- `results_scale_n200000_std_bo.txt`: full scale. The tests against the production model are in the results page's `full200k.json` (script `make_full200k.py` in the page's sources).
- `results_cmp_n2000_td.txt`, `KQuity-td/state_seq/results_scale_n2000_std_bo_td.txt`: TD at 2K.
- `results_hpsearch_n2000_std.txt`, `results_optuna_mcp_n2000_std.txt` + `optuna/REPORT.md`, `results_scale_n{2000,5000}_std_hp.txt`: the tuner comparison (tune.py runs predate the protocol fix).
- Superseded (pre-fix protocol, untuned): `results_scaling_std.txt`, `results_scale_n*_std.txt`.

Teachers per size (val-tuned, `cache_scale/n<N>/meta.json`): 2K 3 leaves×502 trees, 5K 3×673, 10K 7×255, 25K 7×362, 200K 255×136 (val 563.1, vs 562.7 for the production model, which was trained on a larger pool).

## Branches and files

- **`state_seq`** (main checkout `/home/rrenaud/KQuity`; `main` was fast-forwarded to it at 1e5b3a4, later commits not pushed). Code: `build_data.py`, `teacher.py`, `evaluate.py`, `train_mlp.py`, `train_rnn.py`, `scaling.py`, `tune.py`, `hpsearch.py` (Bayesian search, MLP), `seq_search.py` (Bayesian search, GRU; new), `trial.py` + `scripts/run_trial.sh` (single trials; `TRIAL_DEVICE=cpu` runs outside gpuq), `curves.py` (training-curve bug checks), `optuna/` (agent-driven Optuna MCP search).
- **`state_seq_td`** (worktree `/home/rrenaud/KQuity-td`, symlinks `state_seq/{cache,cache_scale,runs}` to the main checkout): `td.py` (TD(λ) targets), `--td-beta/--td-half-life` in `train_mlp.py`, `X+t` arms in `hpsearch.py`/`trial.py`. Merge into `state_seq` once the TD runs finish.
- Caches (gitignored): `state_seq/cache` (200K games, production teacher, OOF), `state_seq/cache_scale/n{2000,5000,10000,25000,200000}` (size-matched teachers; n200000 has no OOF arrays).

## Arm names

| id | name | teacher term |
|---|---|---|
| 1a | labels | none |
| 1b | logit-match | MSE on teacher logit |
| 1c | tree-contrib | MSE on per-tree contributions |
| 1d | leaf-CE | per-tree leaf classification |
| 1e | leaf-SVD | SVD-32 of leaf one-hot |
| 1f | leaf-embed | learned 32-d leaf embedding |
| 1g:1c | tree-contrib-OOF | 1c from the out-of-fold teacher |
| 1s | soft-KD | soft-label distillation |
| 1a+t / 1b+t | TD / logit-match+TD | outcome replaced by TD(λ) target |
| 2a, 2b, 2d | GRU, GRU residual on teacher, same with OOF teacher | Phase 2 |

## How to resume

1. When the TD jobs finish: `cd /home/rrenaud/KQuity-td && python state_seq/scaling.py summary --input std --hp-tag bo_td` (or read the per-N txt files), add them to the results page, and merge `state_seq_td` into `state_seq`.
2. Phase 2 (GRU), after the smoke test passes:
   ```
   gpuq submit --experiment state-seq-gru --description "GRU Bayesian search N=<N>" --expected-minutes <m> \
     --cwd /home/rrenaud/KQuity -- /home/rrenaud/envs/pytorch/bin/python -u state_seq/seq_search.py \
     --cache state_seq/cache_scale/n<N> --tag scale_n<N>_std_gru --arms 2b,2a,2a:1b --trials 12 --seeds 0,1,2
   ```
   Start with 2K and 25K. The key arm is **2b** (GRU residual on the teacher, initialized to exactly the teacher): any reliable gain is signal from game history. At full scale, run 2b on `state_seq/cache` (the production teacher) to test whether history improves production.
3. New machine: see "Status 2026-12-17" in `README.md` for rebuilding caches (~11 min + kq-rs build). No gpuq off Beast/Prune.

## Open questions and next steps

- Does TD's gain fade with data like it did for LightGBM (worth ~2.7× data at 5K, gone by 40K)? The running jobs answer this.
- Does game history help (GRU 2b)? Plan gate: if no arm's tourn2026 CI excludes 0 favorably, stop before Phase 3.
- Why does tourn_old never agree with tourn2026? It is smaller and older; check whether it is just power (CIs are ~±3 mn there) or a distribution shift.
- Several best configs sit at search-range edges (dropout 0.5 for labels in the Optuna run; λ up to 300). Widen if a result depends on it.
- If MLPs are ever deployed: a smaller student (e.g. 256×3) distilled from the 512×5 would cut inference ~10×.

## Gotchas

- Every GPU job goes through `gpuq submit`; the queue is shared with another user, so small trials there spend most of their time waiting. Small-N trials run fine on CPU (`STATE_SEQ_DEVICE=cpu`).
- Queued gpuq jobs import code from their `--cwd` **when they start**, so don't edit that tree's code while jobs are queued; that is why TD work lives in a separate worktree.
- `hpsearch.py`/`seq_search.py` resume from `runs/<tag>/study.json`: delete it to restart an arm from scratch.
- The production model (`current_preferred_model.mdl`) is unchanged; nothing here replaces it.

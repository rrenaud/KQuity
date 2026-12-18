You are running an agent-driven hyperparameter search for the KQuity state_seq experiment, using the Optuna MCP server (tools mcp__optuna__*) as the sampler. First load the project skill `state-seq-trial` (Skill tool) and follow it exactly: how to launch a trial, the objective, failure handling, guardrails.

Task (N=2000 training games, std input, cache state_seq/cache_scale/n2000, objective = best val log loss in milli-nats, minimize):
1. For each arm in order 1a, 1c, 1s, 1b: create_study named `stateseq_n2000_std_v2_<arm>` (v2: wider ranges, CPU trials; ignore any older studies in the DB) (direction minimize), set_sampler GPSampler, and set_metric_names ["val_logloss_mn"].
2. The first trial of each arm is the train_mlp default config (lr 1e-3, wd 1e-4, dropout 0.1, hidden 256, layers 3, and lam = 1.0, 0.7 for 1s, 0 for 1a). Run it and register it with add_trial, so the default is part of the study. Then loop ask -> run_trial.sh -> tell, using the search space from the skill's table (for 1a, leave out lam). Use FloatDistribution with log=true for lr, wd and lam (lam is linear for 1s), FloatDistribution for dropout, CategoricalDistribution for hidden, IntDistribution for layers. Pass the exact suggested values to run_trial.sh.
3. Budget: at most 20 trials per arm, including the default, with the skill's early-stop rule. Total wall clock 6 hours from now, then go straight to step 4 with what you have. If time is short, drop 1b first.
4. Confirm: for the best config of each finished arm, run seeds 0, 1 and 2 with `--save-tag optuna_mcp_n2000_std`, then `~/envs/pytorch/bin/python state_seq/trial.py --report optuna_mcp_n2000_std`.
5. Write state_seq/optuna/REPORT.md (the earlier attempt stalled in the GPU queue after 1 trial; state_seq/optuna/trials_v1.md is its log):
   - The best config and val per arm, plus the default's val, and the best-so-far val vs trial number per arm (a small table).
   - What the GP explored: which hyperparameters mattered, using plot_param_importances or reasoning from the trials, and whether lam wants to be at a range edge.
   - The 3-seed confirm table (copy the tourn2026, tourn_old and val sections from results_optuna_mcp_n2000_std.txt).
   - A comparison with the hand-rolled tune.py search at the same N, if present: state_seq/runs/scale_n2000_std_hp/tune.json and summary.json, and state_seq/results_scale_n2000_std_hp.txt. Also compare with the in-process Bayesian search fork if present: state_seq/results_hpsearch_n2000_std.txt. If they're not there yet, say so.
   - Whether the arm ranking (1a vs distilled arms vs teacher) holds.
   - Whether this search found materially better configs (more than about 1 mn on val), and suggested range changes for tune.py.

Progress: after each finished trial, run `cw-job step <trials done so far, all arms> --msg "<arm> trial <k>: val <v> (best <b>)"`. Keep a running log in state_seq/optuna/trials_v2.md (one line per trial). Do not edit any other repo file, and do not commit or push.

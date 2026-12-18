#!/usr/bin/env python3
"""Bayesian hyperparameter search for the Phase 1 MLP arms: a fact-check of tune.py's hand-rolled sweep.

Per arm, a joint search over the trunk (lr, weight decay, dropout, width, depth) and the arm's teacher weight
(lambda for 1b/1c/1e, alpha for 1s), with no trunk-first staging and no axis-aligned grid:
  - Sobol quasi-random initial design (optuna QMCSampler, scrambled), N_INIT trials
  - then GP Bayesian optimisation (optuna GPSampler: Matern-5/2 GP with ARD, log-EI acquisition; it models
    categorical width via a Hamming-style kernel), on the same val-only objective tune.py uses: the best val
    log loss (milli-nats) of train_mlp.train_one, same epoch cap (scaling.epochs_for).
lr, weight decay and lambda are on log scale; alpha (a [0, 1] mixing weight) on linear scale.

Budgets match tune.py's information per arm: 1a gets 16 trials (tune's stage A); 1b/1c/1e get 16 + 12 = 28
and 1s gets 16 + 9 = 25 (stage A, which tune shares across arms, plus stage B). Then the best config per arm is
rerun with --seeds and saved (predictions), as in tune's stage C, and evaluated vs the teacher.

usage: python state_seq/hpsearch.py --cache state_seq/cache_scale/n2000 --tag hpsearch_n2000_std \\
           [--arms 1a,1b,1c,1s,1e] [--seeds 0,1,2] [--budget-scale 1.0]
outputs: runs/<tag>/{study.json, summary.json, <run>.npz|.pt|.json}, results_<tag>.{txt,json} (eval tables)
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO); sys.path.insert(0, HERE)
import scaling as S  # noqa: E402
import train_mlp as M  # noqa: E402
from build_data import EVAL_SPLITS, load_split  # noqa: E402

BUDGET = {'1a': 16, '1b': 28, '1c': 28, '1e': 28, '1s': 25}
N_INIT = 8
LR = (1e-4, 3e-2)
WD = (1e-6, 1e-1)       # log scale; 1e-6 ~ off. v1 (1e-6..1e-2) put 4 of 5 arm bests at the 1e-2 ceiling
LAM = (0.1, 300.0)      # log scale; v1 (0.03..30) put 1c and 1e at the 30 ceiling
EPOCH_MULT = (0.5, 1.0, 2.0)  # x scaling.epochs_for: the cosine schedule length (small N overfits fast)
ALPHA = (0.0, 1.0)


def suggest(trial, arm):
    hp = dict(lr=trial.suggest_float('lr', *LR, log=True), wd=trial.suggest_float('wd', *WD, log=True),
              dropout=trial.suggest_float('dropout', 0.0, 0.4),
              hidden=int(trial.suggest_categorical('hidden', [128, 256, 512, 1024])),
              layers=trial.suggest_int('layers', 1, 5),
              epoch_mult=float(trial.suggest_categorical('epoch_mult', list(EPOCH_MULT))))
    base = M.base_arm(arm)
    lam = 0.0 if base == '1a' else (trial.suggest_float('alpha', *ALPHA) if base == '1s'
                                    else trial.suggest_float('lam', *LAM, log=True))
    return hp, lam


def main(argv=None):
    import optuna
    from optuna.samplers import GPSampler, QMCSampler
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', default=os.path.join(S.SCALE_ROOT, 'n2000'))
    ap.add_argument('--tag', default='hpsearch_n2000_std')
    ap.add_argument('--input', default='std')
    ap.add_argument('--arms', default='1a,1b,1c,1s,1e')
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--budget-scale', type=float, default=1.0, help='multiply every arm budget (smoke tests)')
    ap.add_argument('--max-epochs', type=int, help='default: scaling.epochs_for(n_states), as tune.py')
    ap.add_argument('--sampler-seed', type=int, default=0)
    ap.add_argument('--n-init', type=int, default=N_INIT, help='Sobol trials before the GP takes over')
    ap.add_argument('--trials', type=int, help='trials per arm (overrides BUDGET; --budget-scale still applies)')
    t, rest = ap.parse_known_args(argv)
    meta = json.load(open(os.path.join(t.cache, 'meta.json')))
    max_epochs = t.max_epochs or S.epochs_for(meta['n_states'])
    a = M.parse_args(['--input', t.input, '--cache', t.cache, '--max-epochs', str(max_epochs)] + rest)
    seeds = [int(s) for s in t.seeds.split(',')]
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    data = M.TrainStates(t.cache)
    val = load_split('val', out=t.cache)
    evals = {s: np.asarray(load_split(s, ['features'], out=t.cache)['features']) for s in EVAL_SPLITS}
    evals['val'] = np.asarray(val['features'])
    encoder = M.build_encoder(t.input, data, a.ple_bins)
    print(f'{t.tag}: train {data.n} states, {max_epochs} max epochs, device {M.device()}', flush=True)

    d = M.run_dir(t.tag)
    out_path = os.path.join(d, 'study.json')
    log = json.load(open(out_path)) if os.path.exists(out_path) else {}

    def fit(arm, lam, hp, seed):
        b = argparse.Namespace(**vars(a))
        for k, v in hp.items():
            if k == 'epoch_mult':
                b.max_epochs = max(1, int(round(max_epochs * v)))
            else:
                setattr(b, k, v)
        return M.train_one(arm, lam, seed, t.input, data, val, b, encoder)

    for arm in t.arms.split(','):
        if arm in log and log[arm].get('done'):
            continue
        n_trials = max(2, int(round((t.trials or BUDGET.get(M.base_arm(arm), 28)) * t.budget_scale)))
        n_init = min(t.n_init, n_trials)
        sampler = GPSampler(seed=t.sampler_seed, n_startup_trials=n_init, deterministic_objective=False,
                            independent_sampler=QMCSampler(qmc_type='sobol', scramble=True, seed=t.sampler_seed),
                            warn_independent_sampling=False)
        study = optuna.create_study(direction='minimize', sampler=sampler)
        trials = []
        t0 = time.time()

        def objective(trial):
            hp, lam = suggest(trial, arm)
            _, info = fit(arm, lam, hp, seeds[0])
            v = info['val_logloss']
            trials.append(dict(n=trial.number, hp=hp, lam=lam, val=v, steps=info['steps'],
                               seconds=round(info['seconds'], 1)))
            best = min(r['val'] for r in trials)
            print(f'{arm} trial {trial.number + 1}/{n_trials} lam={lam:.3g} {hp} -> val {v:.2f} (best {best:.2f})',
                  flush=True)
            return v

        study.optimize(objective, n_trials=n_trials)
        best = min(trials, key=lambda r: r['val'])
        curve = list(np.minimum.accumulate([r['val'] for r in trials]))
        log[arm] = dict(trials=trials, best=best, best_so_far=curve, n_init=n_init,
                        search_seconds=round(time.time() - t0, 1))
        json.dump(log, open(out_path, 'w'), indent=1)

        runs = []
        for s in seeds:
            model, info = fit(arm, best['lam'], best['hp'], s)
            info['hp'] = best['hp']
            name = f'{arm}_lam{best["lam"]:.3g}_s{s}'
            M.save_run(t.tag, name, model, info, evals)
            runs.append(name)
        log[arm].update(runs=runs, done=True)
        json.dump(log, open(out_path, 'w'), indent=1)

    summary = {arm: dict(lam=r['best']['lam'], hp=r['best']['hp'], tune_val=r['best']['val'], runs=r['runs'])
               for arm, r in log.items() if r.get('done')}
    json.dump(summary, open(os.path.join(d, 'summary.json'), 'w'), indent=1)
    M.report(t.tag, summary, t.cache)


if __name__ == '__main__':
    main()

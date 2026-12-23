#!/usr/bin/env python3
"""Bayesian hyperparameter search for the Phase 2 recurrent (GRU) arms, the sequence-model twin of hpsearch.py.

Arms (train_rnn.py):
  2b      residual on the size-matched teacher: logit = teacher_logit + g(GRU state), g's last layer zero-init,
          BCE only. Starts exactly at the teacher, so any gain is signal from game history.
  2a      GRU from scratch on the outcome only (the sequence twin of the MLP 'labels' arm).
  2a:1b   GRU + the logit-match auxiliary head (teacher-logit MSE, weight lambda searched).
  2d      2b with the out-of-fold teacher as the base (needs an --oof cache).

Per arm: Sobol initial design, then GP (optuna GPSampler) over lr, weight decay, dropout, hidden size, layers,
schedule length (x seq_epochs_for) and, for 2a:<aux>, lambda; objective = best val log loss (mn). The best
config is rerun with --seeds, predictions saved, and the usual paired-bootstrap report written.

usage: python state_seq/seq_search.py --cache state_seq/cache_scale/n2000 --tag scale_n2000_std_gru \\
           [--arms 2b,2a,2a:1b] [--trials 12] [--seeds 0,1,2]
       python state_seq/seq_search.py --objective next_event --cache ... --tag ne_... --arms E1,E3
           (next_event.py search: next-event val log loss as the objective; extra flags pass through)
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import train_mlp as M  # noqa: E402
import train_rnn as RN  # noqa: E402
from build_data import EVAL_SPLITS  # noqa: E402

LR = (1e-4, 1e-2)
WD = (1e-6, 1e-1)
LAM = (0.1, 300.0)
HIDDEN = (64, 128, 256, 512)
EPOCH_MULT = (0.5, 1.0, 2.0)


def seq_epochs_for(n_games, batch_games=256, target_steps=2000, lo=4, hi=64):
    """Default schedule length: ~target_steps optimizer steps (2 x games with the team swap), clamped."""
    steps = math.ceil(2 * n_games / batch_games)
    return int(min(hi, max(lo, math.ceil(target_steps / steps))))


def make_sampler(seed, n_init, trials):
    from optuna.samplers import GPSampler, QMCSampler
    return GPSampler(seed=seed, n_startup_trials=min(n_init, trials), deterministic_objective=False,
                     independent_sampler=QMCSampler(qmc_type='sobol', scramble=True, seed=seed),
                     warn_independent_sampling=False)


def suggest(trial, arm):
    hp = dict(lr=trial.suggest_float('lr', *LR, log=True), wd=trial.suggest_float('wd', *WD, log=True),
              dropout=trial.suggest_float('dropout', 0.0, 0.4),
              hidden=int(trial.suggest_categorical('hidden', list(HIDDEN))),
              layers=trial.suggest_int('layers', 1, 3),
              epoch_mult=float(trial.suggest_categorical('epoch_mult', list(EPOCH_MULT))))
    lam = trial.suggest_float('lam', *LAM, log=True) if ':' in arm else 0.0
    return hp, lam


def main(argv=None):
    import optuna
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--arms', default='2b,2a,2a:1b')
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--trials', type=int, default=12)
    ap.add_argument('--n-init', type=int, default=6)
    ap.add_argument('--sampler-seed', type=int, default=0)
    ap.add_argument('--max-len', type=int, default=0)
    ap.add_argument('--base-epochs', type=int, help='default: seq_epochs_for(train games)')
    ap.add_argument('--objective', default='wp', choices=['wp', 'next_event'],
                    help='next_event: run next_event.py search (arms E0..E4) with the next-event val joint loss')
    t, rest = ap.parse_known_args(argv)
    if t.objective == 'next_event':
        import next_event
        arms = t.arms if t.arms != '2b,2a,2a:1b' else 'E1,E3'
        return next_event.main(['search', '--cache', t.cache, '--tag', t.tag, '--arms', arms, '--seeds', t.seeds,
                                '--trials', str(t.trials), '--n-init', str(t.n_init),
                                '--sampler-seed', str(t.sampler_seed)] +
                               (['--max-epochs', str(t.base_epochs)] if t.base_epochs else []) + rest)
    if rest:
        ap.error(f'unrecognized arguments: {rest}')
    seeds = [int(s) for s in t.seeds.split(',')]
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    meta = json.load(open(os.path.join(t.cache, 'meta.json')))
    n_games = meta.get('n_games') or meta['splits']['train']['games']
    base_epochs = t.base_epochs or seq_epochs_for(n_games)
    a = RN.parse_args(['--cache', t.cache, '--max-len', str(t.max_len), '--max-epochs', str(base_epochs)])
    torch.set_num_threads(a.threads)
    states = M.TrainStates(t.cache)
    encoder = M.build_encoder('std', states, a.ple_bins)
    print(f'{t.tag}: {n_games} train games, {states.n} states, base {base_epochs} epochs, device {M.device()}', flush=True)

    d = M.run_dir(t.tag)
    out_path = os.path.join(d, 'study.json')
    log = json.load(open(out_path)) if os.path.exists(out_path) else {}

    for arm_spec in t.arms.split(','):
        if arm_spec in log and log[arm_spec].get('done'):
            continue
        arm, aux_kind = (arm_spec.split(':') + [None])[:2]
        bn = RN.base_name_of(arm)
        tr = RN.Games('train', bn, swap=True, cache=t.cache, states=states)
        va = RN.Games('val', bn, cache=t.cache)
        evs = {s: RN.Games(s, bn, cache=t.cache) for s in EVAL_SPLITS}
        aux = M.AuxTarget(aux_kind, states, va.states.d, t.cache) if aux_kind else None

        def fit(hp, lam, seed):
            b = argparse.Namespace(**vars(a))
            for k, v in hp.items():
                if k == 'epoch_mult':
                    b.max_epochs = max(1, int(round(base_epochs * v)))
                else:
                    setattr(b, k, v)
            b.aux = aux_kind or '1a'
            b.aux_lambda = lam
            return RN.train_one(arm, seed, tr, va, encoder, b, aux)

        study = optuna.create_study(direction='minimize', sampler=make_sampler(t.sampler_seed, t.n_init, t.trials))
        trials, t0 = [], time.time()

        def objective(trial):
            hp, lam = suggest(trial, arm_spec)
            _, info = fit(hp, lam, seeds[0])
            v = info['val_logloss']
            if not math.isfinite(v):
                v = 700.0
            trials.append(dict(n=trial.number, hp=hp, lam=lam, val=v, steps=info['steps'], seconds=round(info['seconds'], 1)))
            print(f'{arm_spec} trial {trial.number + 1}/{t.trials} lam={lam:.3g} {hp} -> val {v:.2f} '
                  f'(best {min(r["val"] for r in trials):.2f})', flush=True)
            return v

        study.optimize(objective, n_trials=t.trials)
        best = min(trials, key=lambda r: r['val'])
        log[arm_spec] = dict(trials=trials, best=best, best_so_far=list(np.minimum.accumulate([r['val'] for r in trials])),
                             search_seconds=round(time.time() - t0, 1))
        json.dump(log, open(out_path, 'w'), indent=1)
        runs = []
        for s in seeds:
            model, info = fit(best['hp'], best['lam'], s)
            info['hp'] = best['hp']
            name = f'{arm_spec.replace(":", "-")}_s{s}'
            np.savez(os.path.join(d, name + '.npz'), val=RN.predict_games(model, va),
                     **{sp: RN.predict_games(model, g) for sp, g in evs.items()})
            json.dump(info, open(os.path.join(d, name + '.json'), 'w'), indent=1)
            torch.save(RN.checkpoint(model, info), os.path.join(d, name + '.pt'))  # E4 init
            runs.append(name)
        log[arm_spec].update(runs=runs, done=True)
        json.dump(log, open(out_path, 'w'), indent=1)

    summary = {arm: dict(lam=r['best']['lam'], hp=r['best']['hp'], tune_val=r['best']['val'], runs=r['runs'])
               for arm, r in log.items() if r.get('done')}
    json.dump(summary, open(os.path.join(d, 'summary.json'), 'w'), indent=1)
    RN.report(t.tag, summary, t.cache)


if __name__ == '__main__':
    main()

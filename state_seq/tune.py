#!/usr/bin/env python3
"""Hyperparameter tuning for the Phase 1 MLP arms, selected on val only.

The LightGBM baseline is tuned per data size (scaling.py --capacity tuned), so the students get tuned too:

  stage A  trunk: random search (--trials configs, seed 0) for arm 1a (labels only) over
           lr ~ log-uniform [3e-4, 1e-2], weight decay, dropout, width and depth (SPACE below).
  stage B  per arm: the best trunk, with lambda (1s: alpha) x lr multiplier {0.5, 1, 2} (seed 0).
  stage C  the best (lambda, lr) of every arm, and the best 1a, rerun with --seeds; predictions saved.

TODO (owner request, 2026-12-17): this is a deliberately simple, hand-rolled sweep. Fact-check it later
against a dedicated hyperparameter sweeper (e.g. Optuna/TPE with pruning, or a W&B sweep) on the same
val-only objective: does a proper search find materially better configs, and do the arm rankings hold?
Until then, treat per-arm gaps of ~1 mn as possibly tuning-dependent.

Writes runs/<tag>/tune.json (every trial) and runs/<tag>/summary.json in train_mlp's format, so
train_mlp.report / scaling.py summary read it unchanged.

usage: python state_seq/tune.py --cache state_seq/cache_scale/n2000 --tag scale_n2000_std --input std \\
           --arms 1b,1c,1d,1e,1f,1s,1g:1c --trials 16 --seeds 0,1,2 [--max-epochs 40]
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO); sys.path.insert(0, HERE)
import train_mlp as M  # noqa: E402
from build_data import EVAL_SPLITS, load_split  # noqa: E402

SPACE = dict(lr=(3e-4, 1e-2), wd=(0.0, 1e-5, 1e-4, 1e-3, 1e-2, 3e-2), dropout=(0.0, 0.1, 0.2, 0.3), hidden=(256, 512),
             layers=(2, 3, 4), max_epochs=(4, 8, 16, 32))  # max_epochs = cosine schedule length
LR_MULTS = (0.5, 1.0, 2.0)
HP_KEYS = ('lr', 'wd', 'dropout', 'hidden', 'layers', 'max_epochs')


def sample_configs(k, default_epochs, seed=0):
    """k trunk configs; the first is train_mlp's default, so tuning can only match or beat it on val."""
    rng = np.random.default_rng(seed)
    out = [dict(lr=1e-3, wd=1e-4, dropout=0.1, hidden=256, layers=3, max_epochs=default_epochs)]
    lo, hi = SPACE['lr']
    while len(out) < k:
        out.append(dict(lr=float(math.exp(rng.uniform(math.log(lo), math.log(hi)))),
                        wd=float(rng.choice(SPACE['wd'])), dropout=float(rng.choice(SPACE['dropout'])),
                        hidden=int(rng.choice(SPACE['hidden'])), layers=int(rng.choice(SPACE['layers'])),
                        max_epochs=int(rng.choice(SPACE['max_epochs']))))
    return out


def with_hp(a, hp):
    b = argparse.Namespace(**vars(a))
    for k in HP_KEYS:
        setattr(b, k, hp[k])
    return b


def lam_grid(arm, a):
    if M.base_arm(arm) == '1a':
        return [0.0]
    return [float(x) for x in (a.kd_alphas if M.base_arm(arm) == '1s' else a.lambdas).split(',')]


def run_name(arm, lam, hp, seed):
    return f'{arm}_lam{lam:g}_lr{hp["lr"]:.2g}_s{seed}'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', default=M.CACHE)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--input', default='std', choices=['std', 'ple-q', 'ple-t'])
    ap.add_argument('--arms', default='1b,1c,1d,1e,1f,1s,1g:1c', help='stage B arms (1a is always included)')
    ap.add_argument('--trials', type=int, default=16)
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--max-epochs', type=int, default=10)
    ap.add_argument('--stages', default='ABC')
    t, rest = ap.parse_known_args(argv)
    a = M.parse_args(['--input', t.input, '--cache', t.cache, '--max-epochs', str(t.max_epochs)] + rest)
    seeds = [int(s) for s in t.seeds.split(',')]

    data = M.TrainStates(t.cache)
    val = load_split('val', out=t.cache)
    evals = {s: np.asarray(load_split(s, ['features'], out=t.cache)['features']) for s in EVAL_SPLITS}
    evals['val'] = np.asarray(val['features'])
    encoder = M.build_encoder(t.input, data, a.ple_bins)
    print(f'{t.tag}: train {data.n} states, input {t.input} ({encoder.out_dim} dims), device {M.device()}', flush=True)

    d = M.run_dir(t.tag)
    log_path = os.path.join(d, 'tune.json')
    log = json.load(open(log_path)) if os.path.exists(log_path) else {'A': [], 'B': {}, 'best': {}}

    def trial(arm, lam, hp, seed, save=False):
        model, info = M.train_one(arm, lam, seed, t.input, data, val, with_hp(a, hp), encoder)
        info['hp'] = hp
        if save:
            M.save_run(t.tag, run_name(arm, lam, hp, seed), model, info, evals)
        return info['val_logloss']

    if 'A' in t.stages:
        log['A'] = []
        for i, hp in enumerate(sample_configs(t.trials, t.max_epochs)):
            v = trial('1a', 0.0, hp, seeds[0])
            log['A'].append(dict(hp=hp, val=v))
            print(f'A {i + 1}/{t.trials} {hp} -> val {v:.2f}', flush=True)
            json.dump(log, open(log_path, 'w'), indent=1)
    trunk = min(log['A'], key=lambda r: r['val'])
    log['best']['1a'] = dict(lam=0.0, hp=trunk['hp'], val=trunk['val'])
    print(f'trunk: {trunk["hp"]} val {trunk["val"]:.2f}', flush=True)

    if 'B' in t.stages:
        for arm in t.arms.split(','):
            res = []
            for lam in lam_grid(arm, a):
                for m in LR_MULTS:
                    hp = dict(trunk['hp'], lr=trunk['hp']['lr'] * m)
                    v = trial(arm, lam, hp, seeds[0])
                    res.append(dict(lam=lam, hp=hp, val=v))
                    print(f'B {arm} lam={lam:g} lr={hp["lr"]:.2g} -> val {v:.2f}', flush=True)
            log['B'][arm] = res
            b = min(res, key=lambda r: r['val'])
            log['best'][arm] = dict(lam=b['lam'], hp=b['hp'], val=b['val'])
            json.dump(log, open(log_path, 'w'), indent=1)

    if 'C' in t.stages:
        summary = {}
        for arm, b in log['best'].items():
            for s in seeds:
                trial(arm, b['lam'], b['hp'], s, save=True)
            summary[arm] = dict(lam=b['lam'], hp=b['hp'], tune_val=b['val'],
                                sweep={str(r['lam']) + f'@lr{r["hp"]["lr"]:.2g}': r['val'] for r in log['B'].get(arm, [])},
                                runs=[run_name(arm, b['lam'], b['hp'], s) for s in seeds])
            json.dump(summary, open(os.path.join(d, 'summary.json'), 'w'), indent=1)
        M.report(t.tag, summary, t.cache)
    json.dump(log, open(log_path, 'w'), indent=1)


if __name__ == '__main__':
    main()

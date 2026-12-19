#!/usr/bin/env python3
"""Run one Phase 1 MLP trial and print its result as one JSON line (for external/agent-driven HP search).

Trains train_mlp.train_one(arm, lam, seed) with the given hyperparameters on a cache (by default the N=2000
size-matched cache) and reports the best val log loss in milli-nats; the objective tune.py uses. Nothing
is saved except the result JSON (--out), so trials are cheap to throw away.

usage: python state_seq/trial.py --arm 1c --lam 1.0 --lr 1e-3 --wd 1e-4 --dropout 0.1 --hidden 256 --layers 3
       [--cache state_seq/cache_scale/n2000] [--input std] [--seed 0] [--out result.json]
last stdout line:  TRIAL_RESULT {"status": "ok" | "diverged", "val_logloss": ..., ...}

--save-tag TAG also saves the run's eval-split predictions under runs/TAG/ and adds it to runs/TAG/summary.json
(one entry per arm; seeds accumulate), so `python state_seq/trial.py --report TAG [--cache ...]` prints the
usual paired-bootstrap table vs the teacher (and 1a, if present) and writes results_TAG.{txt,json}.
"""
import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', default=os.path.join(HERE, 'cache_scale', 'n2000'))
    ap.add_argument('--input', default='std', choices=['std', 'ple-q', 'ple-t'])
    ap.add_argument('--arm')
    ap.add_argument('--save-tag', help='save predictions under runs/<tag>/ and add the run to its summary.json')
    ap.add_argument('--report', metavar='TAG', help='only report runs/<TAG>/summary.json on the eval splits')
    ap.add_argument('--lam', type=float, default=0.0, help='teacher weight (lambda; alpha in [0, 1] for 1s)')
    for k, t, d in (('lr', float, 1e-3), ('wd', float, 1e-4), ('dropout', float, 0.1), ('hidden', int, 256),
                    ('layers', int, 3), ('seed', int, 0), ('max-epochs', int, None), ('kd-temp', float, 1.0)):
        ap.add_argument(f'--{k}', type=t, default=d)
    ap.add_argument('--out')
    t = ap.parse_args(argv)

    import numpy as np
    import scaling
    import train_mlp as M
    from build_data import EVAL_SPLITS, load_split
    if t.report:
        M.report(t.report, json.load(open(os.path.join(M.RUNS, t.report, 'summary.json'))), t.cache)
        return
    if not t.arm:
        raise SystemExit('--arm is required')
    if t.arm == '1s' and not 0 <= t.lam <= 1:
        raise SystemExit('1s needs alpha (--lam) in [0, 1]')
    meta = json.load(open(os.path.join(t.cache, 'meta.json')))
    max_epochs = t.max_epochs or scaling.epochs_for(meta['n_states'])
    a = M.parse_args(['--input', t.input, '--cache', t.cache, '--max-epochs', str(max_epochs),
                      '--lr', str(t.lr), '--wd', str(t.wd), '--dropout', str(t.dropout), '--hidden', str(t.hidden),
                      '--layers', str(t.layers), '--kd-temp', str(t.kd_temp)])
    t0 = time.time()
    data = M.TrainStates(t.cache)
    val = load_split('val', out=t.cache)
    enc = M.build_encoder(t.input, data, a.ple_bins)
    model, info = M.train_one(t.arm, t.lam, t.seed, t.input, data, val, a, enc)
    v = info['val_logloss']
    hist = [h[1] for h in info['history']]
    ok = math.isfinite(v) and all(math.isfinite(h) for h in hist)
    res = dict(status='ok' if ok else 'diverged', val_logloss=v if ok else None, arm=t.arm, lam=t.lam, lr=t.lr,
               wd=t.wd, dropout=t.dropout, hidden=t.hidden, layers=t.layers, seed=t.seed, input=t.input,
               cache=os.path.relpath(t.cache, os.path.dirname(HERE)), n_games=meta['n_games'], steps=info['steps'],
               max_epochs=max_epochs, train_seconds=round(info['seconds'], 1), seconds=round(time.time() - t0, 1))
    if t.save_tag and ok:
        evals = {sp: np.asarray(load_split(sp, ['features'], out=t.cache)['features']) for sp in EVAL_SPLITS}
        evals['val'] = np.asarray(val['features'])
        name = f'{t.arm}_lam{t.lam:g}_lr{t.lr:.3g}_wd{t.wd:g}_do{t.dropout:g}_h{t.hidden}x{t.layers}_s{t.seed}'
        M.save_run(t.save_tag, name, model, info, evals)
        sf = os.path.join(M.RUNS, t.save_tag, 'summary.json')
        summ = json.load(open(sf)) if os.path.exists(sf) else {}
        e = summ.setdefault(t.arm, dict(lam=t.lam, hp={k: res[k] for k in ('lr', 'wd', 'dropout', 'hidden', 'layers')},
                                        runs=[]))
        if name not in e['runs']:
            e['runs'].append(name)
        json.dump(summ, open(sf, 'w'), indent=1)
        res['saved'] = name
    if t.out:
        json.dump(res, open(t.out, 'w'), indent=1)
    print('TRIAL_RESULT ' + json.dumps(res), flush=True)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""5-fold cross-validated win-probability GRUs (train_rnn arm 2a), with and without sequence auxiliaries.

Data: the pooled cache of build_cv_pool.py (train + val + both tournament splits as ordinary games). Fold k holds
out the games with game_id % 5 == k, as models/catboost_nl90_cv. Of the other four folds, 10% of the games
((game_id // 5) % 10 == 0) are the early-stopping set and the rest train. Every game gets exactly one held-out
prediction per config, from the fold model that never saw it.

The model is the plain GRU (2a: GRU + linear WP head, no tree base), architecture and optimiser from the WP GRU
search (--wp-study). Inputs are leak-free (--extras lagged). WP log loss is the objective; auxiliaries are extra
heads on the GRU state, each with its own lambda (train_rnn.aux_terms).

Configs (--configs, name=aux spec):
  control       WP only
  ne+in+end     next_event:0.3 + intent_next:1 + game_end:0.3. Lambdas are the per-kind bests of the 25K
                train/val study (intent_n25000_step2: ne 0.3, in 1, ie 0.3), so they saw some pool games: a small
                optimistic bias, the same for every fold.

Report (results_cv_<tag>.txt/.json): held-out WP log loss (mn = milli-nats, mean over states) per config, the
paired delta vs control with a game bootstrap 95% CI, the CatBoost-style per-game mean loss delta +- SE, each fold's
delta, and the CatBoost-60 (models/catboost_nl90_cv) held-out loss on the same states as a reference.

usage: python state_seq/cv_wp.py --cache state_seq/cache_scale/cv_n25000 --tag cv_n25000 [--folds 0,1,2,3,4]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from build_data import load_split  # noqa: E402
from train_mlp import RUNS, run_dir  # noqa: E402

FOLDS = 5
DEFAULT_CONFIGS = 'control=,ne+in+end=next_event:0.3+intent_next:1+game_end:0.3'
SPLIT = 'all'


def parse_configs(s):
    out = {}
    for part in s.split(','):
        k, v = part.split('=', 1)
        out[k] = v
    return out


def fold_games(gid, k):
    """(train, early-stopping, test) game indices of fold k."""
    gid = gid.astype(np.int64)
    test = gid % FOLDS == k
    es = ~test & ((gid // FOLDS) % 10 == 0)
    return np.flatnonzero(~test & ~es), np.flatnonzero(es), np.flatnonzero(test)


def pool(cache):
    d = load_split(SPLIT, ['game_offsets', 'game_ids', 'labels'], out=cache)
    off = np.asarray(d['game_offsets'])
    return off, np.asarray(d['game_ids'])[off[:-1]], np.asarray(d['labels'], np.float64)


def run_fold(a, k, configs, hp):
    import train_mlp as M
    import train_rnn as RN
    from seq_search import seq_epochs_for
    off, gid, _ = pool(a.cache)
    tr_g, es_g, te_g = fold_games(gid, k)
    d = run_dir(a.tag)
    todo = [c for c in configs if not os.path.exists(os.path.join(d, f'{c}_f{k}.npz'))]
    if not todo:
        return
    rows = np.concatenate([np.arange(off[g], off[g + 1]) for g in tr_g])
    states = M.TrainStates(a.cache, split=SPLIT, rows=rows)
    encoder = M.build_encoder('std', states, 32)  # standardisation fit on this fold's training games only
    tr = RN.Games(SPLIT, None, swap=True, cache=a.cache, states=states, extras='lagged', games=tr_g)
    es = RN.Games(SPLIT, None, cache=a.cache, extras='lagged', games=es_g)
    te = RN.Games(SPLIT, None, cache=a.cache, extras='lagged', games=te_g)
    print(f'fold {k}: train {tr.G} games, early-stop {es.G}, test {te.G}', flush=True)
    for c in todo:
        b = RN.parse_args(['--cache', a.cache, '--extras', 'lagged'])
        for key, v in hp.items():
            if key == 'epoch_mult':
                b.max_epochs = max(1, int(round(seq_epochs_for(tr.G) * v)))
            else:
                setattr(b, key, v)
        b.aux, b.aux_lambda = (configs[c], 1.0) if configs[c] else ('1a', 0.0)
        if a.max_epochs:
            b.max_epochs = a.max_epochs
        name = f'{c}_f{k}'
        init = init_opt = None
        if a.init_from:  # continue training this fold's snapshot: lr * --lr-mult; saved AdamW state if the .pt has it, else fresh + warmup
            ck = torch.load(os.path.join(RUNS, a.init_from, name + '.pt'), map_location='cpu', weights_only=False)
            init, init_opt = ck['state_dict'], ck.get('optimizer')
            b.lr *= a.lr_mult
            b.warmup = a.warmup  # ignored when the snapshot has optimizer state
            b.max_epochs = a.max_epochs or b.max_epochs
        print(f'== {name} aux {b.aux} hp {hp}' + (f' from {a.init_from}, lr {b.lr:.2e}, {b.max_epochs} epochs' if init else ''),
              flush=True)
        model, info = RN.train_one('2a', k, tr, es, encoder, b, None, init_state=init, init_opt=init_opt)
        info.update(hp=hp, fold=k, config=c, aux_spec=configs[c], init_from=a.init_from, lr_mult=a.lr_mult if init else 1.0,
                    init_opt=init_opt is not None)
        np.savez(os.path.join(d, name + '.npz'), rows=te.rows, logit=RN.predict_games(model, te)[te.rows])
        json.dump(info, open(os.path.join(d, name + '.json'), 'w'), indent=1)
        torch.save(RN.checkpoint(model, info), os.path.join(d, name + '.pt'))


def bce(logit, y):
    return np.logaddexp(0, logit) - y * logit


def report(a, configs):
    off, gid, y = pool(a.cache)
    n = len(y)
    game_of = np.repeat(np.arange(len(gid)), np.diff(off))
    src = np.load(os.path.join(a.cache, SPLIT, 'source.npy'))
    sources = json.load(open(os.path.join(a.cache, 'meta.json')))['sources']
    fold_of = (gid.astype(np.int64) % FOLDS)[game_of]
    d = os.path.join(RUNS, a.tag)
    oof = {}
    for c in configs:
        p = np.full(n, np.nan)
        for k in range(FOLDS):
            f = os.path.join(d, f'{c}_f{k}.npz')
            if os.path.exists(f):
                z = np.load(f); p[z['rows']] = z['logit']
        oof[c] = p
    ref = os.path.join(a.cache, SPLIT, 'nl90_logit_oof.npy')
    if os.path.exists(ref):
        oof['catboost60'] = np.load(ref).astype(np.float64)
    done = np.all([~np.isnan(p) for p in oof.values()], 0)
    G = np.bincount(game_of[done], minlength=len(gid))
    gm = G > 0
    loss = {c: np.bincount(game_of[done], weights=bce(p[done], y[done]), minlength=len(gid)) for c, p in oof.items()}
    rng = np.random.default_rng(0)
    boots = rng.integers(0, gm.sum(), size=(a.boot, gm.sum()))
    Gm = G[gm]
    out = dict(tag=a.tag, configs=configs, states=int(done.sum()), games=int(gm.sum()),
               folds_done=sorted({int(k) for k in np.unique(fold_of[done])}), results={})
    lines = [f'{a.tag}: 5-fold CV on game_id % 5, WP GRU (2a), pooled train+val+tournament games '
             f'({out["games"]} games, {out["states"]} states with every config done; folds {out["folds_done"]})',
             'mn = milli-nats of WP log loss, mean over states; delta CI: paired game bootstrap; '
             'game-mean: per-game mean loss (as catboost_nl90_cv), delta +- SE', '']
    base = 'control'
    for c in oof:
        L = loss[c][gm]
        r = dict(mn=1000 * L.sum() / Gm.sum(), game_mean_mn=1000 * float(np.mean(L / Gm)))
        if c != base and base in loss:
            dl = L - loss[base][gm]
            bs = 1000 * dl[boots].sum(1) / Gm[boots].sum(1)
            gd = 1000 * dl / Gm
            r.update(delta=1000 * dl.sum() / Gm.sum(), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                     game_mean_delta=float(gd.mean()), game_mean_se=float(gd.std(ddof=1) / np.sqrt(len(gd))))
            fk = (gid.astype(np.int64) % FOLDS)[gm]
            r['fold_delta'] = {int(k): float(1000 * dl[fk == k].sum() / Gm[fk == k].sum()) for k in np.unique(fk)}
            sk = src[gm]
            r['source_delta'] = {sources[s]: float(1000 * dl[sk == s].sum() / Gm[sk == s].sum()) for s in np.unique(sk)}
        out['results'][c] = r
        line = f'{c:<12} {r["mn"]:8.2f} mn   game-mean {r["game_mean_mn"]:8.2f}'
        if 'delta' in r:
            line += (f'   vs control {r["delta"]:+6.2f} [{r["ci"][0]:+.2f}, {r["ci"][1]:+.2f}]'
                     f'   game-mean {r["game_mean_delta"]:+.2f} +- {r["game_mean_se"]:.2f}'
                     f'\n{"":12} per fold ' + ' '.join(f'{k}:{v:+.2f}' for k, v in r['fold_delta'].items())
                     + '   by source ' + ' '.join(f'{k}:{v:+.2f}' for k, v in r['source_delta'].items()))
        lines.append(line)
    txt = '\n'.join(lines)
    print(txt)
    open(os.path.join(HERE, f'results_{a.tag}.txt'), 'w').write(txt + '\n')
    json.dump(out, open(os.path.join(HERE, f'results_{a.tag}.json'), 'w'), indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--folds', default='0,1,2,3,4')
    ap.add_argument('--configs', default=DEFAULT_CONFIGS, help='name=aux spec, comma separated; empty spec = WP only')
    ap.add_argument('--wp-study', default=os.path.join(RUNS, 'scale_n25000_std_gru', 'study.json'))
    ap.add_argument('--max-epochs', type=int, default=0, help='override the schedule (smoke tests)')
    ap.add_argument('--hp', default='', help='hp overrides, e.g. hidden=64,layers=1 (smoke tests)')
    ap.add_argument('--boot', type=int, default=2000)
    ap.add_argument('--init-from', help='continue from runs/<tag>/<config>_f<k>.pt (same configs and pool)')
    ap.add_argument('--lr-mult', type=float, default=0.5, help='with --init-from: peak lr = study lr * this')
    ap.add_argument('--warmup', type=int, default=100, help='with --init-from and no saved optimizer state: linear warmup steps')
    ap.add_argument('--report-only', action='store_true')
    a = ap.parse_args(argv)
    configs = parse_configs(a.configs)
    if not a.report_only:
        hp = json.load(open(a.wp_study))['2a']['best']['hp']
        for kv in filter(None, a.hp.split(',')):
            k, v = kv.split('=')
            hp[k] = type(hp[k])(v) if k in hp else float(v)
        t0 = time.time()
        for k in (int(x) for x in a.folds.split(',')):
            run_fold(a, k, configs, hp)
            print(f'fold {k} done, {time.time() - t0:.0f}s', flush=True)
    report(a, configs)


if __name__ == '__main__':
    main()

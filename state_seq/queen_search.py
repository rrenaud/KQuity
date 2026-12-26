#!/usr/bin/env python3
"""Small hyperparameter search for queen_style.py.

Fold 0, training on a --train-frac subsample of its training games (chosen by a hash of game id) for --epochs;
scored on the early-stopping set's queen next-action CE (known queens), the number queen_style early-stops on;
fold 0's test games are never scored. The queen vocabulary (>= --min-games side-games) comes from all of fold
0's training games, so every trial scores the same queens.

Objective (--objective gain, the default): the identity gain, CE(ids<cfg>) - CE(anon<cfg>), each trained with the
trial's settings (<cfg> = --ctx '+ctx': both with the skill and scene inputs). The plain ids CE (--objective ce,
the first search's) rewards anything that fits queens better, identity or not: it switched the next-event and
all-player losses off. 'gain' asks what the embeddings add.

Sampler: Optuna GP with Sobol initial points (seq_search.make_sampler). Space:
  emb_dim {8, 16, 32}; lr (GRU, heads) 2e-4..3e-3 log; lr_emb (embeddings, projections, context) 3e-3..1e-1 log;
  emb_dropout 0..0.4; w_players 0..1; w_ne 0.1..1   (w_queen 1, w_end and w_wp 0.1 fixed)

Writes runs/<tag>/search.json (every trial, the best).

usage: python state_seq/queen_search.py --tag queens_search --trials 16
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
import queen_style as QS  # noqa: E402
import train_mlp as M  # noqa: E402
import train_rnn as RN  # noqa: E402
from train_mlp import run_dir  # noqa: E402
from seq_search import make_sampler  # noqa: E402


def main(argv=None):
    import optuna
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--trials', type=int, default=16)
    ap.add_argument('--n-init', type=int, default=6)
    ap.add_argument('--train-frac', type=float, default=0.4)
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--objective', choices=('gain', 'ce'), default='gain')
    ap.add_argument('--ctx', default='+ctx', help="config suffix for both runs ('' for no context)")
    t, rest = ap.parse_known_args(argv)
    a = QS.parse_args(['--tag', t.tag] + rest)
    pool = QS.Pool(a.cache, a.context_file)
    tr_g, es_g, _ = pool.fold(t.fold)
    vocab, _ = pool.vocab(tr_g, a.min_games)
    h = (pool.gid[tr_g].astype(np.int64) * 2654435761) % 1000
    sub = tr_g[h < t.train_frac * 1000]
    rows = np.concatenate([np.arange(pool.off[g], pool.off[g + 1]) for g in sub])
    states = M.TrainStates(a.cache, split=QS.SPLIT, rows=rows, features=a.features)
    tr = RN.Games(QS.SPLIT, None, swap=True, cache=a.cache, states=states, extras='lagged', games=sub, intents=a.intents)
    es = RN.Games(QS.SPLIT, None, cache=a.cache, extras='lagged', games=es_g, features=a.features, intents=a.intents)
    sq = QS.state_queens(pool, vocab, tr.n)
    print(f'search fold {t.fold}: {tr.G} of {len(tr_g)} training games, es {es.G}, {len(vocab)} queens', flush=True)
    d = run_dir(t.tag)
    out = os.path.join(d, 'search.json')
    trials, t0 = [], time.time()

    def objective(trial):
        hp = dict(emb_dim=trial.suggest_categorical('emb_dim', [8, 16, 32]),
                  lr=trial.suggest_float('lr', 2e-4, 3e-3, log=True),
                  lr_emb=trial.suggest_float('lr_emb', 3e-3, 1e-1, log=True),
                  emb_dropout=trial.suggest_float('emb_dropout', 0.0, 0.4),
                  w_players=trial.suggest_float('w_players', 0.0, 1.0),
                  w_ne=trial.suggest_float('w_ne', 0.1, 1.0))
        for k, v in hp.items():
            setattr(a, k, v)
        print(f'== trial {trial.number} {hp}', flush=True)
        fin = lambda x: x if math.isfinite(x) else 5000.0
        _, info = QS.train('ids' + t.ctx, t.fold, a, pool, vocab, sq, tr, es)
        r = dict(n=trial.number, hp=hp, es=fin(info['es_best']), steps=info['steps'], seconds=round(info['seconds'], 1))
        if t.objective == 'gain':
            _, ia = QS.train('anon' + t.ctx, t.fold, a, pool, vocab, sq, tr, es)
            r.update(es_anon=fin(ia['es_best']), gain=r['es'] - fin(ia['es_best']), seconds_anon=round(ia['seconds'], 1))
        r['value'] = r['gain'] if t.objective == 'gain' else r['es']
        trials.append(r)
        best = min(trials, key=lambda x: x['value'])
        json.dump(dict(trials=trials, best=best, objective=t.objective, ctx=t.ctx, train_frac=t.train_frac,
                       fold=t.fold, epochs=a.epochs,
                       fixed=dict(w_queen=a.w_queen, w_end=a.w_end, w_wp=a.w_wp, min_games=a.min_games,
                                  features=a.features)), open(out, 'w'), indent=1)
        print(f'trial {trial.number}: ids {r["es"]:.2f}' + (f' anon {r["es_anon"]:.2f} gain {r["gain"]:+.2f}'
              if 'gain' in r else '') + f' (best {best["value"]:.2f}, trial {best["n"]}) {time.time() - t0:.0f}s',
              flush=True)
        return r['value']

    study = optuna.create_study(direction='minimize', sampler=make_sampler(0, t.n_init, t.trials))
    study.optimize(objective, n_trials=t.trials)
    print(json.dumps(json.load(open(out))['best'], indent=1))


if __name__ == '__main__':
    main()

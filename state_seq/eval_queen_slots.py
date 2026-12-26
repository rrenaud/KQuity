#!/usr/bin/env python3
"""Next-action CE of all 10 player slots for saved queen_style.py models, on their fold's test games, so queen-only
runs (trained on the queen objective, queens known) can be compared with player_style.py runs on workers too.

Writes runs/<tag>/<cfg>_f<k>_slots.npz: rows, ce (n, 10) float16, act (n, 10). player_style.py's report reads
these (--compare-tag).

usage: python state_seq/eval_queen_slots.py --tag queens_v6_skd --configs anon+ctx+time,ids+ctx+time --fold 0
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import queen_style as QS  # noqa: E402
import train_rnn as RN  # noqa: E402
from build_intents import N_PLAYERS  # noqa: E402
from queen_swap import load_model  # noqa: E402
from train_mlp import RUNS, device  # noqa: E402


@torch.no_grad()
def slot_ce(model, games, sq, use_ids, pool, batch_games=128):
    dev = next(model.parameters()).device
    n = games.n
    vs = np.r_[0, np.cumsum(games.lengths)]
    ce = np.zeros((vs[-1], N_PLAYERS), np.float16); act = np.zeros((vs[-1], N_PLAYERS), np.int8)
    order = np.argsort(games.lengths)
    for s in range(0, len(order), batch_games):
        gi = order[s:s + batch_games]
        b = games.batch(gi)
        pos = np.concatenate([vs[g] + np.arange(l) for g, l in zip(gi, b['lens'])])
        qb, qg, tb, tg = QS.batch_queens(sq, b['idx'], n, use_ids, with_true=True)
        out = model(*QS.model_inputs(model, pool, b, n, qb, qg, dev, tb, tg))
        nxt = b['int_next'].to(dev).long()
        c = F.cross_entropy(out['intent'].reshape(-1, QS.N_ACT), nxt.reshape(-1), reduction='none')
        ce[pos] = c.view(-1, N_PLAYERS).cpu().numpy(); act[pos] = nxt.cpu().numpy()
    return ce, act


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', default=os.path.join(HERE, 'cache_scale', 'queens'))
    ap.add_argument('--tag', default='queens_v6_skd')
    ap.add_argument('--configs', default='anon+ctx+time,ids+ctx+time')
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--context-file', default='context_t3')
    ap.add_argument('--features', default='features60_lag')
    ap.add_argument('--min-games', type=int, default=50, help='as in the run (queen_style default)')
    a = ap.parse_args(argv)
    pool = QS.Pool(a.cache, a.context_file)
    tr_g, _, te_g = pool.fold(a.fold)
    vocab, _ = pool.vocab(tr_g, a.min_games)
    dev = device()
    te = None
    for c in a.configs.split(','):
        model, info = load_model(os.path.join(RUNS, a.tag, f'{c}_f{a.fold}.pt'), pool, dev)
        if te is None:
            te = RN.Games(QS.SPLIT, None, cache=a.cache, extras='lagged', games=te_g, features=a.features,
                          intents=info['intents'])
            sq = QS.state_queens(pool, vocab, te.n)
        ce, act = slot_ce(model, te, sq, QS.parse_cfg(c)[0], pool)
        old = np.load(os.path.join(RUNS, a.tag, f'{c}_f{a.fold}.npz'))
        assert (old['rows'] == te.rows).all()
        drift = np.abs(ce[:, list(QS.QSLOT)].astype(np.float32) - old['main_ce']).max()
        print(f'{c}: queen-slot CE matches the saved predictions to {drift:.4f} nats', flush=True)
        np.savez(os.path.join(RUNS, a.tag, f'{c}_f{a.fold}_slots.npz'), rows=te.rows, ce=ce, act=act)


if __name__ == '__main__':
    main()

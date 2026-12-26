#!/usr/bin/env python3
"""Per-queen next-action stats by game situation: replay games through a trained queen-style model
(queen_style.py) and sum, for each queen and each situation bucket, the model's predicted next-action mix (with
the queen's embedding, and with every queen unknown: 'anon', the average queen given the same skill, scene and
time inputs), the true next-action counts, the cross-entropies and the number of states.

Situation buckets are one-dimensional (each state is counted once per column):
  13 EBM attribution columns from the queen's side (build_ebm_attr.py, queen_view: own/opp eggs, berries,
     warriors, workers; maidens, map, snail, berries_available; total logit), in its decile bins;
  map_id   day, night, dusk, twilight;
  game_time  seconds since the game started at the previous event (ts_{t-1}), in GAME_TIME_EDGES bins.

Folds: --folds -1 replays every game through the all-games model (<cfg>_f-1.pt: in-sample, describes styles);
--folds 0,1,2,3,4 replays fold k's held-out games (game_id % 5 == k) through <cfg>_fk.pt, one file per fold, then
sums them into the out-of-fold file (every game predicted by a model that never saw it).

Queens (rows): every queen with >= --min-games side-games in the cache, by user id, then row 0 'other' for the
rest. A queen without an embedding in a fold's model is predicted as unknown there; 'known' counts her states
with an embedding.

Writes runs/<run>/bucket_stats_<cfg>_f<k>.npz (and _oof.npz), with _limit<N> for smoke tests:
  pred, anon, true   (Q, C, B, A) float32 sums of p(action | ids), p(action | anon), one-hot true action
  n, known           (Q, C, B) state counts; ce, ce_anon (Q, C, B) sums of CE of the true action (nats)
  user_id (Q,), columns (C,), n_bins (C,), edges (json), actions (A,), meta (json)
  game, side, g_n, g_ce, g_ce_anon   per (game, side) sums, for bootstrap intervals over games

usage: python state_seq/queen_bucket_stats.py --run queens_all_skd --cfg ids+ctx+time --folds -1
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
import time
import zoneinfo

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import build_ebm_attr as EA  # noqa: E402
import queen_style as QS  # noqa: E402
import train_rnn as RN  # noqa: E402
from queen_swap import load_model  # noqa: E402
from train_mlp import RUNS, device  # noqa: E402

MAPS = ('day', 'night', 'dusk', 'twilight')  # features 45:49, one-hot
GAME_TIME_EDGES = [30, 60, 90, 120, 150, 180, 240, 300]  # seconds


def pacific():
    return datetime.datetime.now(zoneinfo.ZoneInfo('America/Los_Angeles')).isoformat(timespec='seconds')


def run_fold(a, k, pool, attr, edges, ts_prev, qrow_b, qrow_g, user_ids, dev, out_path):
    t0, start = time.time(), pacific()
    d = os.path.join(RUNS, a.run)
    sfx = '_' + a.cfg.replace('+', '_') if a.cfg != 'ids' else ''
    z = np.load(os.path.join(d, f'emb{sfx}_f{k}.npz'))
    model, info = load_model(os.path.join(d, f'{a.cfg}_f{k}.pt'), pool, dev)
    vocab = {int(u): i for i, u in enumerate(z['user_id']) if u >= 0}
    games = np.arange(len(pool.gid)) if k < 0 else pool.fold(k)[2]
    if a.limit:
        games = np.sort(np.random.default_rng(0).choice(games, min(a.limit, len(games)), replace=False))
    view = RN.Games(QS.SPLIT, None, cache=a.cache, extras='lagged', games=games, features=a.features,
                    intents=info['intents'])
    n = view.n
    sq = QS.state_queens(pool, vocab, n)
    Q, C, B, A = len(user_ids) + 1, len(edges) + 2, 10, QS.N_ACT
    nb = [len(e) + 1 for e in edges] + [len(MAPS), len(GAME_TIME_EDGES) + 1]
    assert max(nb) <= B
    acc = {x: torch.zeros(Q * C * B, A, dtype=torch.float64, device=dev) for x in ('pred', 'anon', 'true')}
    acc.update({x: torch.zeros(Q * C * B, dtype=torch.float64, device=dev) for x in ('n', 'known', 'ce', 'ce_anon')})
    g_n = np.zeros((len(games), 2), np.int64); g_ce = np.zeros((len(games), 2)); g_ca = np.zeros((len(games), 2))
    gte = torch.tensor(GAME_TIME_EDGES, dtype=torch.float32, device=dev)
    cols = torch.arange(C, device=dev)
    order = np.argsort(view.lengths)
    print(f'fold {k}: {len(games)} games, {len(vocab)} embedded queens; {Q - 1} queen rows', flush=True)
    with torch.no_grad():
        for s in range(0, len(order), a.batch_games):
            gi = order[s:s + a.batch_games]
            b = view.batch(gi)
            idx, lens = b['idx'], np.asarray(b['lens'])
            qb, qg = QS.batch_queens(sq, idx, n, True)
            lp = {}
            for name, (xb, xg) in (('ids', (qb, qg)), ('anon', (torch.zeros_like(qb), torch.zeros_like(qg)))):
                out = model(*QS.model_inputs(model, pool, b, n, xb, xg, dev))
                lp[name] = F.log_softmax(out['intent'][:, list(QS.QSLOT)].float(), -1)  # (S, 2, A)
            nxt = b['int_next'][:, list(QS.QSLOT)].to(dev).long()                          # (S, 2)
            mp = b['x'][:, 45:49].argmax(1).to(dev)
            gt = torch.bucketize(torch.as_tensor(ts_prev[idx], device=dev), gte, right=True)
            G = np.asarray(attr[idx], np.float32)
            seg = torch.as_tensor(np.repeat(np.arange(len(gi)), lens), device=dev)
            for side, (qrow, known) in enumerate(((qrow_b, qb), (qrow_g, qg))):
                bins = torch.as_tensor(EA.bin_index(EA.queen_view(G, side), edges), device=dev).long()
                bins = torch.cat([bins, mp[:, None], gt[:, None]], 1)                     # (S, C)
                q = torch.as_tensor(qrow[idx], device=dev).long()
                flat = ((q[:, None] * C + cols) * B + bins).reshape(-1)                    # (S * C)
                L, La = lp['ids'][:, side], lp['anon'][:, side]
                y = nxt[:, side]
                ce = -L.gather(1, y[:, None])[:, 0]; ca = -La.gather(1, y[:, None])[:, 0]
                rep = lambda v: v[:, None].expand(-1, C, *v.shape[1:]).reshape(-1, *v.shape[1:]).double()
                acc['pred'].index_add_(0, flat, rep(L.exp()))
                acc['anon'].index_add_(0, flat, rep(La.exp()))
                acc['true'].index_add_(0, flat, rep(F.one_hot(y, A)))
                acc['n'].index_add_(0, flat, rep(torch.ones_like(ce)))
                acc['known'].index_add_(0, flat, rep((known.to(dev) > 0).float()))
                acc['ce'].index_add_(0, flat, rep(ce)); acc['ce_anon'].index_add_(0, flat, rep(ca))
                g_n[gi, side] = lens
                g_ce[gi, side] = torch.zeros(len(gi), dtype=torch.float64, device=dev).index_add_(0, seg, ce.double()).cpu().numpy()
                g_ca[gi, side] = torch.zeros(len(gi), dtype=torch.float64, device=dev).index_add_(0, seg, ca.double()).cpu().numpy()
            if (s // a.batch_games) % 50 == 0:
                print(f'  {min(s + a.batch_games, len(order))}/{len(order)} games {time.time() - t0:.0f}s', flush=True)
    res = {x: v.view(Q, C, B, *v.shape[1:]).cpu().numpy().astype(np.float32) for x, v in acc.items()}
    commit = subprocess.run(['git', '-C', HERE, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    meta = dict(run=a.run, cfg=a.cfg, fold=k, fit='in-sample' if k < 0 else 'held-out fold', games=int(len(games)),
                states=int(g_n.sum() // 2), embedded_queens=len(vocab), intents=info['intents'],
                ebm_attr=json.load(open(os.path.join(a.cache, QS.SPLIT, 'ebm_attr', 'meta.json')))['model'],
                command=' '.join(sys.argv), git_commit=commit, start=start, end=pacific(),
                seconds=round(time.time() - t0, 1))
    save(out_path, res, user_ids, nb, edges, meta, game=games, g_n=g_n, g_ce=g_ce, g_ce_anon=g_ca)
    tot = res['n'][:, 0].sum()
    print(f'fold {k}: {tot:,.0f} queen-states, CE ids {res["ce"][:, 0].sum() / tot:.4f} anon '
          f'{res["ce_anon"][:, 0].sum() / tot:.4f} nats, known {res["known"][:, 0].sum() / tot:.1%}, '
          f'{time.time() - t0:.0f}s -> {out_path}', flush=True)
    return res


def save(path, res, user_ids, nb, edges, meta, **extra):
    np.savez(path + '.tmp.npz', **res, user_id=np.r_[-1, user_ids], columns=np.array(EA.QUEEN_COLS + ['map_id', 'game_time']),
             n_bins=np.array(nb), actions=np.array(QS.ACTIONS),
             edges=json.dumps(dict(zip(EA.QUEEN_COLS, edges), map_id=list(MAPS), game_time=GAME_TIME_EDGES)),
             meta=json.dumps(meta), **extra)
    os.replace(path + '.tmp.npz', path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', default=os.path.join(HERE, 'cache_scale', 'queens'))
    ap.add_argument('--run', default='queens_all_skd')
    ap.add_argument('--cfg', default='ids+ctx+time')
    ap.add_argument('--folds', default='-1')
    ap.add_argument('--context-file', default='context_t3')
    ap.add_argument('--features', default='features60_lag')
    ap.add_argument('--min-games', type=int, default=50, help='queens with at least this many side-games get a row')
    ap.add_argument('--batch-games', type=int, default=256)
    ap.add_argument('--limit', type=int, default=0, help='smoke test: N random games per fold, _limit<N> outputs')
    a = ap.parse_args(argv)

    dev = device()
    pool = QS.Pool(a.cache, a.context_file)
    d = os.path.join(a.cache, QS.SPLIT)
    attr = np.load(os.path.join(d, 'ebm_attr', 'groups.npy'), mmap_mode='r')
    edges = json.load(open(os.path.join(d, 'ebm_attr', 'meta.json')))['bins']['edges']
    ts_prev = np.load(os.path.join(d, 'events', 'ev_ts_prev.npy'), mmap_mode='r')
    u, c = np.unique(np.r_[pool.qb, pool.qg], return_counts=True)
    user_ids = u[(u >= 0) & (c >= a.min_games)]
    row = {int(x): i + 1 for i, x in enumerate(user_ids)}
    qrow_b = np.repeat(np.array([row.get(int(x), 0) for x in pool.qb], np.int16), pool.L)
    qrow_g = np.repeat(np.array([row.get(int(x), 0) for x in pool.qg], np.int16), pool.L)

    tag = f'_limit{a.limit}' if a.limit else ''
    stem = os.path.join(RUNS, a.run, f'bucket_stats_{a.cfg.replace("+", "_")}')
    folds = [int(x) for x in a.folds.split(',')]
    parts = []
    for k in folds:
        p = f'{stem}_f{k}{tag}.npz'
        if not os.path.exists(p):
            run_fold(a, k, pool, attr, edges, ts_prev, qrow_b, qrow_g, user_ids, dev, p)
        parts.append(p)
    if sorted(folds) == list(range(QS.FOLDS)):  # out-of-fold: sum the five held-out folds
        zs = [np.load(p) for p in parts]
        keys = ('pred', 'anon', 'true', 'n', 'known', 'ce', 'ce_anon')
        res = {x: sum(z[x] for z in zs) for x in keys}
        meta = dict(json.loads(str(zs[0]['meta'])), fold='oof', fit='out-of-fold', folds=folds,
                    games=sum(json.loads(str(z['meta']))['games'] for z in zs), end=pacific())
        nb = zs[0]['n_bins'].tolist()
        save(f'{stem}_oof{tag}.npz', res, user_ids, nb, edges, meta, fold_n=np.stack([z['n'] for z in zs]),
             **{x: np.concatenate([z[x] for z in zs]) for x in ('game', 'g_n', 'g_ce', 'g_ce_anon')})
        print(f'out-of-fold sums -> {stem}_oof{tag}.npz')


if __name__ == '__main__':
    main()

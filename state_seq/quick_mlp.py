#!/usr/bin/env python3
"""Quick CPU proxy for the step2 auxiliary comparison: a windowed MLP instead of the GRU.

Input at row t: s_t (snail extrapolated to t-1), s_{t-1..t-K} as stored (zero-padded, with validity flags) and the
lagged clock: no input carries ts_t (next_event.py docstring). WP head is residual on the teacher logit and
zero-initialised, like GRU arm 2b. One auxiliary per run, from the same last hidden layer:

  none         lambda = 0 control
  next_event   CE(event class) + CE(dt bucket)            (build_events.py)
  intent_next  CE of each player's next action, mean over 10 players   (build_intents.py)
  intent_win   BCE over each player's 4 s action set, summed over actions, mean over players
  intent_end   intent_next + CE(game end: winner x condition)

Each kind trains in its own process (--procs) with the same seed and batches. Report: WP log loss (milli-nats) on
val and tourn_old, and the paired game-bootstrap delta vs the control.

usage: python state_seq/quick_mlp.py --cache state_seq/cache_scale/q25k --tag quick_mlp
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)

KINDS = ('none', 'next_event', 'intent_next', 'intent_win', 'intent_end')


def load(cache, split, K):
    import next_event as NE
    from build_data import load_split
    d = NE.NEData(cache, split)
    ind = os.path.join(cache, split, 'intents')
    d.intents = {k: np.load(os.path.join(ind, k + '.npy')) for k in ('int_next', 'int_win', 'int_end')}
    s = load_split(split, ['labels', 'teacher_logit'] + (['teacher_logit_swap'] if split == 'train' else []), out=cache)
    d.y = np.asarray(s['labels'], np.float32)
    d.base = np.asarray(s['teacher_logit'], np.float32)
    d.base_swap = np.asarray(s['teacher_logit_swap'], np.float32) if split == 'train' else None
    d.K = K
    return d


def inputs(d, vidx):
    xs = [d.features(vidx)]
    oks = []
    for j in range(1, d.K + 1):
        x, ok = d.lag(vidx, j)
        xs.append(x); oks.append(ok[:, None])
    return np.concatenate(xs + oks + [d.extra(vidx)], 1).astype(np.float32)


def targets(d, vidx):
    from build_intents import END_SWAP, SLOT_SWAP
    base, sw = vidx % d.n, vidx >= d.n
    t = {'ev': d.classes(vidx), 'dtb': d.buckets(vidx)}
    for k, v in d.intents.items():
        a = v[base].astype(np.int64)
        a[sw] = END_SWAP[a[sw]] if k == 'int_end' else a[sw][:, SLOT_SWAP]
        t[k] = a
    y = d.y[base].copy(); y[sw] = 1 - y[sw]
    b = d.base[base].copy()
    if sw.any():
        b[sw] = d.base_swap[base[sw]]
    t['y'], t['base'] = y, b
    return t


def train_kind(args):
    kind, a = args
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from build_events import N_DT
    from build_intents import K as NA, N_END, N_PLAYERS
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    tr, va = load(a.cache, 'train', a.lags), load(a.cache, 'val', a.lags)
    evs = {s: load(a.cache, s, a.lags) for s in ('val', 'tourn_old')}
    rng = np.random.default_rng(0)
    samp = inputs(tr, rng.choice(2 * tr.n, min(200_000, 2 * tr.n), replace=False))
    mu, sd = samp.mean(0), samp.std(0); sd[sd < 1e-6] = 1
    mu, sd = torch.as_tensor(mu), torch.as_tensor(sd)
    D = samp.shape[1]
    layers, d_in = [], D
    for _ in range(a.layers):
        layers += [nn.Linear(d_in, a.hidden), nn.SiLU(), nn.Dropout(a.dropout)]; d_in = a.hidden
    trunk = nn.Sequential(*layers)
    wp = nn.Linear(a.hidden, 1); nn.init.zeros_(wp.weight); nn.init.zeros_(wp.bias)
    heads = nn.ModuleDict({'ev': nn.Linear(a.hidden, tr.C), 'dt': nn.Linear(a.hidden, N_DT),
                           'int': nn.Linear(a.hidden, N_PLAYERS * NA), 'end': nn.Linear(a.hidden, N_END)})
    params = list(trunk.parameters()) + list(wp.parameters()) + list(heads.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    lam = 0.0 if kind == 'none' else (a.ne_lambda if kind == 'next_event' else a.intent_lambda)
    steps = a.epochs * (2 * tr.n // a.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + np.cos(np.pi * min(s, steps) / steps)))

    def fwd(d, vidx):
        x = (torch.as_tensor(inputs(d, vidx)) - mu) / sd
        return trunk(x)

    def aux_loss(h, t):
        if kind == 'next_event':
            return F.cross_entropy(heads['ev'](h), torch.as_tensor(t['ev'])) + \
                   F.cross_entropy(heads['dt'](h), torch.as_tensor(t['dtb']))
        z = heads['int'](h).view(-1, N_PLAYERS, NA)
        if kind == 'intent_win':
            bits = ((torch.as_tensor(t['int_win']).unsqueeze(-1) >> torch.arange(NA)) & 1).float()
            return F.binary_cross_entropy_with_logits(z[..., 1:], bits[..., 1:], reduction='sum') / (z.shape[0] * N_PLAYERS)
        loss = F.cross_entropy(z.reshape(-1, NA), torch.as_tensor(t['int_next']).reshape(-1))
        if kind == 'intent_end':
            loss = loss + F.cross_entropy(heads['end'](h), torch.as_tensor(t['int_end']))
        return loss

    @torch.no_grad()
    def predict(d):
        trunk.eval()
        out = np.empty(d.n, np.float32)
        for s in range(0, d.n, 65536):
            v = np.arange(s, min(d.n, s + 65536))
            out[v] = (wp(fwd(d, v)).squeeze(-1) + torch.as_tensor(d.base[v])).numpy()
        trunk.train()
        return out

    def val_ll(p):
        return float(np.mean(np.logaddexp(0, p) - va.y * p) * 1000)

    t0, step, best, best_state, hist = time.time(), 0, 1e9, None, []
    eval_every = a.eval_every or max(50, steps // (4 * a.epochs))
    for ep in range(a.epochs):
        order = np.random.default_rng(ep).permutation(2 * tr.n)
        for s in range(0, len(order) - a.batch + 1, a.batch):
            vidx = np.sort(order[s:s + a.batch])
            t = targets(tr, vidx)
            h = fwd(tr, vidx)
            logit = wp(h).squeeze(-1) + torch.as_tensor(t['base'])
            loss = F.binary_cross_entropy_with_logits(logit, torch.as_tensor(t['y']))
            if lam:
                loss = loss + lam * aux_loss(h, t)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); step += 1
            if step % eval_every == 0 or step == steps:
                v = val_ll(predict(va)); hist.append((step, v))
                if v < best:
                    best = v
                    best_state = [p.detach().clone() for p in params]
                print(f'  {kind} step {step}/{steps} val {v:.2f} (best {best:.2f}) {time.time() - t0:.0f}s', flush=True)
    with torch.no_grad():
        for p, b in zip(params, best_state):
            p.copy_(b)
    preds = {s: predict(d) for s, d in evs.items()}
    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, f'{kind}.npz'), **preds)
    json.dump(dict(kind=kind, lam=lam, best_val=best, history=hist, seconds=time.time() - t0),
              open(os.path.join(a.out, f'{kind}.json'), 'w'))
    return kind


def per_game_ll(p, y, off):
    l = np.logaddexp(0, p.astype(np.float64)) - y * p
    return np.add.reduceat(l, off[:-1]), np.diff(off)


def report(a):
    from build_data import load_split
    lines = [f'{a.tag}: windowed MLP ({a.lags} lags, {a.layers}x{a.hidden}), residual on teacher, 1 seed, '
             f'{a.epochs} epochs; lambda next_event {a.ne_lambda}, intents {a.intent_lambda}. '
             'WP log loss in milli-nats per state; delta vs none with a paired game-bootstrap 95% CI (2000 resamples).']
    for split in ('val', 'tourn_old'):
        s = load_split(split, ['labels', 'game_offsets', 'teacher_logit'], out=a.cache)
        y, off = np.asarray(s['labels'], np.float64), np.asarray(s['game_offsets'])
        P = {k: np.load(os.path.join(a.out, k + '.npz'))[split] for k in KINDS if os.path.exists(os.path.join(a.out, k + '.npz'))}
        P['teacher'] = np.asarray(s['teacher_logit'], np.float32)
        G = len(off) - 1
        boot = np.random.default_rng(0).integers(0, G, (2000, G))
        ref, n = per_game_ll(P['none'], y, off)
        lines.append(f'\n== {split}: {G} games, {int(off[-1])} states')
        lines.append(f'{"arm":<12} {"logloss":>8} {"d vs none":>10} {"95% CI":>20}')
        for k, p in P.items():
            g, _ = per_game_ll(p, y, off)
            tot = g.sum() / n.sum() * 1000
            if k == 'none':
                lines.append(f'{k:<12} {tot:8.2f}'); continue
            dg = g - ref
            d = dg.sum() / n.sum() * 1000
            bs = dg[boot].sum(1) / n[boot].sum(1) * 1000
            lo, hi = np.percentile(bs, [2.5, 97.5])
            lines.append(f'{k:<12} {tot:8.2f} {d:+10.2f}   [{lo:+7.2f}, {hi:+7.2f}]{"*" if lo > 0 or hi < 0 else ""}')
    txt = '\n'.join(lines)
    print(txt)
    open(os.path.join(HERE, f'results_{a.tag}.txt'), 'w').write(txt + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', required=True)
    ap.add_argument('--tag', default='quick_mlp')
    ap.add_argument('--kinds', default=','.join(KINDS))
    ap.add_argument('--lags', type=int, default=4)
    ap.add_argument('--hidden', type=int, default=512)
    ap.add_argument('--layers', type=int, default=3)
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--batch', type=int, default=4096)
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--ne-lambda', type=float, default=0.1)
    ap.add_argument('--intent-lambda', type=float, default=0.3)
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--eval-every', type=int, default=0)
    ap.add_argument('--report-only', action='store_true')
    a = ap.parse_args()
    from train_mlp import RUNS
    a.out = os.path.join(RUNS, a.tag)
    if not a.report_only:
        kinds = a.kinds.split(',')
        with get_context('spawn').Pool(len(kinds)) as pool:
            for k in pool.imap_unordered(train_kind, [(k, a) for k in kinds]):
                print('done', k, flush=True)
    report(a)


if __name__ == '__main__':
    main()

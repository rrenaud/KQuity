#!/usr/bin/env python3
"""What do the WP GRUs' hidden states encode? Linear probes on frozen representations.

For every run of a step2 tag (next_event.py step2: '<arm>-lag' controls, '-ne' next-event aux, '-in' / '-iw'
per-player intent aux), freeze the GRU, take its last hidden state h_t at every state, and fit linear heads on
train games for four targets, scored on val games:

  intent_next   each player's next action (build_intents.py), CE per player
  intent_win    each player's action set in the next WINDOW seconds, BCE summed over actions, per player
  next_event    class of event t + its dt bucket (build_events.py), CE(event) + CE(dt)
  end           how the game ends (winner x military / economic / snail), CE
  wp            the game's winner, BCE (for 2b the trained head adds the teacher logit; the probe doesn't)
  rates         next-minute per-player counts (build_rates.py): mean Poisson deviance over 10 players x 5 stats
  snail         next-minute snail displacement: squared error in SDs (train_rnn.snail_loss), x1000 like the rest
  heat          next-10 s counts per screen cell (build_heat.py): mean Poisson deviance over 2 channels x 32 cells

'const' probes a constant input (an intercept per output: the marginal rates), the floor every rep should beat;
rates and heat are also broken down (per stat / channel) as deviance explained vs const in probe_detail.

All in milli-nats per state (lower = the representation makes the target more linearly decodable). A
'state' row probes the GRU's input at t alone (standardized features with the snail fix + lagged clock),
so (state - GRU) is what history adds for that target.

usage: python state_seq/probe_reps.py --cache state_seq/cache_scale/n25000 --tag intent_n25000_step2
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import train_rnn as RN  # noqa: E402
from build_events import N_DT  # noqa: E402
from build_intents import K, N_END, N_PLAYERS  # noqa: E402
from train_mlp import RUNS, Standardize, device  # noqa: E402

TARGETS = ('intent_next', 'intent_win', 'end', 'next_event', 'wp', 'rates', 'snail', 'heat')
SIDE_KEYS = ('rate_cnt', 'rate_expo', 'snail_d', 'heat_cnt', 'heat_expo')


def pick_games(G, n, seed):
    return np.sort(np.random.default_rng(seed).choice(G, min(n, G), replace=False))


@torch.no_grad()
def reps(model, games, gidx, dev, batch_games=256):
    """h (n, d) on dev in float16 and the targets, for the given games (original orientation)."""
    model.eval()
    H, T = [], {k: [] for k in ('int_next', 'int_win', 'int_end', 'ev', 'dtb', 'y') + SIDE_KEYS}
    for s in range(0, len(gidx), batch_games):
        b = games.batch(gidx[s:s + batch_games])
        x, ex = b['x'].to(dev), b['extra'].to(dev)
        if isinstance(model, Standardize):
            h = torch.cat([model(x), ex], 1)
        else:
            _, _, h = model(x, ex, b['lens'], b['base'].to(dev) if RN.needs_base(model.arm) else None)
        H.append(h.half())
        for k in T:
            if k in b:
                T[k].append(b[k].to(dev))
    return torch.cat(H), {k: torch.cat(v) for k, v in T.items() if v}


def probe_loss(z, t, target):
    """Per-row losses in nats."""
    if target == 'intent_next':
        return F.cross_entropy(z.view(-1, K), t['int_next'].reshape(-1), reduction='none').view(-1, N_PLAYERS).mean(1)
    if target == 'intent_win':
        z = z.view(-1, N_PLAYERS, K)[..., 1:]
        bits = ((t['int_win'].unsqueeze(-1) >> torch.arange(K, device=z.device)) & 1)[..., 1:].float()
        return F.binary_cross_entropy_with_logits(z, bits, reduction='none').sum(-1).mean(-1)
    if target == 'end':
        return F.cross_entropy(z, t['int_end'], reduction='none')
    if target == 'rates':
        return RN.rates_loss(None, None, t, z)
    if target == 'snail':
        return RN.snail_loss(None, None, t, z)
    if target == 'heat':
        return RN.heat_loss(None, None, t, z)
    if target == 'next_event':
        C = z.shape[1] - N_DT
        return (F.cross_entropy(z[:, :C], t['ev'], reduction='none') +
                F.cross_entropy(z[:, C:], t['dtb'], reduction='none'))
    return F.binary_cross_entropy_with_logits(z[:, 0], t['y'].float(), reduction='none')


def out_dim(target, n_cls):
    from build_heat import CH, COLS, ROWS
    from build_rates import S
    return {'intent_next': N_PLAYERS * K, 'intent_win': N_PLAYERS * K, 'next_event': n_cls + N_DT, 'wp': 1, 'end': N_END,
            'rates': N_PLAYERS * S, 'snail': 1, 'heat': CH * ROWS * COLS}[target]


@torch.no_grad()
def detail(z, t, target):
    """Summed per-part losses for the breakdown: rates -> deviance per stat (queens and workers apart); snail ->
    squared error; heat -> deviance per channel and per cell."""
    from build_rates import STATS
    from build_heat import CHANNELS
    if target == 'rates':
        expo = t['rate_expo'].clamp_min(1e-3) / 60.0
        cnt = t['rate_cnt']
        d = RN.poisson_dev(z.view(cnt.shape) + expo.log()[:, None, None], cnt)
        out = {f'{r}_{st}': float(d[:, sl, j].sum()) for r, sl in (('queen', [0, 5]), ('worker', [1, 2, 3, 4, 6, 7, 8, 9]))
               for j, st in enumerate(STATS)}
        return out
    if target == 'snail':
        return {'snail_sq': float(RN.snail_loss(None, None, t, z).sum())}
    if target == 'heat':
        e = t['heat_expo']
        cnt = t['heat_cnt'].flatten(1)
        d = RN.poisson_dev(z + (e.clamp_min(1e-3) / 10.0).log()[:, None], cnt) * (e > 0)[:, None]
        d = d.view(len(z), len(CHANNELS), -1).sum(0)
        return {**{c: float(d[i].sum()) for i, c in enumerate(CHANNELS)},
                **{f'{c}_cells': d[i].tolist() for i, c in enumerate(CHANNELS)}}
    return {}


def fit_probe(Htr, Ttr, Hva, Tva, target, n_cls, epochs, seed, batch=4096):
    torch.manual_seed(seed)
    dev = Htr.device
    mu = Htr.float().mean(0); sd = Htr.float().std(0)
    sd = torch.where(sd < 1e-3, torch.ones_like(sd), sd)  # constant columns (e.g. one map only) pass through
    lin = nn.Linear(Htr.shape[1], out_dim(target, n_cls)).to(dev)
    opt = torch.optim.Adam(lin.parameters(), lr=5e-3)
    n = len(Htr)
    steps = epochs * ((n + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(epochs):
        perm = torch.randperm(n, device=dev)
        for s in range(0, n, batch):
            i = perm[s:s + batch]
            loss = probe_loss(lin((Htr[i].float() - mu) / sd), {k: v[i] for k, v in Ttr.items()}, target).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        tot, det = 0.0, {}
        for s in range(0, len(Hva), 65536):
            z = lin((Hva[s:s + 65536].float() - mu) / sd)
            tv = {k: v[s:s + 65536] for k, v in Tva.items()}
            tot += float(probe_loss(z, tv, target).sum())
            for k, v in detail(z, tv, target).items():
                det[k] = (np.add(det[k], v).tolist() if isinstance(v, list) else det[k] + v) if k in det else v
    return 1000 * tot / len(Hva), det


def load_run(path, encoder, dev):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    info = ck['info']
    m = RN.SeqModel(info['arm'], encoder, info['hidden'], info['layers'], 0, None, info.get('dropout', 0.0))
    missing, unexpected = m.load_state_dict(ck['state_dict'], strict=False)
    assert not missing, missing
    assert all(k.startswith(('ne.', 'intent.', 'end.', 'rates.', 'snail.', 'heat.')) for k in unexpected), unexpected
    return m.to(dev)


def breakdown(dets):
    """Deviance explained vs the constant probe, per stat / channel (seed 0 of each rep)."""
    if 'const' not in dets:
        return []
    lines = []
    for target in ('rates', 'snail', 'heat'):
        base = dets['const'].get(target)
        if not base:
            continue
        keys = [k for k, v in base.items() if not isinstance(v, list)]
        lines += ['', f'{target}: % of the constant-prediction loss explained (val, seed 0; deviance, snail: squared error)',
                  f'{"rep":<14}' + ''.join(f'{k.replace("queen_", "Q.").replace("worker_", "W.").replace("kill_", "k_"):>12}' for k in keys)]
        for rep, dd in dets.items():
            if target in dd:
                lines.append(f'{rep:<14}' + ''.join(f'{100 * (1 - dd[target][k] / base[k]):>11.1f}%' for k in keys))
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--train-games', type=int, default=6000)
    ap.add_argument('--val-games', type=int, default=3000)
    ap.add_argument('--epochs', type=int, default=8)
    a = ap.parse_args(argv)
    dev = device()
    d = os.path.join(RUNS, a.tag)
    summary = json.load(open(os.path.join(d, 'summary.json')))
    out_path = os.path.join(d, 'probe.json')
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    games = {}
    for bn in ('teacher_logit', None):
        games[bn] = (RN.Games('train', bn, cache=a.cache, extras='lagged'),
                     RN.Games('val', bn, cache=a.cache, extras='lagged'))
    tr0, va0 = games['teacher_logit']
    gtr, gva = pick_games(tr0.G, a.train_games, 0), pick_games(va0.G, a.val_games, 1)
    n_cls = tr0.ev['C']
    enc = Standardize(np.zeros(52, np.float32), np.ones(52, np.float32))

    targets = [t for t in TARGETS if not ((t in ('rates', 'snail') and tr0.rates is None) or (t == 'heat' and tr0.heat is None))]
    dets = res.pop('_detail', {})

    def run_probes(model, tr, va, seed, key=None, const=False):
        Htr, Ttr = reps(model, tr, gtr, dev)
        Hva, Tva = reps(model, va, gva, dev)
        if const:
            Htr, Hva = torch.ones_like(Htr[:, :1]), torch.ones_like(Hva[:, :1])
        out = {}
        for t in targets:
            out[t], det = fit_probe(Htr, Ttr, Hva, Tva, t, n_cls, a.epochs, seed)
            if det and key and seed == 0:
                dets.setdefault(key, {})[t] = det
        return out

    def save():
        json.dump({**res, '_detail': dets}, open(out_path, 'w'), indent=1)

    first = next(iter(summary.values()))['runs'][0]
    if 'const' not in res:
        m = load_run(os.path.join(d, first + '.pt'), enc, dev)
        res['const'] = [run_probes(m.encoder, tr0, va0, 0, 'const', const=True)]
        print('const', res['const'][0], flush=True)
        save()
    if 'state' not in res:  # GRU input at t: the first run's encoder (train statistics) + lagged extras
        first = next(iter(summary.values()))['runs'][0]
        m = load_run(os.path.join(d, first + '.pt'), enc, dev)
        res['state'] = [run_probes(m.encoder, tr0, va0, 0, 'state')]
        print('state', res['state'][0], flush=True)
        save()
    for arm, s in summary.items():
        if arm in res:
            continue
        bn = RN.base_name_of(arm.split('-')[0])
        tr, va = games['teacher_logit' if bn else None]
        res[arm] = []
        for i, name in enumerate(s['runs']):
            m = load_run(os.path.join(d, name + '.pt'), enc, dev)
            r = run_probes(m, tr, va, i, arm)
            res[arm].append(r)
            print(arm, name, {k: round(v, 2) for k, v in r.items()}, flush=True)
        save()
    lines = [f'{a.tag}: linear probes on frozen GRU states ({a.train_games} train / {a.val_games} val games), '
             'val loss in milli-nats per state, mean +- SD over seeds',
             f'{"rep":<14}' + ''.join(f'{t:>22}' for t in targets)]
    for arm, rs in res.items():
        row = f'{arm:<14}'
        for t in targets:
            v = np.array([r.get(t, np.nan) for r in rs])
            row += f'{v.mean():>14.1f} +-{v.std():5.1f}'
        lines.append(row)
    lines += breakdown(dets)
    txt = '\n'.join(lines)
    print(txt)
    open(os.path.join(HERE, f'results_probe_{a.tag}.txt'), 'w').write(txt + '\n')


if __name__ == '__main__':
    main()

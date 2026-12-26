#!/usr/bin/env python3
"""How much does the seat memory gain as a function of how much history it gets?

Two readings, both on held-out games of the 5 session folds (runs/<tag>: <arm> and <arm>@seat):
  natural    games grouped by how long the current inferred match (no gap >= 120 s) had been running at their start.
             Different games in every bin, so the bins also differ in who plays and how good the games are.
  truncated  the same games, re-scored with the same models given only the last N minutes (or N games) of history.
             The models were trained with full histories, so very short ones are a little unusual for them.
Gain = percent lower perplexity than the memoryless model, 100 * (1 - exp(loss_seat - loss_none)); loss = mean over states.

Step 1 (GPU) writes per-game loss sums to runs/<tag>/history_curve.npz; --report (CPU) writes results_<tag>_history.json.
usage: python state_seq/session_history_curve.py --cache state_seq/cache_scale/cv_n200000 --tag mem_cv_n200000 [--report]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import session_memory as SM  # noqa: E402
from train_mlp import RUNS  # noqa: E402

MINUTES = (0, 2, 4, 6, 8, 10, 15, 20, 30, 45, 60)
GAMES = (0, 1, 2, 3, 4, 6, 8, 12, 16)
BINS = (0, 0.01, 2.5, 5, 10, 15, 20, 30, 45, 60, 90, 1e9)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', required=True); ap.add_argument('--tag', required=True)
    ap.add_argument('--arm', default='ne+in+end'); ap.add_argument('--report', action='store_true')
    a = ap.parse_args()
    d = os.path.join(RUNS, a.tag)
    return report(a, d) if a.report else score(a, d)


def history_minutes(ix, T):
    """(G, K) minutes from the start of each history game to the start of the current game (inf where none)."""
    h = ix['hist']
    return np.where(h >= 0, (T['start'][ix['row']][:, None] - T['start'][h]) / 60, np.inf)


def score(a, d):
    import torch
    import train_gru_fast as GF
    ix, T = SM.load_index(a.cache), dict(np.load(os.path.join(SM.SESS, 'games.npz')))
    age = history_minutes(ix, T)
    data = GF.GpuGames(a.cache, aux=False)
    fold, _ = GF.folds_of(data, 'session', a.cache)
    gof = np.repeat(np.arange(data.G), data.len_np)
    keys = ['none'] + [f'min{m}' for m in MINUTES] + [f'game{g}' for g in GAMES] + ['full']
    out = {k: np.zeros(data.G) for k in keys}
    for k in range(5):
        te = np.flatnonzero(fold == k)
        for arm, mem in ((a.arm, None), (a.arm + '@seat', 'seat')):
            sd = torch.load(os.path.join(d, f'{arm}_f{k}_s0.pt'), map_location='cpu', weights_only=False)['state_dict']
            sd = {n: v for n, v in sd.items() if n.split('.')[0] in ('mu', 'sd', 'gru', 'head', 'memory')}
            m = SM.make(mem, a.cache, data, 512, 3) if mem else None
            model = GF.FastGRU(sd['mu'], sd['sd'], 512, 3, memory=m).to(data.dev); model.load_state_dict(sd)
            for key in (['none'] if m is None else keys[1:]):
                if m is not None:
                    h = ix['hist'].copy()
                    if key.startswith('min'):
                        h[age > float(key[3:])] = -1
                    elif key.startswith('game'):
                        h[:, :SM.K - int(key[4:])] = -1
                    m.hist = torch.as_tensor(h).to(data.dev)
                rows, z = GF.predict(model, data, te)
                out[key] += np.bincount(gof[rows], GF.bce(z, data.y_np[rows]), minlength=data.G)
        ref = np.load(os.path.join(d, f'{a.arm}@seat_f{k}_s0.npz'))
        print(f'fold {k}: full history {1000 * out["full"][te].sum() / data.len_np[te].sum():.2f} mn, stored run '
              f'{1000 * GF.bce(ref["logit"], data.y_np[ref["rows"]]).mean():.2f}', flush=True)
    np.savez(os.path.join(d, 'history_curve.npz'), n=data.len_np, **out)
    sys.stdout.flush(); os._exit(0)


def report(a, d, boot=1000):
    ix, T = SM.load_index(a.cache), dict(np.load(os.path.join(SM.SESS, 'games.npz')))
    z = dict(np.load(os.path.join(d, 'history_curve.npz'))); n = z['n']
    # minutes since the current inferred match began, over the whole chain (not capped at K games)
    ch = np.flatnonzero(T['chain'])
    gap = np.r_[np.inf, T['start'][ch[1:]] - T['end'][ch[:-1]]]; gap[np.r_[True, np.diff(T['cabinet'][ch]) != 0]] = np.inf
    first = np.maximum.accumulate(np.where(gap >= SM.HARD_GAP, np.arange(len(ch)), 0))
    began = np.full(len(T['start']), np.nan); began[ch] = T['start'][ch[first]]
    last, fresh = ix['hist'][:, -1], ix['gap'][:, -1] >= SM.HARD_GAP
    run = np.where(fresh | (last < 0), 0.0, (T['start'][ix['row']] - began[np.maximum(last, 0)]) / 60)
    rng = np.random.default_rng(0)

    def gain(key, m):
        u, i = np.unique(ix['session'][m], return_inverse=True)
        D, N = np.bincount(i, (z[key] - z['none'])[m]), np.bincount(i, n[m])
        w = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), boot)
        g = lambda x: 100 * (1 - np.exp(x))  # noqa: E731
        lo, hi = np.percentile(g((w @ D) / (w @ N)), [2.5, 97.5])
        return dict(gain=float(g(D.sum() / N.sum())), lo=float(lo), hi=float(hi), mn=float(1000 * D.sum() / N.sum()),
                    games=int(m.sum()), perp_none=float(np.exp(z['none'][m].sum() / n[m].sum())),
                    perp_seat=float(np.exp(z[key][m].sum() / n[m].sum())))
    out = dict(natural=[], truncated_minutes={}, truncated_games={})
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = (run >= lo) & (run < hi)
        out['natural'].append(dict(from_min=lo, to_min=hi, median=float(np.median(run[m])), **gain('full', m)))
    age = history_minutes(ix, T)
    covered = np.where(np.isfinite(age[:, 0]), age[:, 0], np.inf)  # how far back the 16 games reach
    sets = {'long matches (>= 30 min)': run >= 30, 'all games': np.ones(len(n), bool)}
    out['history_reach_minutes_p25_50_75'] = np.percentile(covered[run >= 30], [25, 50, 75]).tolist()
    for s, m in sets.items():
        out['truncated_minutes'][s] = [dict(x=x, share_with_history=float((age[m] <= x).any(1).mean()), mean_games=float((age[m] <= x).sum(1).mean()), **gain(f'min{x}', m)) for x in MINUTES]
        out['truncated_games'][s] = [dict(x=x, **gain(f'game{x}', m)) for x in GAMES]
    json.dump(out, open(os.path.join(HERE, f'results_{a.tag}_history.json'), 'w'), indent=1)
    f = lambda r: f'{r["gain"]:+.2f}% [{r["lo"]:+.2f}, {r["hi"]:+.2f}]  perplexity {r["perp_none"]:.4f} -> {r["perp_seat"]:.4f}  {r["mn"]:+.2f} mn  {r["games"]} games'  # noqa: E731
    print('natural: minutes since the inferred match began')
    for r in out['natural']:
        print(f'  {r["from_min"]:6.2f}-{r["to_min"]:<12.5g} {f(r)}')
    print('16 games reach back (min, p25/50/75):', np.round(out['history_reach_minutes_p25_50_75'], 1))
    for kind in ('truncated_minutes', 'truncated_games'):
        for s, rs in out[kind].items():
            print(kind, '|', s)
            for r in rs:
                print(f'  {r["x"]:4d} ' + (f'({r["mean_games"]:4.1f} games) ' if 'mean_games' in r else '') + f(r))


if __name__ == '__main__':
    main()

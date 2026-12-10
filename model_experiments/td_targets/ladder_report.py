#!/usr/bin/env python3
"""Doubling-ladder report: is TD at n games worth a doubling of data?

Reads ladder/results_n{n}_s{seed}_preds.npz (written by run_ladder.sh) and,
pairing per game on the shared holdouts (time + tourn, equal weight), reports
for each rung n:

  td_vs_base      TD(n)   - base(n)     the TD gain at fixed data
  doubling        base(2n) - base(n)    what doubling the data buys
  td_vs_base2x    TD(n)   - base(2n)    < 0: TD at n beats the baseline at 2n
  data_multiplier 2 ** (td_vs_base / doubling): how many times more data the
                  baseline would need to match TD (log-linear interpolation)

Seeds are matched (seed s at n vs seed s at 2n) and averaged; SEs are paired
per-game SEs averaged over seeds.  Also plots log loss vs n with seed bands.

  python model_experiments/td_targets/ladder_report.py
"""

import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LADDER = os.environ.get('KQ_LADDER', os.path.join(HERE, 'ladder'))
HOLDOUTS = ('time', 'tourn')
TD = 'td_hl15'
EPS = 1e-7


def per_game_ll(p, y, gids):
    p = np.clip(p.astype(np.float64), EPS, 1 - EPS)
    ll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    _, inv = np.unique(gids, return_inverse=True)
    return np.bincount(inv, weights=ll) / np.bincount(inv)


def load():
    runs = {}
    for f in glob.glob(os.path.join(LADDER, 'results_n*_s*_preds.npz')):
        n, s = map(int, re.search(r'_n(\d+)_s(\d+)_preds', f).groups())
        z = np.load(f)
        runs[(n, s)] = {k: z[k] for k in z.files}
    return runs


def game_ll(run, model, h):
    return per_game_ll(run[f'{model}__{h}'], run[f'y__{h}'], run[f'gids__{h}'])


def paired(a, b):
    """Equal-weight combination over holdouts of mean(a - b) per game."""
    out = {}
    for h in HOLDOUTS:
        d = a[h] - b[h]
        out[h] = (d.mean(), d.std(ddof=1) / np.sqrt(len(d)))
    out['combined'] = (np.mean([out[h][0] for h in HOLDOUTS]),
                       np.sqrt(sum(out[h][1] ** 2 for h in HOLDOUTS)) / len(HOLDOUTS))
    return out


def main():
    runs = load()
    if not runs:
        sys.exit(f'no ladder predictions in {LADDER}')
    ns = sorted({n for n, _ in runs})
    ref = runs[min(runs)]
    for r in runs.values():  # holdouts must be identical for pairing
        for h in HOLDOUTS:
            assert np.array_equal(r[f'gids__{h}'], ref[f'gids__{h}'])
    ll = {key: {m: {h: game_ll(r, m, h) for h in HOLDOUTS}
                for m in ('baseline', TD)} for key, r in runs.items()}

    def avg(pairs):
        """pairs: list of paired() dicts over seeds -> mean diff, mean se, n."""
        if not pairs:
            return None
        return {k: (float(np.mean([p[k][0] for p in pairs])),
                    float(np.mean([p[k][1] for p in pairs])))
                for k in pairs[0]} | {'seeds': len(pairs)}

    rows = []
    for n in ns:
        seeds = sorted(s for nn, s in runs if nn == n)
        row = {'n': n, 'seeds': seeds,
               'td_vs_base': avg([paired(ll[(n, s)][TD], ll[(n, s)]['baseline'])
                                  for s in seeds])}
        n2 = 2 * n
        s2 = [s for s in seeds if (n2, s) in runs]
        if s2:
            row['doubling'] = avg([paired(ll[(n2, s)]['baseline'], ll[(n, s)]['baseline'])
                                   for s in s2])
            row['td_vs_base2x'] = avg([paired(ll[(n, s)][TD], ll[(n2, s)]['baseline'])
                                       for s in s2])
            g, d = row['td_vs_base']['combined'][0], row['doubling']['combined'][0]
            row['data_multiplier'] = float(2 ** (g / d)) if d < 0 and g < 0 else None
        row['abs_ll'] = {m: {h: float(np.mean([ll[(n, s)][m][h].mean() for s in seeds]))
                             for h in HOLDOUTS} for m in ('baseline', TD)}
        rows.append(row)

    fmt = lambda x: '' if x is None else f'{x["combined"][0]:+.4f} ± {x["combined"][1]:.4f}'
    print(f'{"n games":>8} {"seeds":>5}  {"TD(n)−base(n)":>17}  {"base(2n)−base(n)":>17}  '
          f'{"TD(n)−base(2n)":>17}  {"data ×":>6}')
    for r in rows:
        m = r.get('data_multiplier')
        print(f'{r["n"]:>8} {len(r["seeds"]):>5}  {fmt(r["td_vs_base"]):>17}  '
              f'{fmt(r.get("doubling")):>17}  {fmt(r.get("td_vs_base2x")):>17}  '
              f'{"" if m is None else f"{m:.2f}":>6}')
    print('\nPer holdout, TD(n) − base(n):')
    for r in rows:
        t = r['td_vs_base']
        print(f'{r["n"]:>8}  time {t["time"][0]:+.4f} ± {t["time"][1]:.4f}   '
              f'tourn {t["tourn"][0]:+.4f} ± {t["tourn"][1]:.4f}')
    out = os.path.join(LADDER, 'ladder_report.json')
    with open(out, 'w') as f:
        json.dump(rows, f, indent=2)
    print(f'\nSaved {out}')

    try:
        import matplotlib
    except ImportError:
        print('matplotlib not installed in this env: skipping the plot')
        return
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, h in zip(axes, HOLDOUTS):
        for m, c, lab in (('baseline', '#8f98aa', 'outcome labels'),
                          (TD, '#2550d8', 'TD, recal V, 15 s')):
            xs, mu, sd = [], [], []
            for n in ns:
                vals = [ll[(n, s)][m][h].mean() for nn, s in runs if nn == n]
                xs.append(n); mu.append(np.mean(vals))
                sd.append(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
            mu, sd = np.array(mu), np.array(sd)
            ax.plot(xs, mu, 'o-', color=c, label=lab)
            ax.fill_between(xs, mu - sd, mu + sd, color=c, alpha=0.2)
        ax.set_xscale('log', base=2)
        ax.set_xlabel('training games')
        ax.set_ylabel('per-game log loss')
        ax.set_title(f'{h} holdout')
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    png = os.path.join(LADDER, 'ladder_scaling.png')
    fig.savefig(png, dpi=130)
    print(f'Saved {png}')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Learning-curve figures.

  old_curves.png: pregame rating vs data (player_ratings/results_rating_vs_data.json) and
                  TD(lambda) targets vs data (KQuity-td td_targets/ladder_v2/ladder_report.json).
  new_curves.png: LightGBM-52 / LightGBM-54 (berry) / CatBoost-54 on fresh 2026 games (results.json).
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
SURF, INK, MUTED, GRID = '#fcfcfb', '#1f1f1e', '#6b6b68', '#e6e6e3'
C = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']  # categorical slots 1-4, fixed order
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.edgecolor': GRID,
                     'axes.labelcolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.facecolor': SURF, 'figure.facecolor': SURF, 'axes.grid': True,
                     'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'legend.frameon': False})


def series(ax, x, m, lo, hi, color, label, end_label=True):
    ax.fill_between(x, lo, hi, color=color, alpha=0.18, linewidth=0)
    ax.plot(x, m, color=color, lw=2, marker='o', ms=5, label=label,
            markeredgecolor=SURF, markeredgewidth=1.5)
    if end_label:
        ax.annotate(label, (x[-1], m[-1]), xytext=(8, 0), textcoords='offset points',
                    va='center', color=INK, fontsize=10)


def fmt_x(ax):
    ax.set_xscale('log'); ax.set_xlabel('training games')
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f'{v / 1000:g}K' if v >= 1000 else f'{v:g}'))


def old():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    r = pd.DataFrame(json.loads((ROOT / 'player_ratings/results_rating_vs_data.json').read_text())['runs'])
    r = r[r.n_games >= 5000]  # 1-2K use one tiny model and are noisy
    g = r.groupby('n_games')
    ax = axes[0]
    for col, c, lab in (('rated_base', C[0], 'in-game features'), ('rated_logit', C[1], '+ pregame rating')):
        m, s = g[col].mean(), g[col].std().fillna(0)
        series(ax, m.index.to_numpy(), m.to_numpy(), (m - s).to_numpy(), (m + s).to_numpy(), c, lab)
    fmt_x(ax); ax.set_ylabel('log loss (nats), 2025 rated games')
    ax.set_title('5K games + pregame rating beat 131K games without it', loc='left', color=INK, fontsize=13)
    ax.legend(loc='upper right')
    ax.set_xlim(None, ax.get_xlim()[1] * 2.6)

    lad = json.loads((ROOT.parent / 'KQuity-td/model_experiments/td_targets/ladder_v2/ladder_report.json').read_text())
    n = np.array([e['n'] for e in lad])
    d = np.array([e['td_vs_base']['combined'][0] for e in lad]) * 1000
    se = np.array([e['td_vs_base']['combined'][1] for e in lad]) * 1000
    ax = axes[1]
    ax.axhline(0, color=MUTED, lw=1)
    series(ax, n, d, d - 1.96 * se, d + 1.96 * se, C[1], 'TD(λ) − baseline', end_label=False)
    for x, y, e in zip(n, d, lad):
        ax.annotate(f"{e['seeds'] if isinstance(e['seeds'], int) else len(e['seeds'])} seed"
                    + ('s' if (e['seeds'] if isinstance(e['seeds'], int) else len(e['seeds'])) > 1 else ''),
                    (x, y), xytext=(0, -16), textcoords='offset points', ha='center', fontsize=8, color=MUTED)
    fmt_x(ax); ax.set_ylabel('Δ log loss vs tuned baseline (milli-nats)')
    ax.set_title('TD targets: a small-data trick (below 0 = TD better)', loc='left', color=INK, fontsize=13)
    ax.text(0.98, 0.04, 'band: 95% CI, time + tournament holdouts', transform=ax.transAxes,
            ha='right', fontsize=9, color=MUTED)
    fig.tight_layout(); fig.savefig(HERE / 'old_curves.png', dpi=150); print('wrote old_curves.png')


def new():
    f = HERE / 'results.json'
    if not f.exists():
        return
    rows = []
    for r in json.loads(f.read_text())['runs']:
        for arm, sc in r['scores'].items():
            for k, v in sc.items():
                rows.append(dict(n=r['n_games'], seed=r['seed'], arm=arm, holdout=k, ll=v['mean']))
    df = pd.DataFrame(rows)
    labels = {'lgb52': 'LightGBM, 52 features', 'lgb54': 'LightGBM + berry difficulty',
              'lgb54es': 'LightGBM + berry, tuned', 'cat54': 'CatBoost + berry difficulty'}
    hold = [('tourn', 'tournament'), ('competitive', 'competitive'), ('casual', 'casual')]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    for ax, (k, title) in zip(axes, hold):
        for (arm, lab), c in zip(labels.items(), C):
            g = df[(df.holdout == k) & (df.arm == arm)].groupby('n').ll
            m, lo, hi = g.mean(), g.min(), g.max()
            series(ax, m.index.to_numpy(), m.to_numpy(), lo.to_numpy(), hi.to_numpy(), c, lab, end_label=False)
        fmt_x(ax); ax.set_title(f'fresh 2026 {title} games', loc='left', color=INK, fontsize=13)
    axes[0].set_ylabel('per-game log loss (nats)')
    axes[0].legend(loc='upper right')
    fig.text(0.99, 0.01, 'trained on pre-2026 games; band = range over 2 seeds', ha='right', fontsize=9, color=MUTED)
    fig.tight_layout(); fig.savefig(HERE / 'new_curves.png', dpi=150); print('wrote new_curves.png')


if __name__ == '__main__':
    old(); new()

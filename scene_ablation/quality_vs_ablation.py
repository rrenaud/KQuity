#!/usr/bin/env python3
"""Does per-group game quality predict which groups' data hurts tournament log loss?

Joins group_quality.csv (from group_quality.py) with leave-one-out ablation results
and reports Spearman correlations plus scatter plots.

    python scene_ablation/quality_vs_ablation.py scene_ablation/results_scene.json
    python scene_ablation/quality_vs_ablation.py scene_ablation/results_cabinet.json

Ablation sign convention as in report.py: delta/excess < 0 means removing the group
LOWERS tournament loss (its data hurts). So a quality metric that flags harmful data
would correlate POSITIVELY with delta/excess (low quality -> negative delta).
"""

import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from scipy import stats

from report import random_curve, expected_random

HERE = os.path.dirname(os.path.abspath(__file__))
METRICS = ['qf_pass_rate', 'quality_pct', 'top_quartile', 'logins_mean', 'logins_9plus',
           'full_10p', 'n_qf']
LABELS = {
    'qf_pass_rate': 'QF pass rate', 'quality_pct': 'median quality percentile',
    'top_quartile': 'share in top-25% quality', 'logins_mean': 'mean logins / game',
    'logins_9plus': 'share with 9+ logins', 'full_10p': 'share of 10-player games',
    'n_qf': 'training games',
}


def ablation_table(path):
    res = json.load(open(path))
    runs = list(res['runs'].values())
    base = {r['seed']: r['log_loss'] for r in runs if r['kind'] == 'baseline'}
    xs, means, _ = random_curve(runs, base)
    per = collections.defaultdict(list)
    for r in runs:
        if r['kind'] == 'drop_group' and r['seed'] in base and '+' not in r['name']:
            per[r['name']].append(r)
    rows = []
    for g, rs in per.items():
        d = np.array([r['log_loss'] - base[r['seed']] for r in rs]) * 1000
        rand = expected_random(rs[0]['n_games_removed'], xs, means) * 1000
        rows.append({'group': g, 'seeds': len(rs), 'delta': d.mean(),
                     'se': d.std(ddof=1) / np.sqrt(len(d)), 'excess': d.mean() - rand})
    return res['config']['group_by'], pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('results')
    ap.add_argument('--quality', default=os.path.join(HERE, 'group_quality.csv'))
    args = ap.parse_args()

    level, abl = ablation_table(args.results)
    q = pd.read_csv(args.quality)
    df = abl.merge(q[q.level == level], on='group', how='left')
    stem = os.path.splitext(args.results)[0] + '_vs_quality'

    out = []
    for target in ('delta', 'excess'):
        for m in METRICS:
            rho, p = stats.spearmanr(df[m], df[target])
            out.append({'target': target, 'metric': m, 'spearman': rho, 'p': p})
    corr = pd.DataFrame(out)

    lines = [f'# Game quality vs leave-one-{level}-out ({len(df)} {level}s)', '',
             'Spearman correlation across groups. Positive = higher metric goes with a more '
             'positive delta, i.e. the group\'s data is more useful.', '',
             '| metric | vs delta (rho, p) | vs excess (rho, p) |', '|---|---:|---:|']
    for m in METRICS:
        a = corr[(corr.metric == m) & (corr.target == 'delta')].iloc[0]
        b = corr[(corr.metric == m) & (corr.target == 'excess')].iloc[0]
        lines.append(f'| {LABELS[m]} | {a.spearman:+.2f} ({a.p:.2f}) | {b.spearman:+.2f} ({b.p:.2f}) |')
    cols = ['group', 'seeds', 'delta', 'se', 'excess', 'n_qf', 'n_all', 'qf_pass_rate',
            'quality_pct', 'logins_mean', 'full_10p']
    lines += ['', '| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for _, r in df.sort_values('excess')[cols].iterrows():
        lines.append('| ' + ' | '.join(
            f'{r[c]:,.0f}' if c in ('n_qf', 'n_all', 'seeds') else
            (f'{r[c]:+.3f}' if c in ('delta', 'excess') else
             (f'{r[c]:.3f}' if isinstance(r[c], float) else str(r[c]))) for c in cols) + ' |')
    md = '\n'.join(lines) + '\n'
    open(stem + '.md', 'w').write(md)
    print(md)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    show = ['qf_pass_rate', 'quality_pct', 'logins_mean', 'full_10p']
    fig, axes = plt.subplots(1, len(show), figsize=(4.2 * len(show), 4), sharey=True)
    for ax, m in zip(axes, show):
        size = 15 + 120 * df['n_qf'] / df['n_qf'].max()
        ax.errorbar(df[m], df['excess'], yerr=df['se'], fmt='none', ecolor='0.75', lw=0.8, zorder=1)
        ax.scatter(df[m], df['excess'], s=size, c=np.where(df['excess'] < 0, '#c0392b', '#2e86c1'),
                   alpha=0.8, zorder=2)
        for _, r in df.iterrows():
            if abs(r['excess']) > 0.25 or r['n_qf'] > 0.5 * df['n_qf'].max():
                ax.annotate(r['group'], (r[m], r['excess']), fontsize=7,
                            xytext=(3, 3), textcoords='offset points')
        rho = corr[(corr.metric == m) & (corr.target == 'excess')].iloc[0]
        ax.axhline(0, color='k', lw=0.8)
        ax.set_xlabel(LABELS[m])
        ax.set_title(f'Spearman {rho.spearman:+.2f} (p={rho.p:.2f})', fontsize=10)
    axes[0].set_ylabel('excess delta log loss (milli-nats)\n< 0: data hurts tournament loss')
    fig.suptitle(f'Per-{level} game quality vs leave-one-{level}-out (point size = training games)')
    fig.tight_layout()
    fig.savefig(stem + '.png', dpi=130)
    print(f'Wrote {stem}.md and {stem}.png')


if __name__ == '__main__':
    main()

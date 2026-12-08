#!/usr/bin/env python3
"""Plot player_ratings/results_rating_vs_data.json: test log loss vs training games, with and without the rating."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

BLUE, ORANGE, INK, INK2 = '#257de0', '#f47230', '#191919', '#666666'
d = pd.DataFrame(json.load(open('player_ratings/results_rating_vs_data.json'))['runs'])
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=False)
titles = {'rated': '2025 games KQTrueSkill rates (14,761)', 'all_li': 'All 2025 logged-in games (51,273)'}
for ax, test in zip(axes, ('rated', 'all_li')):
    full_base = d[d.n_games == d.n_games.max()][f'{test}_base'].mean()
    ax.hlines(full_base, 800, d.n_games.max(), color=INK2, lw=1, ls=(0, (3, 3)))
    ax.text(1000, full_base, ' base, all 131K games', color=INK2, fontsize=8, va='bottom')
    for variant, color, label in (('base', BLUE, 'In-game features only'), ('logit', ORANGE, '+ pregame rating')):
        g = d.groupby('n_games')[f'{test}_{variant}'].agg(['mean', 'std'])
        ax.fill_between(g.index, g['mean'] - g['std'], g['mean'] + g['std'], color=color, alpha=0.2, lw=0)
        ax.plot(g.index, g['mean'], color=color, lw=2, marker='o', ms=5, mec='white', mew=1.5)
        ax.text(g.index[-1] * 1.12, g['mean'].iloc[-1], label, color=INK, fontsize=9, va='center')
    ax.set_xscale('log')
    ax.set_xlim(800, 1.2e6)
    ax.set_title(titles[test], fontsize=10, color=INK, loc='left')
    ax.set_xlabel('Training games (log scale)', color=INK2, fontsize=9)
    ax.grid(axis='y', color='#e6e6e6', lw=0.8)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=8)
axes[0].set_ylabel('Test log loss (lower is better)', color=INK2, fontsize=9)
fig.suptitle('Win-probability model: training data vs. pregame player rating (mean ± std over seeds)',
             fontsize=11, color=INK, x=0.01, ha='left')
fig.tight_layout()
fig.savefig('player_ratings/rating_vs_data.png', dpi=150)
print('wrote player_ratings/rating_vs_data.png')

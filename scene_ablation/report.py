#!/usr/bin/env python3
"""Summarize leave_one_out.py results into a markdown table + plots.

    python scene_ablation/report.py scene_ablation/results_scene.json

Columns (all log-loss deltas x 1000, i.e. milli-nats, paired by seed):
  delta     loss(without group) - loss(baseline). Negative = group's data hurts.
  rand      expected delta from dropping the same number of RANDOM games
            (interpolated from the drop_random control runs).
  excess    delta - rand. The group-specific effect beyond "less data".
  se        standard error of delta across seeds.
  d_in      delta restricted to holdout games played in the group's own scene.
  d_out     delta restricted to all other holdout games.
"""

import argparse
import collections
import json
import os

import numpy as np


def load(path):
    res = json.load(open(path))
    runs = list(res['runs'].values())
    return res, runs


def random_curve(runs, base):
    """Per-seed (n_removed, delta) for random drops -> mean curve with (0, 0) anchor."""
    by_frac = collections.defaultdict(list)
    for r in runs:
        if r['kind'] == 'drop_random' and r['seed'] in base:
            by_frac[r['n_games_removed']].append(r['log_loss'] - base[r['seed']])
    xs = np.array([0] + sorted(by_frac))
    means = np.array([0.0] + [np.mean(by_frac[x]) for x in xs[1:]])
    stds = np.array([0.0] + [np.std(by_frac[x], ddof=1) if len(by_frac[x]) > 1 else np.nan
                             for x in xs[1:]])
    return xs, means, stds


def expected_random(n, xs, means):
    if len(xs) < 2:
        return np.nan
    if n <= xs[-1]:
        return float(np.interp(n, xs, means))
    slope = (means[-1] - means[-2]) / (xs[-1] - xs[-2])  # linear extrapolation
    return float(means[-1] + slope * (n - xs[-1]))


def subset_ll(r, mask):
    s = np.asarray(r['game_ll_sum'])[mask].sum()
    n = np.asarray(r['game_ll_n'])[mask].sum()
    return s / n if n else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('results')
    ap.add_argument('--out-md', default=None)
    ap.add_argument('--top', type=int, default=None, help='Only show top/bottom N rows')
    args = ap.parse_args()

    res, runs = load(args.results)
    group_by = res['config']['group_by']
    stem = os.path.splitext(args.results)[0]
    out_md = args.out_md or stem + '.md'

    base_runs = {r['seed']: r for r in runs if r['kind'] == 'baseline'}
    base = {s: r['log_loss'] for s, r in base_runs.items()}
    xs, rmeans, rstds = random_curve(runs, base)

    hold_ids = [str(g) for g in res['holdout_game_ids']]
    hold_scene = np.array([res['holdout_game_scene'].get(g, '<unknown>') for g in hold_ids])

    def scene_of(group):
        return group.split('/')[0] if group_by == 'cabinet' else group

    def label(group):
        """'a+b+c' -> 'scene except x' when it is a scene minus a few of its members."""
        if '+' not in group:
            return group
        parts = set(group.split('+'))
        if group_by == 'cabinet':
            sc = scene_of(group)
            members = {c for c in res['train_counts'] if c.startswith(sc + '/')}
            rest = members - parts
            if parts == members:
                return f'{sc} (all cabinets)'
            if parts <= members and len(rest) <= 2:
                return f'{sc} except ' + ', '.join(sorted(c.split('/', 1)[1] for c in rest))
        return ' + '.join(sorted(parts))

    per_group = collections.defaultdict(list)
    for r in runs:
        if r['kind'] == 'drop_group' and r['seed'] in base:
            per_group[r['name']].append(r)

    rows = []
    for g, rs in per_group.items():
        deltas = np.array([r['log_loss'] - base[r['seed']] for r in rs])
        n_rm = rs[0]['n_games_removed']
        in_mask = hold_scene == scene_of(g)
        d_in = [subset_ll(r, in_mask) - subset_ll(base_runs[r['seed']], in_mask) for r in rs]
        d_out = [subset_ll(r, ~in_mask) - subset_ll(base_runs[r['seed']], ~in_mask) for r in rs]
        rand = expected_random(n_rm, xs, rmeans)
        rows.append({
            'group': label(g), 'n_train': n_rm, 'n_holdout_in_scene': int(in_mask.sum()),
            'seeds': len(rs), 'delta': deltas.mean(),
            'se': deltas.std(ddof=1) / np.sqrt(len(rs)) if len(rs) > 1 else np.nan,
            'rand': rand, 'excess': deltas.mean() - rand,
            'd_in': np.nanmean(d_in) if in_mask.any() else np.nan, 'd_out': np.nanmean(d_out),
        })
    rows.sort(key=lambda r: r['excess'])

    k = 1000.0
    n_seeds = len(base)
    lines = [
        f'# Leave-one-{group_by}-out: tournament holdout log loss',
        '',
        '[Setup](#setup) · [Random-drop control](#random-drop-control) · '
        f'[Results](#results) · [Plot](#plot)',
        '',
        '## Setup',
        '',
        f'- Training pool: `{res["config"]["train_bin"]}`, top {res["n_train_games"]:,} games '
        f'(holdout games excluded), drop_prob={res["config"]["drop_prob"]}, sym-aug, '
        f'{res["config"]["num_leaves"]} leaves / {res["config"]["num_trees"]} trees.',
        f'- Holdout: `{res["config"]["holdout_bin"]}` ({len(hold_ids):,} games, sym-aug).',
        f'- Seeds: {sorted(base)}. Baseline log loss: '
        + ', '.join(f'{base[s]:.5f}' for s in sorted(base))
        + f' (mean {np.mean(list(base.values())):.5f}).',
        f'- Unmapped training games: {res["train_counts"].get("<unknown>", 0):,}.',
        '- All deltas are in milli-nats (log loss x 1000), paired by seed. '
        '**Negative = removing the group lowers tournament loss, i.e. its data hurts.**',
        '',
        '## Random-drop control',
        '',
        '| games dropped | mean delta | std across seeds |',
        '|---:|---:|---:|',
    ]
    for x, m, s in zip(xs[1:], rmeans[1:], rstds[1:]):
        lines.append(f'| {x:,} | {m * k:+.3f} | {s * k:.3f} |')
    lines += [
        '',
        '## Results',
        '',
        f'Sorted by `excess` (delta minus size-matched random-drop delta). '
        f'Top rows are the {group_by}s whose data hurts tournament loss the most.',
        '',
        f'| {group_by} | train games | holdout games in scene | delta | se | rand | excess | d_in | d_out |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    shown = rows if not args.top or len(rows) <= 2 * args.top else rows[:args.top] + rows[-args.top:]
    for r in shown:
        lines.append(
            f'| {r["group"]} | {r["n_train"]:,} | {r["n_holdout_in_scene"]:,} | '
            f'{r["delta"] * k:+.3f} | {r["se"] * k:.3f} | {r["rand"] * k:+.3f} | '
            f'**{r["excess"] * k:+.3f}** | {r["d_in"] * k:+.3f} | {r["d_out"] * k:+.3f} |')

    png = stem + '.png'
    try:
        plot(rows, xs, rmeans, rstds, png, group_by, k)
        lines += ['', '## Plot', '', f'![{group_by} ablation]({os.path.basename(png)})']
    except ImportError:
        pass

    open(out_md, 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'\nWrote {out_md}')


def plot(rows, xs, rmeans, rstds, png, group_by, k):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, max(5, 0.28 * len(rows) + 1.5)),
                                   gridspec_kw={'width_ratios': [3, 2]})
    names = [r['group'] for r in rows]
    exc = np.array([r['excess'] for r in rows]) * k
    se = np.array([r['se'] for r in rows]) * k
    ypos = np.arange(len(rows))[::-1]
    colors = ['#c0392b' if e < 0 else '#2e86c1' for e in exc]
    ax1.barh(ypos, exc, xerr=se, color=colors, alpha=0.8, error_kw={'lw': 1})
    ax1.set_yticks(ypos)
    ax1.set_yticklabels(names, fontsize=8)
    ax1.axvline(0, color='k', lw=0.8)
    ax1.set_xlabel('excess delta log loss (milli-nats)\n< 0: removing this data helps tournament loss')
    ax1.set_title(f'Leave-one-{group_by}-out vs size-matched random drop')

    std = np.nan_to_num(rstds) * k
    ax2.plot(xs, rmeans * k, 'o-', color='0.3', label='random drop (mean)')
    ax2.fill_between(xs, rmeans * k - std, rmeans * k + std, color='0.3', alpha=0.2,
                     label='random drop (±1 std)')
    for r in rows:
        ax2.plot(r['n_train'], r['delta'] * k, 'o', ms=4,
                 color='#c0392b' if r['excess'] < 0 else '#2e86c1')
    for r in rows[:5] + rows[-3:]:
        ax2.annotate(r['group'], (r['n_train'], r['delta'] * k), fontsize=7,
                     xytext=(3, 3), textcoords='offset points')
    ax2.axhline(0, color='k', lw=0.8)
    ax2.set_xlabel('training games removed')
    ax2.set_ylabel('delta log loss (milli-nats)')
    ax2.set_title('Raw delta vs games removed')
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(png, dpi=130)


if __name__ == '__main__':
    main()

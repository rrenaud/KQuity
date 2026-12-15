#!/usr/bin/env python3
"""Size-vs-quality Pareto frontier across every compression method.

Reads every results_*seed*.json in this directory, averages each variant
(label) over the seeds it ran on, groups variants into method families, and
draws each family's Pareto front (smallest KL / log-loss reachable at or below
a given size) plus the overall frontier. Writes pareto_kl.png,
pareto_logloss.png and pareto_frontier.md.

Quality is measured two ways:
  * mean KL(teacher || student) on held-out QF states (fidelity to the teacher);
  * tournament log-loss against real outcomes, minus the teacher's 0.56705
    (accuracy; noisy, since every seed scores the same 693 games).
"""

import collections
import glob
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TEACHER_LL = 0.5670545536099275
TEACHER_BYTES = 1_143_963

# family name, colour, linear/rule-based?, step names
FAMILIES = [
    ('Leaf codebook (step 2)', '#257de0', False, {'2'}),
    ('L1 leaf pruning (step 3)', '#f2a600', True, {'3r+2'}),
    ('Rule list of top paths', '#00b894', True, {'5a-rules', '5a-rules+resid'}),
    ('Node-indicator penalty', '#6a4ce2', True, {'5b-nodes+2', '5b-nodes+resid'}),
    ('Sibling-merge pruning (Ren)', '#ec4647', True, {'5b-ren+2', '5b-ren+resid', '5a-ren', '5a-ren+resid'}),
    ('LightGBM distilled', '#ee7fac', False, {'5a-distill'}),
    ('CatBoost distilled', '#008a17', False, {'6-catboost'}),
    ('EBM (GA2M) + residual', '#f47230', True, {'5a-ebm+resid'}),
]


def load() -> dict[str, list[dict]]:
    by_label: dict[str, list[dict]] = collections.defaultdict(list)
    for p in sorted(glob.glob(os.path.join(HERE, 'results_*seed*.json'))):
        d = json.load(open(p))
        for r in (d['results'] if isinstance(d, dict) else d):
            if r.get('lzma_bytes') and r.get('eval_kl_mean') is not None:
                by_label[(r['step'], r['label'])].append(r)
    return by_label


def summarize(by_label) -> list[dict]:
    rows = []
    for (step, label), rs in by_label.items():
        fam = next((f for f in FAMILIES if step in f[3]), None)
        if fam is None:
            continue
        g = lambda k: np.array([r[k] for r in rs if r.get(k) is not None], float)
        rows.append(dict(family=fam[0], step=step, label=label, n=len(rs),
                         bytes=g('lzma_bytes').mean(), kl=g('eval_kl_mean').mean(),
                         kl_sd=g('eval_kl_mean').std(), tour_kl=g('tour_kl_mean').mean(),
                         dp99=g('eval_dp_p99').mean(),
                         dll=(g('tour_logloss') - TEACHER_LL).mean(),
                         dll_sd=(g('tour_logloss') - TEACHER_LL).std()))
    return rows


def front(rows: list[dict], key: str) -> list[dict]:
    out, best = [], np.inf
    for r in sorted(rows, key=lambda r: (r['bytes'], r[key])):
        if r[key] < best:
            out.append(r); best = r[key]
    return out


def plot(rows, key, sd_key, ylabel, fname, logy=True, min_seeds=1):
    fig, ax = plt.subplots(figsize=(9.5, 6), dpi=150)
    present = [f for f in FAMILIES if any(r['family'] == f[0] and r['n'] >= min_seeds for r in rows)]
    for name, color, linear, _ in present:
        fr = front([r for r in rows if r['family'] == name and r['n'] >= min_seeds], key)
        x = np.array([r['bytes'] for r in fr]) / 1000
        y = np.array([r[key] for r in fr])
        if sd_key:
            sd = np.array([r[sd_key] for r in fr])
            lo = np.maximum(y - sd, y * 0.1) if logy else y - sd
            ax.fill_between(x, lo, y + sd, color=color, alpha=0.15, lw=0, step='post')
        ax.step(x, y, where='post', color=color, lw=2, ls='-' if linear else '--',
                label=f'{name}{" (linear)" if linear else ""}')
        ax.plot(x, y, 'o', color=color, ms=4)
    allf = front([r for r in rows if r['n'] >= min_seeds], key)
    ax.plot([r['bytes'] / 1000 for r in allf], [r[key] for r in allf], 'o', ms=10,
            mfc='none', mec='#191919', mew=1.2, label='Overall Pareto frontier')
    ax.set_xscale('log')
    if logy:
        ax.set_yscale('log')
    else:
        ax.axhline(0, color='#666666', lw=1)
        ax.text(0.22, 0.0002, 'teacher', color='#666666', fontsize=8)
    ticks = [0.25, 0.5, 1, 2, 5, 10, 20, 50]
    ax.set_xticks(ticks); ax.set_xticklabels([f'{t:g}' for t in ticks]); ax.minorticks_off()
    ax.set_xlim(0.2, 60)
    ax.set_xlabel('Encoded model size (KB, LZMA; teacher text is 1,144 KB)')
    ax.set_ylabel(ylabel)
    ax.grid(True, color='#e6e6e6', lw=0.8); ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc='upper right' if logy else 'upper right')
    ax.set_title('Size vs quality of compressed win-probability models (solid = linear/rule-based, '
                 'dashed = tree ensembles); mean over seeds, band ± 1 std', fontsize=9, loc='left')
    fig.tight_layout(); fig.savefig(os.path.join(HERE, fname)); plt.close(fig)


def table(rows, key, fmt) -> str:
    lines = ['| size | method | variant | seeds | mean KL | p99 abs Δp | tour log-loss Δ |',
             '|---|---|---|---|---|---|---|']
    for r in front(rows, key):
        lines.append(f"| {r['bytes'] / 1000:.2f} KB | {r['family']} | {r['label']} | {r['n']} | "
                     f"{r['kl']:.2e} | {100 * r['dp99']:.2f} pp | {r['dll']:+.5f} |")
    return '\n'.join(lines)


def main() -> None:
    rows = summarize(load())
    min_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    plot(rows, 'kl', 'kl_sd', 'Mean KL(teacher ‖ student), held-out states', 'pareto_kl.png',
         min_seeds=min_seeds)
    plot(rows, 'dll', 'dll_sd', 'Tournament log-loss minus teacher (lower is better)',
         'pareto_logloss.png', logy=False, min_seeds=min_seeds)
    keep = [r for r in rows if r['n'] >= min_seeds]
    md = ['# Pareto frontier: size vs quality', '',
          f'Variants with at least {min_seeds} seed(s); means over seeds. Generated by `pareto.py`.', '',
          '## Fidelity: mean KL to the teacher', '', table(keep, 'kl', None), '',
          '## Accuracy: tournament log-loss minus teacher', '', table(keep, 'dll', None), '',
          '## Best point per family by size budget (mean KL)', '']
    budgets = [500, 1000, 2000, 5000, 10000, 15000, 20000, 25000]
    md.append('| family | ' + ' | '.join(f'≤{b / 1000:g} KB' for b in budgets) + ' |')
    md.append('|---|' + '---|' * len(budgets))
    for name, *_ in FAMILIES:
        fam = [r for r in keep if r['family'] == name]
        if not fam:
            continue
        cells = []
        for b in budgets:
            ok = [r['kl'] for r in fam if r['bytes'] <= b]
            cells.append(f'{min(ok):.1e}' if ok else '—')
        md.append(f'| {name} | ' + ' | '.join(cells) + ' |')
    open(os.path.join(HERE, 'pareto_frontier.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Plot size vs KL(teacher || student) across seeds from results_seed*.json."""

import glob
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SERIES = [  # (label, step key, filter, color)
    ('Step 2: codebook (k-means)', lambda r: r['step'] == '2' and not r['refit'], '#257de0'),
    ('Step 2: codebook + LS refit', lambda r: r['step'] == '2' and r['refit'], '#f47230'),
    ('Step 3: relaxed L1 + codebook (Pareto front)', lambda r: r['step'] == '3r+2', '#00b894'),
]


def load() -> list[list[dict]]:
    runs = []
    for p in sorted(glob.glob(os.path.join(HERE, 'results_seed*.json'))):
        runs.append(json.load(open(p))['results'])
    return runs


def series_points(runs, filt, metric, size_key):
    """Per seed, the list of (size, metric) for the series, aligned by label."""
    by_label: dict[str, list[tuple[float, float]]] = {}
    for res in runs:
        for r in res:
            if filt(r):
                by_label.setdefault(r['label'], []).append((r[size_key], r[metric]))
    return by_label


def pareto(points):
    pts = sorted(points)
    out, best = [], np.inf
    for s, k in pts:
        if k < best:
            out.append((s, k)); best = k
    return out


def main() -> None:
    runs = load()
    metric = sys.argv[1] if len(sys.argv) > 1 else 'eval_kl_mean'
    size_key = 'lzma_bytes'
    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=150)
    for name, filt, color in SERIES:
        by_label = series_points(runs, filt, metric, size_key)
        rows = [(np.mean([p[0] for p in v]), np.mean([p[1] for p in v]),
                 np.std([p[1] for p in v])) for v in by_label.values()]
        if name.startswith('Step 3'):
            front = pareto([(s, k) for s, k, _ in rows])
            keep = {(s, k) for s, k in front}
            rows = [r for r in rows if (r[0], r[1]) in keep]
        rows.sort()
        s = np.array([r[0] for r in rows]) / 1000; k = np.array([r[1] for r in rows])
        sd = np.array([r[2] for r in rows])
        ax.plot(s, k, '-o', color=color, lw=2, ms=6, label=name)
        ax.fill_between(s, np.maximum(k - sd, k * 0.05), k + sd, color=color, alpha=0.18, lw=0)
    # step 1 reference sizes (KL ~ 0, so drawn as vertical lines)
    ref = {r['label']: r[size_key] for r in runs[0] if r['step'] == '1'}
    for lab, txt in [('1 dag f32 leaves', 'Step 1: f32 leaves\n(KL≈1e-18)'),
                     ('1 dag f64 leaves', 'Step 1: lossless\n(KL=0)')]:
        x = ref[lab] / 1000
        ax.axvline(x, color='#666666', lw=1, ls='--')
        ax.text(x * 0.98, 0.97, txt, transform=ax.get_xaxis_transform(), ha='right', va='top',
                fontsize=8, color='#444444')
    ax.set_xscale('log'); ax.set_yscale('log')
    ticks = [10, 15, 20, 30, 50, 100]
    ax.set_xticks(ticks); ax.set_xticklabels([str(t) for t in ticks]); ax.minorticks_off()
    ax.set_yticks([10.0 ** p for p in range(-7, -1)])
    ax.set_xlabel('Encoded model size (KB, LZMA, decoded and checked)')
    ax.set_ylabel({'eval_kl_mean': 'Mean KL(teacher ‖ student), held-out QF states',
                   'tour_kl_mean': 'Mean KL(teacher ‖ student), tournament holdout'}.get(metric, metric))
    ax.set_title(f'Compressing current_preferred_model.mdl (1.14 MB text)  ·  {len(runs)} seed{"s" if len(runs) != 1 else ""}, mean ± std',
                 fontsize=10, loc='left')
    ax.grid(True, which='major', color='#e6e6e6', lw=0.8); ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc='lower left')
    fig.tight_layout()
    out = os.path.join(HERE, f'size_vs_kl_{metric.split("_")[0]}.png')
    fig.savefig(out)
    print(out)


if __name__ == '__main__':
    main()

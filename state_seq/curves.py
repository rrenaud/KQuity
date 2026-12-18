#!/usr/bin/env python3
"""Inspect training curves of saved runs for bugs and bad configs; plot them.

Reads runs/<tag>/*.json (train_mlp's per-run info: history = [(step, val_mn[, train_mn])]) and flags:
  nonfinite       NaN/inf in the val or train curve
  best_at_first   best val at the first eval (lr too high, or a broken model/target), with >= 3 evals
  stopped_early   fewer than 3 evals in total
  val_only_worse  every eval after the first is worse than the first
  at_cap          still improving at the last eval and the run hit its step cap (more epochs would help)
  train_rising    train loss in the last quarter of evals is above the first quarter (optimization trouble)
  big_gap         val - train at the best eval > --gap mn (overfitting; train has dropout on, so it's biased up)
  vs_teacher      best val worse than the cache's teacher val by > --teacher-gap mn (likely a bug at large N)

usage: python state_seq/curves.py [TAG ...]       (default: every tag under runs/)
       --plot   also write state_seq/curves/<tag>.png (val solid, train dashed, one panel per arm)
"""
import argparse
import glob
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, 'runs')


def flags(info, gap=40.0):
    h = info.get('history') or []
    out = []
    val = [r[1] for r in h]
    tr = [r[2] for r in h if len(r) > 2]
    if any(not math.isfinite(v) for v in val + tr):
        return ['nonfinite']
    if len(val) < 3:
        out.append('stopped_early')
    else:
        ib = min(range(len(val)), key=val.__getitem__)
        if ib == 0:
            out.append('best_at_first')
        if all(v > val[0] for v in val[1:]):
            out.append('val_only_worse')
        tot = info.get('total_steps')
        if ib == len(val) - 1 and tot and h[-1][0] >= tot:
            out.append('at_cap')
        if len(tr) >= 4:
            q = max(1, len(tr) // 4)
            if sum(tr[-q:]) / q > sum(tr[:q]) / q + 1.0:
                out.append('train_rising')
        if len(h[ib]) > 2 and val[ib] - h[ib][2] > gap:
            out.append(f'big_gap({val[ib] - h[ib][2]:.0f})')
    return out


def teacher_val(tag):
    """The teacher's val log loss for the cache a tag's runs used, if known (scale caches and the main cache)."""
    import numpy as np
    import sys
    sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
    from build_data import CACHE, load_split
    from evaluate import state_loss
    cache = CACHE
    if tag.startswith('scale_n'):
        n = tag.split('_')[1]
        cap = '_preferred' if '_preferred' in tag else '_matched' if '_matched' in tag else ''
        cache = os.path.join(HERE, 'cache_scale', n + cap)
    elif tag.startswith(('optuna_mcp_n', 'hpsearch_n')):
        cache = os.path.join(HERE, 'cache_scale', tag.split('_')[-2])
    try:
        d = load_split('val', ['teacher_logit', 'labels'], out=cache)
    except FileNotFoundError:
        return None
    return float(state_loss(np.asarray(d['teacher_logit'], np.float64), np.asarray(d['labels'], np.float64)).mean() * 1000)


def inspect(tag, gap, teacher_gap, plot):
    files = sorted(f for f in glob.glob(os.path.join(RUNS, tag, '*.json'))
                   if os.path.basename(f) not in ('summary.json', 'tune.json'))
    infos = []
    for f in files:
        try:
            info = json.load(open(f))
        except (ValueError, OSError):
            continue
        if 'history' in info:
            infos.append((os.path.basename(f)[:-5], info))
    if not infos:
        return 0
    tv = teacher_val(tag)
    n_flag = 0
    print(f'== {tag}: {len(infos)} runs' + (f', teacher val {tv:.2f}' if tv else ''))
    for name, info in infos:
        fl = flags(info, gap)
        if tv is not None and info['val_logloss'] - tv > teacher_gap:
            fl.append(f'vs_teacher(+{info["val_logloss"] - tv:.1f})')
        if fl:
            n_flag += 1
            h = info['history']
            print(f'  {name:<40} best {info["val_logloss"]:.2f} evals {len(h)} steps {info["steps"]}: {", ".join(fl)}')
    print(f'  {n_flag} of {len(infos)} runs flagged')
    if plot:
        _plot(tag, infos)
    return n_flag


def _plot(tag, infos):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    arms = sorted({i['arm'] for _, i in infos})
    fig, axes = plt.subplots(1, len(arms), figsize=(4 * len(arms), 3.4), squeeze=False)
    for ax, arm in zip(axes[0], arms):
        for name, info in infos:
            if info['arm'] != arm:
                continue
            h = info['history']
            st = [r[0] for r in h]
            line, = ax.plot(st, [r[1] for r in h], lw=1, label=name.replace(arm + '_', ''))
            if len(h[0]) > 2:
                ax.plot(st, [r[2] for r in h], lw=0.8, ls='--', color=line.get_color())
        ax.set_title(arm); ax.set_xlabel('step'); ax.set_ylabel('log loss (mn)')
        lo = min(min(r[1] for r in i['history']) for _, i in infos if i['arm'] == arm)
        ax.set_ylim(lo - 15, lo + 40)
        ax.legend(fontsize=5)
    fig.suptitle(f'{tag}: val (solid), train label-BCE with dropout (dashed)')
    fig.tight_layout()
    os.makedirs(os.path.join(HERE, 'curves'), exist_ok=True)
    fig.savefig(os.path.join(HERE, 'curves', f'{tag}.png'), dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('tags', nargs='*')
    ap.add_argument('--gap', type=float, default=40.0)
    ap.add_argument('--teacher-gap', type=float, default=30.0)
    ap.add_argument('--plot', action='store_true')
    a = ap.parse_args()
    tags = a.tags or sorted(os.listdir(RUNS)) if os.path.isdir(RUNS) else []
    for t in tags:
        inspect(t, a.gap, a.teacher_gap, a.plot)


if __name__ == '__main__':
    main()

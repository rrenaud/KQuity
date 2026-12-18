#!/usr/bin/env python3
"""Per-state evaluation of predicted logits on the holdout splits.

For each arm (a list of per-seed logit arrays over one eval split's states, in cache order):
  log loss in milli-nats (seed-averaged), accuracy, ECE (15 equal-width bins), log loss by game-time
  bucket (0-30 s, 30-90 s, 90 s+), and the delta against each reference arm with a paired game bootstrap:
  2,000 resamples over games of the seed-averaged per-game summed loss, as in leaf_game_rep/downstream.py.
  Negative delta = the arm is better than the reference.

Metrics other than the deltas are computed on the seed-averaged probability. Delta CIs are percentile
intervals; 'sig' marks a CI that excludes 0.

usage: python state_seq/evaluate.py   # Phase 0: the teacher (and the OOF teacher if built) on every eval split
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from build_data import EVAL_SPLITS, load_split  # noqa: E402

BUCKETS = ((0, 30), (30, 90), (90, np.inf))
N_BOOT = 2000


def sigmoid(z):
    return 1 / (1 + np.exp(-np.asarray(z, np.float64)))


def state_loss(logit, y):
    p = np.clip(sigmoid(logit), 1e-7, 1 - 1e-7)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def per_game_sums(v, off):
    return np.add.reduceat(v, off[:-1]) if len(v) else np.zeros(0)


def ece(p, y, bins=15):
    idx = np.minimum((p * bins).astype(int), bins - 1)
    n = np.bincount(idx, minlength=bins)
    conf = np.bincount(idx, weights=p, minlength=bins); acc = np.bincount(idx, weights=y, minlength=bins)
    m = n > 0
    return float(np.sum(np.abs(conf[m] - acc[m])) / len(p))


def bootstrap_delta(arm_game, ref_game, counts, seed=0, n_boot=N_BOOT):
    """Paired game bootstrap of (arm - ref) mean per-state loss, milli-nats. Returns (delta, lo, hi)."""
    rng = np.random.default_rng(seed)
    d = arm_game - ref_game
    n = len(counts)
    bs = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        bs[b] = d[i].sum() / counts[i].sum() * 1000
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(d.sum() / counts.sum() * 1000), float(lo), float(hi)


def arm_metrics(seed_logits, y, ts, off):
    seed_logits = [np.asarray(s, np.float64) for s in seed_logits]
    losses = [state_loss(s, y) for s in seed_logits]
    p = np.mean([sigmoid(s) for s in seed_logits], axis=0)
    per_seed = [float(L.mean() * 1000) for L in losses]
    L = np.mean(losses, axis=0)
    out = dict(logloss=float(L.mean() * 1000), logloss_seed_sd=float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0,
               logloss_per_seed=per_seed, accuracy=float(np.mean((p > 0.5) == y)), ece=float(ece(p, y)),
               n_seeds=len(seed_logits), buckets={})
    for lo, hi in BUCKETS:
        m = (ts >= lo) & (ts < hi)
        out['buckets'][f'{lo:g}-{hi:g}s'] = dict(logloss=float(L[m].mean() * 1000) if m.any() else None,
                                                 states=int(m.sum()))
    return out, L


def evaluate(arms, split, refs=('teacher',), tag=None, cache=None, out_dir=HERE, extra=None):
    """arms: {name: [logits per seed]} on `split`. 'teacher' is added if absent. Writes results_<tag>.*."""
    kw = {} if cache is None else {'out': cache}
    d = load_split(split, ['labels', 'timestamps', 'game_offsets', 'teacher_logit'], **kw)
    y = np.asarray(d['labels'], np.float64); ts = np.asarray(d['timestamps']); off = np.asarray(d['game_offsets'])
    arms = dict(arms)
    arms.setdefault('teacher', [np.asarray(d['teacher_logit'])])
    counts = np.diff(off).astype(np.float64)
    res, game, Ls = {}, {}, {}
    gi = np.repeat(np.arange(len(counts)), np.diff(off))
    for name, seeds in arms.items():
        res[name], Ls[name] = arm_metrics(_as_list(seeds), y, ts, off)
        game[name] = per_game_sums(Ls[name], off)
    for name in arms:
        res[name]['deltas'] = {}
        for r in refs:
            if r != name and r in arms:
                dlt, lo, hi = bootstrap_delta(game[name], game[r], counts)
                res[name]['deltas'][r] = dict(delta=dlt, ci=[lo, hi], sig=bool(lo > 0 or hi < 0))
                for (blo, bhi) in BUCKETS:
                    m = (ts >= blo) & (ts < bhi)
                    if m.any():
                        # per-bucket paired bootstrap over games, on the bucket's states only
                        a = np.bincount(gi[m], Ls[name][m], len(counts))
                        b = np.bincount(gi[m], Ls[r][m], len(counts))
                        c = np.bincount(gi[m], minlength=len(counts)).astype(np.float64)
                        k = c > 0
                        bd, blo_, bhi_ = bootstrap_delta(a[k], b[k], c[k])
                        res[name]['deltas'][r].setdefault('buckets', {})[f'{blo:g}-{bhi:g}s'] = dict(
                            delta=bd, ci=[blo_, bhi_])
    out = dict(split=split, games=int(len(counts)), states=int(len(y)), arms=res, **(extra or {}))
    if tag:
        json.dump(out, open(os.path.join(out_dir, f'results_{tag}_{split}.json'), 'w'), indent=1)
    return out


def _as_list(s):
    return s if isinstance(s, (list, tuple)) else [s]


def format_table(results, refs=('teacher',)):
    """Text table over a list of evaluate() outputs (one per split)."""
    lines = []
    for r in results:
        lines.append(f"\n== {r['split']}: {r['games']} games, {r['states']} states "
                     f"(log loss in milli-nats per state; delta = arm - ref, negative = arm better)")
        bk = [f'{lo:g}-{hi:g}s' for lo, hi in BUCKETS]
        lines.append(f"{'arm':<22} {'seeds':>5} {'logloss':>8} {'seedSD':>6} {'acc':>6} {'ECE':>6} " +
                     ' '.join(f'{b:>8}' for b in bk) + '   ' +
                     '   '.join(f"{'d vs ' + ref:>12} {'95% CI':>17}" for ref in refs))
        for name, m in r['arms'].items():
            row = (f"{name:<22} {m['n_seeds']:>5} {m['logloss']:>8.2f} {m['logloss_seed_sd']:>6.2f} "
                   f"{m['accuracy'] * 100:>5.2f}% {m['ece'] * 100:>5.2f}% " +
                   ' '.join(f"{m['buckets'][b]['logloss']:>8.2f}" if m['buckets'][b]['logloss'] is not None
                            else f"{'-':>8}" for b in bk))
            for ref in refs:
                dd = m['deltas'].get(ref)
                row += (f"   {dd['delta']:>+12.2f} [{dd['ci'][0]:+7.2f}, {dd['ci'][1]:+7.2f}]{'*' if dd['sig'] else ' '}"
                        if dd else f"   {'':>12} {'':>17} ")
            lines.append(row)
    return '\n'.join(lines)


def write_report(results, tag, refs=('teacher',), out_dir=HERE, header=''):
    txt = (header + '\n' if header else '') + format_table(results, refs)
    open(os.path.join(out_dir, f'results_{tag}.txt'), 'w').write(txt + '\n')
    json.dump({r['split']: r for r in results}, open(os.path.join(out_dir, f'results_{tag}.json'), 'w'), indent=1)
    print(txt)


def main():
    results = []
    for split in EVAL_SPLITS:
        arms = {}
        p = os.path.join(HERE, 'cache', split, 'teacher_logit_oof.npy')
        if os.path.exists(p):
            arms['teacher_oof_mean'] = [np.load(p)]
        results.append(evaluate(arms, split))
    meta = json.load(open(os.path.join(HERE, 'cache', 'meta.json')))
    hdr = 'Phase 0: teacher (current_preferred_model.mdl) on the eval splits\n' + '\n'.join(
        f"  {k}: {v['games']} games, {v['states']} states, states/game mean {v['states_per_game_mean']:.1f} "
        f"p99 {v['states_per_game_p99']:.0f} max {v['states_per_game_max']} (source {v.get('source')})"
        for k, v in meta['splits'].items())
    write_report(results, 'phase0', refs=('teacher',), header=hdr)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Analyze ab_train.py output: log loss per arm/holdout/era, paired game-cluster bootstrap vs legacy.

Usage: python ab_analyze.py DIR   (DIR holds preds_*.npz from ab_train.py)  -> prints a markdown table
"""
import glob
import os
import sys

import numpy as np

NEW_ERA_VID = 12  # 20.11 and later (Dusk has 60 berries); version ids from game_versions.json


def load(d: str) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for f in sorted(glob.glob(os.path.join(d, 'preds_*.npz'))):
        z = np.load(f)
        for k in z.files:
            if k not in out:
                out[k] = z[k]
            elif not k.split('/')[1] == 'pred':
                assert np.array_equal(out[k], z[k]), f'holdout rows differ between runs: {k}'
            else:
                out[k] = z[k]
    return out


def ll(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def boot(d: np.ndarray, g: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of d (per state) with a 95% CI from resampling whole games."""
    _, inv = np.unique(g, return_inverse=True)
    s = np.bincount(inv, d)
    c = np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), (n, len(s)))
    m = s[idx].sum(1) / c[idx].sum(1)
    return float(s.sum() / c.sum()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main() -> None:
    z = load(sys.argv[1])
    arms = sorted({k.split('/')[2] for k in z if '/pred/' in k}, key=['legacy', 'fixed', 'fixed_ver'].index)
    seeds = sorted({int(k.split('/')[3]) for k in z if '/pred/' in k})
    print(f'arms {arms}, seeds {seeds}\n')
    for ho in sorted({k.split('/')[0] for k in z}):
        y, g, vid = z[f'{ho}/y'].astype(np.float64), z[f'{ho}/g'], z[f'{ho}/vid']
        slices = {'all': np.ones(len(y), bool), 'old versions (<20.11)': vid < NEW_ERA_VID,
                  'new versions (>=20.11)': vid >= NEW_ERA_VID}
        print(f'### {ho}: {len(np.unique(g))} games\n')
        print('| slice | games | ' + ' | '.join(f'{a} logloss (mean over seeds ± sd)' for a in arms) +
              ' | ' + ' | '.join(f'{a} - legacy, 95% CI' for a in arms[1:]) + ' |')
        print('|' + '---|' * (2 + len(arms) + len(arms) - 1))
        for sname, m in slices.items():
            if m.sum() == 0 or len(np.unique(g[m])) < 5:
                continue
            per_seed = {a: np.array([ll(z[f'{ho}/pred/{a}/{s}'], y)[m].mean() for s in seeds]) for a in arms}
            cells = [f'{per_seed[a].mean():.4f} ± {per_seed[a].std():.4f}' for a in arms]
            deltas = []
            for a in arms[1:]:
                d = np.mean([ll(z[f'{ho}/pred/{a}/{s}'], y) - ll(z[f'{ho}/pred/legacy/{s}'], y) for s in seeds], axis=0)
                mu, lo, hi = boot(d[m], g[m])
                deltas.append(f'{mu:+.4f} [{lo:+.4f}, {hi:+.4f}]')
            print(f'| {sname} | {len(np.unique(g[m]))} | ' + ' | '.join(cells) + ' | ' + ' | '.join(deltas) + ' |')
        if 'fixed_ver' in arms and 'fixed' in arms:
            d = np.mean([ll(z[f'{ho}/pred/fixed_ver/{s}'], y) - ll(z[f'{ho}/pred/fixed/{s}'], y) for s in seeds], axis=0)
            print('\nfixed_ver - fixed (version feature alone): ' + ', '.join(
                f'{n}: {boot(d[m], g[m])[0]:+.4f} [{boot(d[m], g[m])[1]:+.4f}, {boot(d[m], g[m])[2]:+.4f}]'
                for n, m in slices.items() if m.sum() and len(np.unique(g[m])) >= 5))
        print()


if __name__ == '__main__':
    main()

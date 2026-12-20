#!/usr/bin/env python3
"""Analyze famine_eval.py output: log loss / Brier / accuracy on states with berries_avail == 0."""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = ['legacy', 'previous', 'fixed', 'fixed_ver', 'rebuilt']


def ll(p, y):
    p = np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def boot(d, g, n=2000):
    _, inv = np.unique(g, return_inverse=True)
    s, c = np.bincount(inv, d), np.bincount(inv).astype(float)
    idx = np.random.default_rng(0).integers(0, len(s), (n, len(s)))
    m = s[idx].sum(1) / c[idx].sum(1)
    return s.sum() / c.sum(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def main() -> None:
    a, b = np.load(f'{HERE}/famine/new.npz'), np.load(f'{HERE}/famine/legacy.npz')
    z = {k: a[k] for k in a.files}
    z.update({k: b[k] for k in b.files if '/pred/' in k})
    groups = sorted({k.split('/')[0] for k in z if k.endswith('/y') and k != 'train/y'})
    print(f"rebuilt model's training data: {int(z['train/famine_states'][0]):,} famine states from "
          f"{int(z['train/famine_games'][0]):,} of {int(z['train/famine_games'][1]):,} games "
          f"({100 * z['train/famine_states'][0] / z['train/famine_states'][1]:.2f}% of {int(z['train/famine_states'][1]):,} states, before symmetry augmentation)\n")
    # pooled tournament holdouts
    hos = [g for g in groups if g != 'tail']
    for k in ('y', 'g', 'ts', 'vid', 'berries'):
        z[f'holdouts/{k}'] = np.concatenate([z[f'{h}/{k}'] for h in hos])
    for arm in ARMS:
        if all(f'{h}/pred/{arm}' in z for h in hos):
            z[f'holdouts/pred/{arm}'] = np.concatenate([z[f'{h}/pred/{arm}'] for h in hos])
    # game ids repeat across holdouts only if the sets overlap; make them unique per set for the bootstrap
    z['holdouts/g'] = np.concatenate([z[f'{h}/g'].astype(np.int64) + (i << 40) for i, h in enumerate(hos)])
    for grp in ['holdouts'] + groups:
        y, g, bf = z[f'{grp}/y'].astype(np.float64), z[f'{grp}/g'], z[f'{grp}/berries']
        arms = [m for m in ARMS if f'{grp}/pred/{m}' in z]
        print(f'### {grp}: {len(np.unique(g)):,} games, {len(y):,} states\n')
        print('| states | n states | n games | ' + ' | '.join(f'{m} logloss' for m in arms) + ' | brier (rebuilt) | acc (rebuilt) |')
        print('|---|---|---|' + '---|' * (len(arms) + 2))
        for name, mask in [('berries_avail == 0 (famine)', bf == 0), ('1-5 berries left', (bf >= 1) & (bf <= 5)),
                           ('all states', np.ones(len(y), bool))]:
            if mask.sum() == 0:
                continue
            L = {m: ll(z[f'{grp}/pred/{m}'], y)[mask].mean() for m in arms}
            p = z[f'{grp}/pred/rebuilt'][mask]
            print(f'| {name} | {int(mask.sum()):,} | {len(np.unique(g[mask])):,} | ' + ' | '.join(f'{L[m]:.4f}' for m in arms) +
                  f' | {np.mean((p - y[mask]) ** 2):.4f} | {np.mean((p > 0.5) == (y[mask] > 0.5)):.4f} |')
        fam = bf == 0
        if fam.sum() >= 20:
            print()
            for x, yv in [('rebuilt', 'previous'), ('fixed', 'legacy'), ('fixed_ver', 'fixed')]:
                if x in arms and yv in arms:
                    d = ll(z[f'{grp}/pred/{x}'], y) - ll(z[f'{grp}/pred/{yv}'], y)
                    mu, lo, hi = boot(d[fam], g[fam])
                    print(f'- famine states, {x} - {yv}: {mu:+.4f} log loss [{lo:+.4f}, {hi:+.4f}] (95% CI over games)')
        print()
    print('### Does the model use the feature at famine states?\n')
    print('Famine states re-scored with berries_avail set to 35/70 instead of 0 (mean absolute change in P(win)):\n')
    for grp in groups:
        fam = z[f'{grp}/berries'] == 0
        if fam.sum() == 0:
            continue
        row = [f'{grp}: n={int(fam.sum()):,}']
        for m in ('previous', 'rebuilt'):
            d = np.abs(z[f'{grp}/probe/{m}'] - z[f'{grp}/pred/{m}'][fam])
            row.append(f'{m} {d.mean():.4f} (max {d.max():.3f})')
        print('- ' + '; '.join(row))


if __name__ == '__main__':
    main()

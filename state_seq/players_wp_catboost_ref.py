#!/usr/bin/env python3
"""CatBoost-60 (models/catboost_nl90_cv, the fold model that held each game out) on the held-out states of a
player_style.py run, for comparison with its WP logits on the same states.

Input: the queen cache's features60_lag.npy. Column 49 (snail) there is not lagged (the GRU lags it at batch time),
so CatBoost sees its own feature; column 51 (berries_avail) is lagged at respawns (add_features60.py), a small
handicap for CatBoost, which was trained on the unlagged column.

Writes runs/<tag>/catboost60_f<k>.npz (rows, p) and prints log loss of every config vs CatBoost-60 (paired game
bootstrap 95%).

usage: ~/envs/kquity/bin/python state_seq/players_wp_catboost_ref.py --tag players_wp [--folds 0]
"""
import argparse
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--extra-tags', default='', help='other run tags (same folds) to compare too')
    ap.add_argument('--folds', default='0')
    ap.add_argument('--cache', default=os.path.join(HERE, 'cache_scale', 'queens'))
    a = ap.parse_args()
    import win_model
    off = np.load(os.path.join(a.cache, 'all', 'game_offsets.npy'))
    X = np.load(os.path.join(a.cache, 'all', 'features60_lag.npy'), mmap_mode='r')
    models = win_model.load_cv_win_models()
    boot_rng = np.random.default_rng(0)
    for k in (int(x) for x in a.folds.split(',')):
        d = os.path.join(HERE, 'runs', a.tag)
        out = os.path.join(d, f'catboost60_f{k}.npz')
        runs = {}
        for t in [a.tag] + [t for t in a.extra_tags.split(',') if t]:
            for f in sorted(glob.glob(os.path.join(HERE, 'runs', t, f'*_f{k}.npz'))):
                nm = os.path.basename(f)[:-len(f'_f{k}.npz')]
                if nm.startswith(('emb_', 'catboost60')):
                    continue
                z = np.load(f)
                if 'wp' in z.files:
                    runs[f'{t}:{nm}'] = z
        z0 = next(iter(runs.values()))
        rows, y = z0['rows'], z0['y'].astype(np.float64)
        if os.path.exists(out):
            p = np.load(out)['p']
        else:
            p = models[k].predict(np.asarray(X[rows], np.float32))
            np.savez(out, rows=rows, p=p)
        p = np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7)
        cb = -(y * np.log(p) + (1 - y) * np.log1p(-p))
        g = np.searchsorted(off, rows, side='right') - 1
        _, gi = np.unique(g, return_inverse=True)
        G = gi.max() + 1
        n_g = np.bincount(gi, minlength=G)
        bs = boot_rng.integers(0, G, (1000, G))
        print(f'fold {k}: {len(rows):,} states, {G:,} games')
        print(f'  {"catboost60":60s}{1000 * cb.mean():8.2f}')
        for nm, z in runs.items():
            assert (z['rows'] == rows).all(), nm
            l = z['wp'].astype(np.float64)
            L = np.logaddexp(0, l) - y * l
            s = np.bincount(gi, weights=L - cb, minlength=G)
            b = 1000 * s[bs].sum(1) / n_g[bs].sum(1)
            print(f'  {nm:60s}{1000 * L.mean():8.2f}   vs catboost60 {1000 * (L - cb).mean():+7.2f} '
                  f'[{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}]')
        L0 = np.logaddexp(0, z0['wp0'].astype(np.float64)) - y * z0['wp0']
        print(f'  {"base (pretrained GRU)":60s}{1000 * L0.mean():8.2f}   vs catboost60 {1000 * (L0 - cb).mean():+7.2f}')


if __name__ == '__main__':
    main()

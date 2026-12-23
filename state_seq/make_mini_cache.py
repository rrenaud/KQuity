#!/usr/bin/env python3
"""A small cache cut from a bigger one, for quick CPU runs: the first --train-games train games, --val-games
random val games, and the eval splits symlinked as they are. Per-state arrays (and events/, intents/ sidecars)
are sliced; game_offsets are rebuilt. Arrays not in KEEP are dropped (leaf/contrib targets are not needed by the
GRU arms).

usage: python state_seq/make_mini_cache.py --src state_seq/cache_scale/n25000 --out state_seq/cache_scale/mini5k
"""
import argparse
import json
import os
import shutil

import numpy as np

KEEP = ('features', 'labels', 'game_ids', 'timestamps', 'teacher_logit', 'teacher_logit_swap',
        'teacher_logit_oof', 'teacher_logit_oof_swap')


def cut(src, dst, games):
    off = np.load(os.path.join(src, 'game_offsets.npy'))
    rows = np.concatenate([np.arange(off[g], off[g + 1]) for g in games])
    lens = off[games + 1] - off[games]
    os.makedirs(dst, exist_ok=True)
    np.save(os.path.join(dst, 'game_offsets.npy'), np.r_[0, np.cumsum(lens)].astype(off.dtype))
    n = int(off[-1])
    for sub in ('', 'events', 'intents'):
        sd = os.path.join(src, sub)
        if not os.path.isdir(sd):
            continue
        os.makedirs(os.path.join(dst, sub), exist_ok=True)
        for f in os.listdir(sd):
            if not f.endswith('.npy') or (not sub and f[:-4] not in KEEP):
                continue
            a = np.load(os.path.join(sd, f), mmap_mode='r')
            if a.shape[0] == n:
                np.save(os.path.join(dst, sub, f), np.ascontiguousarray(a[rows]))
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--train-games', type=int, default=5000)
    ap.add_argument('--val-games', type=int, default=1500)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for f in ('meta.json', 'teacher.mdl'):
        if os.path.exists(os.path.join(a.src, f)):
            shutil.copy(os.path.join(a.src, f), a.out)
    G = lambda s: len(np.load(os.path.join(a.src, s, 'game_offsets.npy'))) - 1
    info = {'src': a.src}
    info['train'] = cut(os.path.join(a.src, 'train'), os.path.join(a.out, 'train'), np.arange(min(a.train_games, G('train'))))
    vg = np.sort(np.random.default_rng(0).choice(G('val'), a.val_games, replace=False))
    info['val'] = cut(os.path.join(a.src, 'val'), os.path.join(a.out, 'val'), vg)
    for s in ('tourn_old', 'tourn2026'):
        link = os.path.join(a.out, s)
        if not os.path.exists(link):
            os.symlink(os.path.abspath(os.path.join(a.src, s)), link)
    json.dump(info, open(os.path.join(a.out, 'mini.json'), 'w'), indent=1)
    print(info)


if __name__ == '__main__':
    main()

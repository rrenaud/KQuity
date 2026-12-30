#!/usr/bin/env python3
"""Compare the arms of scripts/seat_roles_queens.sh: paired per-game differences in win-probability log loss and in the
next-action cross-entropy, seeds averaged, 95% intervals from resampling cabinet-days. All games, tournament games, and
games with gold on the left. Uses the seeds every arm has.

usage: python state_seq/seat_role_compare.py [--tag seat_roles] [--cache state_seq/cache_scale/queens]
"""
import argparse
import glob
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = 'ne+in+end@seat@rates-attn'
ARMS = {'pid order': BASE + '@{h}', 'role order': BASE + '@{h}@role',
        'role order + attention inputs': BASE + '-role@{h}@role'}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tag', default='seat_roles'); ap.add_argument('--cache', default=os.path.join(HERE, 'cache_scale', 'queens'))
    ap.add_argument('--holdout', default='online', help="holdout in the run names; the committed results are from 'strict' runs")
    a = ap.parse_args(argv)
    arms = {k: v.format(h=a.holdout) for k, v in ARMS.items()}
    from build_gold_on_left import SESS, load
    C = os.path.join(a.cache, 'all'); R = os.path.join(HERE, 'runs', a.tag)
    off = np.load(f'{C}/game_offsets.npy'); n_g = np.diff(off)
    gid = np.asarray(np.load(f'{C}/game_ids.npy', mmap_mode='r')[off[:-1]]).astype(np.int64)
    y = np.load(f'{C}/labels.npy').astype(np.float64); tour = np.load(f'{C}/team.npz')['tournament'] >= 0
    seeds = {k: {int(re.search(r'_s(\d+)\.npz$', f).group(1)) for f in glob.glob(f'{R}/{glob.escape(v)}_f0_s*.npz')} for k, v in arms.items()}
    use = sorted(set.intersection(*seeds.values())); assert use, seeds
    wp, act, per_seed = {}, {}, {}
    for k, v in arms.items():
        W, I = [], []
        for s in use:
            z = np.load(f'{R}/{v}_f0_s{s}.npz'); rows = z['rows']; l = z['logit'].astype(np.float64)
            g = np.searchsorted(off, rows, 'right') - 1; games = np.unique(g)
            W.append(np.bincount(g, 1e3 * (np.logaddexp(0, l) - y[rows] * l), len(gid))[games])
            assert (np.sort(z['intent_games']) == games).all()
            I.append(1e3 * z['intent_ce'][np.argsort(z['intent_games'])].astype(np.float64)[:, [1, 2, 3, 4, 6, 7, 8, 9]].mean(1))
        wp[k], act[k] = np.mean(W, 0), np.mean(I, 0); n = n_g[games]
        per_seed[k] = dict(wp=[float(x.sum() / n.sum()) for x in W], act=[float(x.sum() / n.sum()) for x in I])
    T = np.load(os.path.join(SESS, 'games.npz')); o = np.argsort(T['game_id']); r = o[np.searchsorted(T['game_id'][o], gid[games])]
    day = ((T['start'][r] - 36000) // 86400).astype(np.int64)
    cl = np.unique(np.c_[T['cabinet'][r], day], axis=0, return_inverse=True)[1].ravel(); nc = cl.max() + 1
    B = np.random.default_rng(0).multinomial(nc, np.full(nc, 1 / nc), 2000).astype(np.float64)
    gol = load(gid[games])
    subsets = {'all': np.ones(len(games), bool), 'tournament': tour[games], 'gold on the left': gol, 'blue on the left': ~gol}
    out = dict(seeds=use, per_seed=per_seed, clusters=int(nc), diffs={})
    L = [f'fold 0, seeds {use}; mn per state (differences: negative = better), 95% intervals over {nc} cabinet-days', '',
         f'{"arm":32}{"WP loss by seed":>34}{"worker next-action loss by seed":>38}']
    for k, v in per_seed.items():
        L.append(f'{k:32}' + f'{" ".join(f"{x:.2f}" for x in v["wp"]):>34}{" ".join(f"{x:.1f}" for x in v["act"]):>38}')
    for name, X in (('win probability', wp), ('worker next action', act)):
        for p, q in (('role order', 'pid order'), ('role order + attention inputs', 'role order'), ('role order + attention inputs', 'pid order')):
            L += ['', f'{name}: {p}  -  {q}']
            for sn, m in subsets.items():
                d = np.bincount(cl[m], (X[p] - X[q])[m], nc); w = np.bincount(cl[m], n[m], nc); b = (B @ d) / (B @ w)
                e = dict(d=float(d.sum() / w.sum()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), games=int(m.sum()))
                out['diffs'][f'{name}|{p}|{q}|{sn}'] = e
                L.append(f'  {sn:18}{e["games"]:7} games  {e["d"]:+.2f} [{e["lo"]:+.2f}, {e["hi"]:+.2f}]')
    txt = '\n'.join(L); print(txt)
    open(os.path.join(HERE, f'results_{a.tag}_gru.txt'), 'w').write(txt + '\n')
    json.dump(out, open(os.path.join(HERE, f'results_{a.tag}_gru.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()

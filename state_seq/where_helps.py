#!/usr/bin/env python3
"""Where does the sequence model (2b, 200K) beat the LightGBM teacher?

Per state: delta = log loss(2b) - log loss(teacher), in milli-nats (negative = the GRU is better); the 2b
loss is the mean over its seeds' per-state losses, as in evaluate.py. Slices: game clock, time left in the
game, fraction of the game elapsed, game length, map, win condition, the event that just happened, teacher
confidence. Each cell: states share, teacher loss, mean delta with a 95% game-level Poisson bootstrap CI, and
the slice's share of the total gain (sum of deltas over the slice / sum over the split).

Win condition and game end come from each game's own events (build_events.walk_split), which also covers
tourn2026 (no aligned sidecar there: its previous-event slice uses only the games whose walk matches the cache).

usage: python state_seq/where_helps.py [--tag ne_n200000_step2] [--arm 2b-ne] [--cache state_seq/cache_scale/n200000]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import build_events as BE  # noqa: E402
from build_data import data_path, load_split  # noqa: E402
from evaluate import state_loss  # noqa: E402

MAPS = ('day', 'night', 'dusk', 'twilight')
WINCON = ('military', 'economic', 'snail')
SPLITS = ('val', 'tourn2026', 'tourn_old')


def game_info(cache, split, workers=16):
    """Per game: map, win condition, winner, end time; per state: previous event key (or '' if unknown)."""
    d = load_split(split, ['game_offsets', 'game_ids', 'timestamps', 'features'], out=cache)
    off = np.asarray(d['game_offsets']); gids = np.asarray(d['game_ids'])[off[:-1]]
    ts = np.asarray(d['timestamps'], np.float64)
    walked = BE.walk_split(data_path(BE.SOURCES[split]), gids, workers)
    G = len(gids)
    info = dict(map=np.full(G, -1), wincon=np.full(G, -1), t_end=np.zeros(G))
    prev = np.full(int(off[-1]), '', dtype=object)
    feats = d['features']
    for i, g in enumerate(gids):
        s, e = off[i], off[i + 1]
        info['map'][i] = int(np.argmax(np.asarray(feats[s, 45:49])))
        r = walked.get(int(g))
        if r is None:
            info['t_end'][i] = ts[e - 1]
            continue
        vic = [j for j, op in enumerate(r['ev_op']) if op == BE.EC.OP_VICTORY]
        j = vic[-1]
        info['wincon'][i] = int(r['ev_sub'][j])
        info['t_end'][i] = r['ts'][j]
        if len(r['ts']) == e - s and np.abs(np.asarray(r['ts']) - ts[s:e]).max() <= BE.TS_TOL:
            keys = ['start'] + [BE.key_of(o, t, u) for o, t, u in zip(r['ev_op'][:-1], r['ev_team'][:-1],
                                                                       r['ev_sub'][:-1])]
            prev[s:e] = keys
    return off, ts, info, prev


def prev_family(k):
    """Coarse family of the previous event, team-agnostic."""
    if k == '':
        return None
    if k == 'start':
        return 'game start'
    op, _, sub = k.split(':')
    if op == 'kill':
        return 'kill: ' + ('queen', 'soldier', 'worker')[int(sub)]
    if op in ('bless_maiden', 'use_maiden'):
        return ('gate taken: ' if op == 'bless_maiden' else 'gate used: ') + ('speed', 'warrior')[int(sub)]
    return {'carry_food': 'berry pickup', 'deposit': 'berry deposit', 'kick_in': 'berry kick-in',
            'snail_eat': 'snail eat', 'snail_escape': 'snail escape', 'snail_on': 'snail mount',
            'snail_off': 'snail dismount', 'spawn': 'spawn'}.get(op, op)


def slice_table(delta, tl, gidx, labels, order=None, B=1000, seed=0):
    """Per slice label: share, teacher loss, mean delta + CI, share of total gain. Poisson bootstrap over games."""
    rng = np.random.default_rng(seed)
    G = gidx.max() + 1
    W = rng.poisson(1.0, size=(B, G)).astype(np.float64)
    total = delta.sum()
    rows = []
    labs = order or sorted({l for l in labels if l is not None})
    for lab in labs:
        m = np.array([l == lab for l in labels]) if labels.dtype == object else labels == lab
        if not m.any():
            continue
        gs = np.bincount(gidx[m], weights=delta[m], minlength=G)
        gn = np.bincount(gidx[m], minlength=G).astype(np.float64)
        boot = (W @ gs) / np.maximum(W @ gn, 1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append(dict(slice=str(lab), states=int(m.sum()), share=float(m.mean()),
                         games=int((gn > 0).sum()), teacher=float(tl[m].mean()), delta=float(delta[m].mean()),
                         lo=float(lo), hi=float(hi), gain_share=float(delta[m].sum() / total)))
    return rows


def bucket(x, edges, names):
    i = np.searchsorted(np.asarray(edges), x, side='right')
    return np.asarray(names, dtype=object)[i]


def analyze(cache, tag, arm, split):
    from train_mlp import load_preds
    summ = json.load(open(os.path.join(HERE, 'runs', tag, 'summary.json')))
    d = load_split(split, ['labels', 'teacher_logit'], out=cache)
    y = np.asarray(d['labels'], np.float64)
    tl = state_loss(np.asarray(d['teacher_logit'], np.float64), y) * 1000
    al = np.mean([state_loss(np.asarray(load_preds(tag, r, split), np.float64), y) for r in summ[arm]['runs']],
                 axis=0) * 1000
    delta = al - tl
    off, ts, info, prev = game_info(cache, split)
    L = np.diff(off)
    gidx = np.repeat(np.arange(len(L)), L)
    t_end = info['t_end'][gidx]
    left = t_end - ts
    frac = ts / np.maximum(t_end, 1e-6)
    p_t = 1 / (1 + np.exp(-np.asarray(d['teacher_logit'], np.float64)))
    conf = np.abs(p_t - 0.5)
    S = {}
    S['game clock (s)'] = slice_table(delta, tl, gidx, bucket(ts, [30, 60, 90, 120, 180],
                                      ['0-30', '30-60', '60-90', '90-120', '120-180', '180+']),
                                      order=['0-30', '30-60', '60-90', '90-120', '120-180', '180+'])
    S['time left in game (s)'] = slice_table(delta, tl, gidx, bucket(left, [5, 15, 30, 60, 120],
                                             ['<5', '5-15', '15-30', '30-60', '60-120', '120+']),
                                             order=['<5', '5-15', '15-30', '30-60', '60-120', '120+'])
    fr = ['0-20%', '20-40%', '40-60%', '60-80%', '80-100%']
    S['fraction of game elapsed'] = slice_table(delta, tl, gidx, bucket(frac, [0.2, 0.4, 0.6, 0.8], fr), order=fr)
    gl = ['<90s', '90-150s', '150-240s', '240s+']
    S['game length'] = slice_table(delta, tl, gidx, bucket(t_end, [90, 150, 240], gl), order=gl)
    S['map'] = slice_table(delta, tl, gidx, np.asarray([MAPS[m] for m in info['map'][gidx]], dtype=object),
                           order=list(MAPS))
    wc = np.asarray([WINCON[w] if w >= 0 else None for w in info['wincon'][gidx]], dtype=object)
    S['win condition'] = slice_table(delta, tl, gidx, wc, order=list(WINCON))
    mw = np.asarray([f'{MAPS[m]} / {WINCON[w]}' if w >= 0 else None
                     for m, w in zip(info['map'][gidx], info['wincon'][gidx])], dtype=object)
    S['map x win condition'] = slice_table(delta, tl, gidx, mw, order=[f'{m} / {w}' for m in MAPS for w in WINCON])
    cf = ['<0.1', '0.1-0.25', '0.25-0.4', '0.4+']
    S['teacher confidence |p - 0.5|'] = slice_table(delta, tl, gidx, bucket(conf, [0.1, 0.25, 0.4], cf), order=cf)
    pf = np.asarray([prev_family(k) for k in prev], dtype=object)
    S['previous event'] = sorted(slice_table(delta, tl, gidx, pf), key=lambda r: -r['states'])
    return dict(split=split, states=int(len(y)), games=int(len(L)), teacher=float(tl.mean()),
                delta=float(delta.mean()), slices=S)


def fmt(res):
    out = [f"== {res['split']}: {res['games']} games, {res['states']} states; teacher {res['teacher']:.2f} mn, "
           f"2b - teacher {res['delta']:+.2f} mn"]
    for name, rows in res['slices'].items():
        out.append(f'\n-- {name}')
        out.append(f"{'slice':<22}{'states':>7}{'games':>7}{'teacher':>9}{'delta':>8}{'95% CI':>18}{'gain share':>11}")
        for r in rows:
            sig = '*' if r['hi'] < 0 or r['lo'] > 0 else ' '
            out.append(f"{r['slice']:<22}{r['share']:>6.1%}{r['games']:>7}{r['teacher']:>9.1f}{r['delta']:>+8.2f}"
                       f"  [{r['lo']:>+6.2f},{r['hi']:>+6.2f}]{sig}{r['gain_share']:>10.0%}")
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default=os.path.join(HERE, 'cache_scale', 'n200000'))
    ap.add_argument('--tag', default='ne_n200000_step2')
    ap.add_argument('--arm', default='2b-ne')
    ap.add_argument('--splits', default=','.join(SPLITS))
    a = ap.parse_args()
    os.chdir(os.path.dirname(HERE))  # event_codec opens map_structure_info.json relative to the repo root
    res = [analyze(a.cache, a.tag, a.arm, s) for s in a.splits.split(',')]
    txt = '\n\n'.join(fmt(r) for r in res)
    print(txt)
    base = os.path.join(HERE, f'where_helps_{a.tag}_{a.arm}')
    open(base + '.txt', 'w').write(txt + '\n')
    json.dump(res, open(base + '.json', 'w'), indent=1)


if __name__ == '__main__':
    main()

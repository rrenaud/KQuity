#!/usr/bin/env python3
"""Finer per-player intent targets for a pooled cache such as cache_scale/queens.

  --set intents_sk   (build_intents.ACTIONS_SK, 23 actions): kill_speed_soldier and kill_speed_worker split from
                     kill_soldier and kill_worker by whether the victim had speed at the kill. Berry-carrying is not
                     distinguished.
  --set intents_skd  (ACTIONS_SKD, 26): also deaths by killer: die_by_soldier (index 15, a warrior without speed),
                     die_by_queen, die_by_speed_soldier, die_by_snail (eaten).
  --set intents_skdb (ACTIONS_SKDB, 27): also bump_assist for the bumper of a victim, from
                     <cache>/all/bump_assists.npz (build_bump_assists.py), at the kill's row. Checked against
                     intents_skd instead: every target that is not bump_assist, and the windows without its bit,
                     must match it exactly.
  --set intents_skdbs (ACTIONS_SKDBS, 28): bump_assist and snail_resist instead: the rider bumps an opposing queen or
                     warrior while riding and is not killed within 1 s.
  --set intents_skdbg (ACTIONS_SKDBG, 29): intents_skdbs plus gate_delay, from <cache>/all/gate_delays.npz: a drone
                     bumps an opposing player out of a gate they had started to use.
  --set intents_skdbr (ACTIONS_SKDBR, 28): also snail_repel, from <cache>/all/glances.npz: an opposing drone bumps
                     the snail rider within 1 s of the rider getting on. Checked against intents_skd the same way.

Walks every game of <cache>/all from its source packed-games file (meta.json sources, all/source.npy in
sources_order), aligns rows by timestamp like build_intents, and checks that mapping the two new classes back to
their parents reproduces all/intents/ exactly. Writes <cache>/all/<set>/{int_next,int_win,int_end}.npy.

usage: python state_seq/build_speed_kills.py [--cache state_seq/cache_scale/queens]
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO); sys.path.insert(0, HERE)
import packed_games  # noqa: E402
import build_intents as BI  # noqa: E402
from build_events import TS_TOL  # noqa: E402


def _chunk(args):
    path, wanted, deaths, assists, glances, mode, gdel = args
    wanted = set(int(x) for x in wanted)
    info = {k: v['maiden_info'] for k, v in json.load(open(os.path.join(REPO, 'map_structure_info.json'))).items()}
    out, used, rep, dl = {}, 0, [], []
    for g, e in packed_games.read_packed_games(path):
        if g in wanted:
            m, r, q = set(), [], []
            out[g] = BI.walk_intents(e, info, speed_kills=True, death_types=deaths, assists=assists.get(g), matched=m,
                                     glances=glances.get(g, []) if glances is not None else None, repels=r,
                                     glance_mode=mode, gate_delays=gdel.get(g, []) if gdel is not None else None, delays=q)
            used += len(m); rep += [(g,) + x for x in r]; dl += [(g,) + x for x in q]
    return out, used, rep, dl


def load_gate_delays(cache):
    """{game_id: [(cs, bumper, victim)] sorted} from build_bump_assists.py."""
    z = np.load(os.path.join(cache, 'all', 'gate_delays.npz'))
    o = np.lexsort((z['cs'], z['game_id']))
    out = {}
    for g, c, x, y in zip(*(z[k][o].tolist() for k in ('game_id', 'cs', 'bumper', 'victim'))):
        out.setdefault(g, []).append((c, x, y))
    return out


def load_glances(cache):
    """{game_id: [(cs, a, b)] sorted} from build_bump_assists.py."""
    z = np.load(os.path.join(cache, 'all', 'glances.npz'))
    o = np.lexsort((z['cs'], z['game_id']))
    out = {}
    for g, c, x, y in zip(*(z[k][o].tolist() for k in ('game_id', 'cs', 'a', 'b'))):
        out.setdefault(g, []).append((c, x, y))
    return out


def load_assists(cache):
    """{game_id: {(cs, op, killer, victim): assister}} from build_bump_assists.py."""
    z = np.load(os.path.join(cache, 'all', 'bump_assists.npz'))
    out = {}
    for g, c, o, k, v, s in zip(*(z[x].tolist() for x in ('game_id', 'cs', 'op', 'killer', 'victim', 'assister'))):
        out.setdefault(g, {})[(c, o, k, v)] = s
    return out, len(z['game_id'])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', default=os.path.join(HERE, 'cache_scale', 'queens'))
    ap.add_argument('--workers', type=int, default=min(os.cpu_count() or 1, 16))
    ap.add_argument('--set', default='intents_sk', choices=('intents_sk', 'intents_skd', 'intents_skdb', 'intents_skdbr',
                                                            'intents_skdbs', 'intents_skdbg'))
    a = ap.parse_args(argv)
    t0 = time.time()
    actions, parents = BI.ACTION_SETS[a.set]
    deaths = a.set in ('intents_skd', 'intents_skdb', 'intents_skdbr', 'intents_skdbs', 'intents_skdbg')
    bumps = a.set in ('intents_skdb', 'intents_skdbr', 'intents_skdbs', 'intents_skdbg')
    mode = 'resist' if a.set in ('intents_skdbs', 'intents_skdbg') else 'repel'
    gdel = load_gate_delays(a.cache) if a.set == 'intents_skdbg' else None
    assists, n_assists = load_assists(a.cache) if bumps else ({}, 0)
    glances = load_glances(a.cache) if a.set in ('intents_skdbr', 'intents_skdbs', 'intents_skdbg') else None
    meta = json.load(open(os.path.join(a.cache, 'meta.json')))
    d = os.path.join(a.cache, 'all')
    off = np.load(os.path.join(d, 'game_offsets.npy'))
    gid = np.load(os.path.join(d, 'game_ids.npy'), mmap_mode='r')[off[:-1]].astype(np.int64)
    ts = np.load(os.path.join(d, 'timestamps.npy'), mmap_mode='r')
    src = np.load(os.path.join(d, 'source.npy'))
    src_g = src if len(src) == len(gid) else src[off[:-1]]
    walked = {}
    jobs = []
    for si, name in enumerate(meta['sources_order']):
        ids = gid[src_g == si]
        jobs += [(meta['sources'][name], c, deaths, {int(g): assists[int(g)] for g in c if int(g) in assists},
                  None if glances is None else {int(g): glances[int(g)] for g in c if int(g) in glances}, mode,
                  None if gdel is None else {int(g): gdel[int(g)] for g in c if int(g) in gdel}) for c in np.array_split(ids, max(1, min(len(ids) // 500, 4 * a.workers))) if len(c)]
    used, repels, gdl = 0, [], []
    with Pool(a.workers) as pool:
        for r, u, rp, q in pool.imap_unordered(_chunk, jobs):
            walked.update(r); used += u; repels += rp; gdl += q
    if bumps:
        print(f'bump assists matched to a kill row: {used} of {n_assists} ({used / max(n_assists, 1):.2%})', flush=True)
    print(f'walked {len(walked)} of {len(gid)} games, {time.time() - t0:.0f}s', flush=True)
    n = int(off[-1])
    out = {'int_next': np.zeros((n, BI.N_PLAYERS), np.int8), 'int_win': np.zeros((n, BI.N_PLAYERS), np.uint32),
           'int_end': np.zeros(n, np.int8)}
    bad = []
    for i, g in enumerate(gid):
        r = walked.get(int(g)); s, e = off[i], off[i + 1]
        if r is None or len(r[0]) != e - s or np.abs(r[0] - np.asarray(ts[s:e], np.float64)).max() > TS_TOL:
            bad.append(int(g)); continue
        out['int_next'][s:e] = r[1]; out['int_win'][s:e] = r[2]; out['int_end'][s:e] = r[3]
    if bad:
        raise SystemExit(f'{len(bad)} games do not align with the cache, e.g. {bad[:5]}; nothing written')
    if bumps:   # everything but the new actions must be intents_skd exactly
        new = [actions.index(x) for x in ('bump_assist', 'snail_repel', 'snail_resist', 'gate_delay') if x in actions]
        B = new[0]
        old = np.load(os.path.join(d, 'intents_skd', 'int_next.npy'))
        keep = ~np.isin(out['int_next'], new)
        assert np.array_equal(out['int_next'][keep], old[keep]), 'targets other than the new actions differ from intents_skd'
        mask = np.uint32(sum(1 << b for b in new))
        assert np.array_equal(out['int_win'] & ~mask, np.load(os.path.join(d, 'intents_skd', 'int_win.npy'))), \
            'windows without the new actions differ from intents_skd'
        assert np.array_equal(out['int_end'], np.load(os.path.join(d, 'intents_skd', 'int_end.npy')))
        od = os.path.join(d, a.set)
        os.makedirs(od, exist_ok=True)
        for k, v in out.items():
            np.save(os.path.join(od, k + '.npy'), v)
        info = dict(actions=actions, states=n, seconds=round(time.time() - t0, 1), assists=n_assists, assists_matched=used,
                    window=json.load(open(os.path.join(d, 'bump_assists.json')))['window'])
        if glances is not None:
            nm = ('rider', 'opponent') if mode == 'resist' else ('drone', 'rider')
            R = np.array(repels, dtype=[('game_id', np.int64), ('cs', np.int32), (nm[0], np.int8), (nm[1], np.int8)])
            stem = 'snail_resists' if mode == 'resist' else 'snail_repels'
            np.savez(os.path.join(od, stem + '.npz'), **{k: R[k] for k in R.dtype.names})
            info[stem] = len(R)
            if mode == 'resist':
                info['resists_vs_queen'] = int((R['opponent'] <= 2).sum())
        if gdel is not None:
            D = np.array(gdl, dtype=[('game_id', np.int64), ('cs', np.int32), ('bumper', np.int8), ('victim', np.int8)])
            np.savez(os.path.join(od, 'gate_delays.npz'), **{k: D[k] for k in D.dtype.names})
            info['gate_delays_raw'] = int(sum(len(v) for v in gdel.values())); info['gate_delays'] = len(D)
        for r, sl in (('queen', [0, 5]), ('worker', [1, 2, 3, 4, 6, 7, 8, 9])):
            x = out['int_next'][:, sl]
            for b in new:
                info[f'{r}_next_{actions[b]}'] = float((x == b).mean())
                info[f'{r}_window_{actions[b]}'] = float(((out['int_win'][:, sl] >> b) & 1).mean())
            info[f'{r}_next_changed'] = float((x != old[:, sl]).mean())
        json.dump(info, open(os.path.join(od, 'meta.json'), 'w'), indent=1)
        print(json.dumps(info, indent=1))
        return
    # the new classes must collapse back to the existing targets exactly
    old = np.load(os.path.join(d, 'intents', 'int_next.npy'), mmap_mode='r')
    back = out['int_next'].copy()
    for k, parent in parents.items():
        back[back == k] = parent
    assert np.array_equal(back, old), 'speed-kill targets do not collapse to all/intents/int_next'
    oldw = np.load(os.path.join(d, 'intents', 'int_win.npy'), mmap_mode='r')
    bw = out['int_win'] & ((1 << BI.K) - 1)
    for k, parent in parents.items():
        bw |= ((out['int_win'] >> k) & 1) << parent
    assert np.array_equal(bw, oldw), 'speed-kill windows do not collapse to all/intents/int_win'
    assert np.array_equal(out['int_end'], np.load(os.path.join(d, 'intents', 'int_end.npy')))
    od = os.path.join(d, a.set)
    os.makedirs(od, exist_ok=True)
    for k, v in out.items():
        np.save(os.path.join(od, k + '.npy'), v)
    q = out['int_next'][:, [0, 5]].ravel()
    f = np.bincount(q, minlength=len(actions)) / q.size
    kills = {x: float(f[actions.index(x)]) for x in actions[12:]}
    info = dict(actions=actions, states=n, seconds=round(time.time() - t0, 1), queen_next_share=kills,
                speed_share_of_soldier_kills=kills['kill_speed_soldier'] / (kills['kill_soldier'] + kills['kill_speed_soldier']),
                speed_share_of_worker_kills=kills['kill_speed_worker'] / (kills['kill_worker'] + kills['kill_speed_worker']))
    json.dump(info, open(os.path.join(od, 'meta.json'), 'w'), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == '__main__':
    main()

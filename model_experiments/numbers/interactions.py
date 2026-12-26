#!/usr/bin/env python3
"""Which modelling decisions matter more on one map than another?  runs_maps/ + runs_ratio/ -> interactions.json

For decision a and map m: effect(a, m) = mean per-game log-loss cost (mn) of undoing the decision, on that map's games.
Deviation = effect(a, m) minus the plain average of the four maps' effects.
Intervals: cabinet-day bootstrap (one resample shared by all maps and decisions) plus a t interval over seeds.
Found on tournament games: Benjamini-Hochberg at 5% over all decisions x maps.  Confirmed: the 95% interval on the
non-tournament competitive games excludes zero with the same sign."""
import json, sys
import numpy as np, pandas as pd, scipy.stats as st
from pathlib import Path
from analyze import clusters, TQ, HERE
MAPS = ['day', 'night', 'dusk', 'twilight']; POP = ('tourn', 'wide')
# decision: (label, kind, arm, sign, run dir) - effect = sign * (arm - ref), so + = the decision helps
F = lambda k, l: (l, 'feature', 'loo_' + k, 1, 'runs_maps')
DEC = dict(berries_all=F('berries_all', 'All berry counts'), berries_adj=F('berries_adj', 'Berry difficulty'), berries_raw=F('berries_raw', 'Raw berry count'), eggs=F('eggs', 'Queen lives'),
    workers_all=F('workers_all', 'Workers'), military=F('military', 'Military: wings and speed'), speed_all=F('speed_all', 'Speed on workers'), wings_all=F('wings_all', 'Wings on workers'),
    carrying_berry=F('carrying_berry', 'Who carries a berry'), gates=F('gates', 'Gate control'), snail_pos=F('snail_pos', 'Snail position'), snail_vel=F('snail_vel', 'Snail velocity'),
    hist_all=F('hist_all', 'Recent history'), map=F('map', 'Which map'), feat52=('Berry difficulty + history', 'decision', 'feat52', 1, 'runs_maps'), catboost=('CatBoost, not LightGBM', 'decision', 'catboost', -1, 'runs_maps'),
    unfiltered=('Quality filter', 'decision', 'unfiltered', 1, 'runs_maps'), skill=('TrueSkill', 'decision', 'skill', -1, 'runs_maps'), nosym=('Symmetry augmentation', 'decision', 'nosym', 1, 'runs_ratio'), n1=('Last doubling of games', 'decision', 'n1', 1, 'runs_ratio'))
QUICK = '--quick' in sys.argv      # the original runs/: same arms, all states, but only 8,069 non-tournament games
if QUICK: DEC = {a: (*v[:4], 'runs') for a, v in DEC.items()}
def load(d, a, s, k):
    if QUICK and k == 'wide': return 1e3 * np.load(HERE / d / f'{a}_s{s}.npz')['competitive'].astype(float)[KEEP]
    return 1e3 * np.load(HERE / d / f'{a}_s{s}.npz')[k].astype(float)
def seeds(d, a): return {int(p.stem.rsplit('_s', 1)[1]) for p in (HERE / d).glob(f'{a}_s*.json')}
def main():
    M = pd.read_parquet(TQ / 'games_feat.parquet', columns=['game_id', 'map_name', 'win_condition']).set_index('game_id'); out = {k: {} for k in POP}; info = {}
    for k in POP:
        ids, cl = clusters('competitive' if QUICK and k == 'wide' else k)
        if QUICK and k == 'wide': global KEEP; KEEP = ~np.isin(ids, clusters('tourn')[0]); ids, cl = ids[KEEP], np.unique(cl[KEEP], return_inverse=True)[1]
        q = M.reindex(ids); mp = q.map_name.str.replace('map_', '').to_numpy(); n = cl.max() + 1
        info[k] = {m: dict(n=int((mp == m).sum()), econ=float((q.win_condition == 'economic')[mp == m].mean()), snail=float((q.win_condition == 'snail')[mp == m].mean())) for m in MAPS}
        N = np.stack([np.bincount(cl, mp == m, n) for m in MAPS]); ix = np.random.default_rng(0).integers(0, n, (4000, n)); NB = N[:, ix].sum(2)
        for a, (lab, kind, arm, sg, d) in DEC.items():
            ss = sorted(seeds(d, arm) & seeds(d, 'ref'))
            if len(ss) < 2: print('skip', a, k, len(ss)); continue
            D = np.array([sg * (load(d, arm, s, k) - load(d, 'ref', s, k)) for s in ss]); E = np.array([[x[mp == m].mean() for m in MAPS] for x in D])
            S = np.stack([np.bincount(cl, D.mean(0) * (mp == m), n) for m in MAPS]); B = S[:, ix].sum(2) / NB; t = st.t.ppf(.975, len(ss) - 1) / len(ss) ** .5
            dev = lambda v, ax: v - v.mean(ax, keepdims=True); C = dev(np.eye(4), 0)
            # small-seed t intervals on 3 seeds are erratic per cell, so pool the seed variance over the four maps (df 4x)
            tp = st.t.ppf(.975, 4 * (len(ss) - 1)) / len(ss) ** .5; sE = E.var(0, ddof=1).mean() ** .5; sD = dev(E, 1).var(0, ddof=1).mean() ** .5
            e, dv = E.mean(0), dev(E.mean(0), 0); se, sdv = B.std(1), dev(B, 0).std(1); he, hd = np.hypot(1.96 * se, tp * sE), np.hypot(1.96 * sdv, tp * sD)
            out[k][a] = dict(seeds=len(ss), mean=float(e.mean()), effect=e.tolist(), effect_h=he.tolist(), dev=dv.tolist(), dev_h=hd.tolist(), z=(1.96 * dv / hd).tolist())
    cells = [(a, i) for a in out['tourn'] if a in out['wide'] for i in range(4)]; p = np.array([2 * st.norm.sf(abs(out['tourn'][a]['z'][i])) for a, i in cells])
    o = np.argsort(p); ok = p[o] <= .05 * np.arange(1, len(p) + 1) / len(p); found = set(o[:ok.nonzero()[0].max() + 1].tolist()) if ok.any() else set(); rows = []
    for j, (a, i) in enumerate(cells):
        x, y = out['tourn'][a], out['wide'][a]; same = x['dev'][i] * y['dev'][i] > 0 and abs(y['dev'][i]) > y['dev_h'][i]
        rows.append(dict(a=a, map=MAPS[i], found=j in found, confirmed=bool(j in found and same), dev=x['dev'][i], dev_h=x['dev_h'][i], wdev=y['dev'][i], wdev_h=y['dev_h'][i], eff=x['effect'][i], weff=y['effect'][i], avg=x['mean'], wavg=y['mean']))
    rows.sort(key=lambda r: -abs(r['dev'])); X = np.array([[r['dev'], r['wdev']] for r in rows])
    print(len(cells), 'cells; found', len(found), 'confirmed', sum(r['confirmed'] for r in rows), 'corr', np.corrcoef(X.T)[0, 1].round(3)); print(json.dumps(info))
    for r in rows:
        if r['found'] or abs(r['wdev']) > r['wdev_h']: print(f"{DEC[r['a']][0]:28s}{r['map']:9s} tourn {r['eff']:6.1f} vs {r['avg']:5.1f} = {r['dev']:+6.2f}±{r['dev_h']:.2f} | other {r['weff']:6.1f} vs {r['wavg']:5.1f} = {r['wdev']:+6.2f}±{r['wdev_h']:.2f} {'FOUND' if r['found'] else ''} {'CONFIRMED' if r['confirmed'] else ''}")
    json.dump(dict(maps=MAPS, info=info, dec={a: DEC[a][:2] for a in DEC}, pops=out, rows=rows), open(HERE / ('interactions_quick.json' if QUICK else 'interactions.json'), 'w'), indent=1)
if __name__ == '__main__': main()

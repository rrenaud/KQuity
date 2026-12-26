#!/usr/bin/env python3
"""Summarize runs/ into summary.json and tables on stdout.

Delta = arm - ref on the same games and seed, mean over seeds, in milli-nats of per-game log loss (negative = better).
95% interval: 1.96 x cabinet-day bootstrap SE of the seed-mean delta, combined in quadrature with a t interval over seeds.
"""
import glob, json
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; C = HERE / 'cache'; EV = ('tourn', 'competitive', 'casual')
TQ = HERE.parents[2] / 'KQuity-tq/temporal_quality/cache'
RATINGS = Path.home() / 'scratch/kquity-skill/player_ratings/pregame_ratings_prod_all.parquet'
R, Z = {}, {}
for f in glob.glob(str(HERE / 'runs/*.json')):
    r = json.load(open(f)); k = (r['arm'], r['seed']); R[k] = r; z = np.load(f[:-5] + '.npz'); Z[k] = {n: 1e3 * z[n].astype(float) for n in z.files}
arms = sorted({a for a, _ in R}); seeds = lambda a: sorted(s for b, s in R if b == a)
df = pd.read_parquet(TQ / 'games_feat.parquet', columns=['game_id', 'cabinet_id', 'day']).set_index('game_id')
rt = pd.read_parquet(RATINGS).set_index('game_id'); rt['known'] = 10 - rt[[c for c in rt if c.endswith('_anon')]].sum(axis=1)
G = {}
for k in EV:
    ids = np.load(C / f'eval_{k}_games.npz'); i, cnt = ids['ids'], ids['cnt']; d = df.reindex(i)
    cl = pd.factorize(d.cabinet_id.astype(str) + '_' + d.day.astype(str))[0]
    S = rt.reindex(i); G[k] = dict(ids=i, cnt=cnt, cl=cl, logit=S.skill_logit_blue.to_numpy(float), known=S.known.to_numpy(float), won=S.blue_won.to_numpy(float))
TQ95 = {1: 0., 2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57, 7: 2.45, 8: 2.36}  # t quantiles for the seed part
def boot_se(d, cl, B=1000):
    _, c = np.unique(cl, return_inverse=True); n = c.max() + 1; s = np.bincount(c, d, n); m = np.bincount(c, minlength=n)
    ix = np.random.default_rng(0).integers(0, n, (B, n)); return float((s[ix].sum(1) / m[ix].sum(1)).std())
def delta(a, b='ref', k='tourn', suf='', sufb='', mask=None):
    ss = [s for s in seeds(a) if (b, s) in R]
    D = np.array([Z[a, s][k + suf] - Z[b, s][k + sufb] for s in ss]); cl = G[k]['cl']
    if mask is not None: D = D[:, mask]; cl = cl[mask]
    m = D.mean(1); sg = boot_se(D.mean(0), cl); ssd = m.std(ddof=1) if len(m) > 1 else 0.
    return dict(d=float(m.mean()), h=float(np.hypot(1.96 * sg, TQ95.get(len(m), 2.) * ssd / np.sqrt(len(m)))), se_games=sg, seed_sd=float(ssd), seeds=m.round(3).tolist(), n=int(D.shape[1]))
if __name__ == '__main__':
    out = dict(ref={k: dict(game=float(np.mean([Z['ref', s][k].mean() for s in seeds('ref')])), state=float(np.mean([R['ref', s]['eval'][k]['state_mn'] for s in seeds('ref')])),
        acc=float(np.mean([R['ref', s]['eval'][k]['acc'] for s in seeds('ref')])), games=len(G[k]['ids']), states=int(G[k]['cnt'].sum())) for k in EV}, arms={})
    print('ref', json.dumps(out['ref']))
    for a in arms:
        if a == 'ref': continue
        o = {k: delta(a, k=k) for k in EV}
        for k in EV: o[k]['state'] = float(np.mean([R[a, s]['eval'][k]['state_mn'] - R['ref', s]['eval'][k]['state_mn'] for s in seeds(a)])); o[k]['acc'] = float(np.mean([R[a, s]['eval'][k]['acc'] - R['ref', s]['eval'][k]['acc'] for s in seeds(a)]))
        o['abs'] = {k: float(np.mean([Z[a, s][k].mean() for s in seeds(a)])) for k in EV}; o['trees'] = [R[a, s]['trees'] for s in seeds(a)]; o['fit_s'] = [R[a, s]['fit_seconds'] for s in seeds(a)]
        o['n_games'] = R[a, seeds(a)[0]]['n_games']; out['arms'][a] = o
        print(f"{a:22s} S{len(seeds(a))} " + ' | '.join(f"{k[:5]} {o[k]['d']:+7.2f} ±{o[k]['h']:.2f} (sd {o[k]['seed_sd']:.2f}, st {o[k]['state']:+.2f}, acc {100*o[k]['acc']:+.2f})" for k in EV))
    L = {}
    for i in range(0, 8):
        a = 'ref' if i == 0 else f'n{i}'; b = 'nosym' if i == 0 else f'n{i}_nosym'
        if (a, 0) in R and (b, 0) in R:
            L[i] = dict(n=R[a, 0]['n_games'], **{k: dict(sym=float(np.mean([Z[a, s][k].mean() for s in seeds(a)])), nosym=float(np.mean([Z[b, s][k].mean() for s in seeds(b)])), gain=delta(a, b, k)) for k in EV})
            if i and ((f'n{i-1}' if i > 1 else 'ref'), 0) in R:
                for k in EV: L[i][k]['next_doubling'] = delta(f'n{i-1}' if i > 1 else 'ref', a, k)
            print('ladder', L[i]['n'], *(f"{k}: {L[i][k]['sym']:.2f} symgain {L[i][k]['gain']['d']:+.2f}±{L[i][k]['gain']['h']:.2f} next2x {L[i][k].get('next_doubling',{}).get('d',np.nan):+.2f}±{L[i][k].get('next_doubling',{}).get('h',np.nan):.2f}" for k in EV))
    out['ladder'] = L
    out['pairs'] = {}
    for name, a, b, sa, sb in (('tta_ref', 'ref', 'ref', '_tta', ''), ('tta_nosym', 'nosym', 'nosym', '_tta', ''), ('nosymtta_vs_ref', 'nosym', 'ref', '_tta', ''),
                               ('skill_hidden', 'skill', 'ref', '_hidden', ''), ('berry_no_hist', 'loo_hist_all', 'feat52', '', ''), ('keep_all_games_half_vs_states', 'n1', 'keep0.05', '', ''), ('new_vs_random_half', 'new_half', 'n1', '', ''), ('old_vs_random_half', 'old_half', 'n1', '', '')):
        if (a, 0) in R and (b, 0) in R:
            out['pairs'][name] = {k: delta(a, b, k, sa, sb) for k in EV}; print(name, *(f"{k} {v['d']:+.2f}±{v['h']:.2f}" for k, v in out['pairs'][name].items()))
    M = pd.read_parquet(TQ / 'games_feat.parquet', columns=['game_id', 'map_name', 'win_condition']).set_index('game_id').reindex(G['tourn']['ids'])
    mp = M.map_name.astype(str).str.lower().str.replace('map_', '').to_numpy(); out['maps'] = {}
    for x in ('day', 'night', 'dusk', 'twilight'):
        m = mp == x; out['maps'][x] = dict(games=int(m.sum()), berry_end=float((M.win_condition.to_numpy()[m] == 'economic').mean()), ref=float(np.mean([Z['ref', s]['tourn'][m].mean() for s in seeds('ref')])),
            **{a: delta(a, mask=m) for a in arms if a.startswith('loo_')})
        print('map', x, {k: (round(v['d'], 2) if isinstance(v, dict) else round(v, 3)) for k, v in out['maps'][x].items()})
    if ('skill', 0) in R:
        out['skill'] = {}
        for k in EV:
            g = G[k]; rated = np.isfinite(g['logit']); kn = np.where(rated, g['known'], 0)
            for nm, m in (('rated', rated), ('unrated', ~rated), ('known10', kn == 10), ('known5-9', (kn >= 5) & (kn < 10)), ('known1-4', (kn >= 1) & (kn < 5))):
                if m.sum() < 100: continue
                e = delta('skill', k=k, mask=m); e['ref'] = float(np.mean([Z['ref', s][k][m].mean() for s in seeds('ref')]))
                if nm != 'unrated': q = 1 / (1 + np.exp(-g['logit'][m])); w = g['won'][m]; e['pregame_only'] = float(-1e3 * np.where(w == 1, np.log(q), np.log1p(-q)).mean())
                out['skill'][f'{k}/{nm}'] = e; print('skill', k, nm, {x: (round(v, 2) if isinstance(v, float) else v) for x, v in e.items()})
    B = [0, 30, 60, 90, 120, 180, 300]; out['clock'] = {}
    for a in ('ref', 'skill', 'nosym', 'feat52'):
        if (a, 0) in R:
            for k in EV: out['clock'][f'{a}/{k}'] = (1e3 * np.mean([np.array(R[a, s]['eval'][k]['bucket_sum']) / np.array(R[a, s]['eval'][k]['bucket_n']) for s in seeds(a)], axis=0)).round(2).tolist()
    n = np.array(R['ref', 0]['eval']['tourn']['bucket_n']); out['clock_share'] = (n / n.sum()).round(3).tolist(); print('clock', B, out['clock'], out['clock_share'])
    out['noise'] = {}; one = {k: Z['ref', 0][k] for k in EV}
    out['noise']['abs_sd'] = {k: float(one[k].std()) for k in EV}
    for a in arms:
        if a != 'ref': out['noise'].setdefault('paired_sd', {})[a] = float((Z[a, 0]['tourn'] - one['tourn']).std())
    if ('ref', 1) in R: out['noise']['reseed_sd'] = float((Z['ref', 1]['tourn'] - one['tourn']).std()); out['noise']['ref_seed_means'] = {k: [float(Z['ref', s][k].mean()) for s in seeds('ref')] for k in EV}
    out['blend'] = {}
    for k in EV:
        y = np.load(C / f'eval_{k}_y.npy'); g = np.load(C / f'eval_{k}_g.npy'); _, inv, cnt = np.unique(g, return_inverse=True, return_counts=True)
        P = {(a, s): np.load(C / f'pred_runs_{a}_s{s}_{k}.npy').astype(float) for a in ('ref', 'catboost') for s in seeds(a)}
        gl = lambda p: 1e3 * (np.bincount(inv, -np.where(y == 1, np.log(p), np.log1p(-p))) / cnt); lo = lambda p: np.log(p / (1 - p)); av = lambda ks: 1 / (1 + np.exp(-np.mean([lo(P[q]) for q in ks], 0)))
        single = np.mean([gl(P['ref', s]) for s in seeds('ref')], 0)
        for nm, ks in (('lgb_seeds', [('ref', s) for s in (0, 1, 2) if ('ref', s) in P]), ('lgb+cat', [('ref', 0), ('catboost', 0)]), ('all', [q for q in P if q[1] < 3])):
            if all(q in P for q in ks) and len(ks) > 1: d = gl(av(ks)) - single; out['blend'][f'{nm}/{k}'] = dict(d=float(d.mean()), h=1.96 * boot_se(d, G[k]['cl']), models=len(ks)); print('blend', nm, k, out['blend'][f'{nm}/{k}'])
    print('noise', out['noise']); json.dump(out, open(HERE / 'summary.json', 'w'), indent=1)

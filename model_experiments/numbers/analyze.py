#!/usr/bin/env python3
"""Summarize runs/ into summary.json and tables on stdout.

Delta = arm - ref on the same games and seed, mean over seeds, in milli-nats of per-game log loss (negative = better).
95% interval: 1.96 x cabinet-day bootstrap SE of the seed-mean delta, combined in quadrature with a t interval over seeds.
"""
import scipy.stats as st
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
# ---- the learning curve: many reps on all fresh games (run.py --out runs_ratio --evals tourn,wide --lean --stride 3)
REP_EV = ('tourn', 'wide')
def clusters(k):
    ids = np.load(C / f'eval_{k}_games.npz')['ids']; d = df.reindex(ids); return ids, np.unique(d.cabinet_id.astype(str) + '_' + d.day.astype(str), return_inverse=True)[1]
def interval(D, cl):
    """D: rep x quantity x game. Means, and 95% half-width^2 matrices: games (cabinet-day bootstrap) and reps (t)."""
    m = D.mean(2); n = cl.max() + 1; cnt = np.bincount(cl, minlength=n); c = np.stack([np.bincount(cl, x, n) for x in D.mean(0)]); S = len(m)
    ix = np.random.default_rng(0).integers(0, n, (2000, n)); B = c[:, ix].sum(2) / cnt[ix].sum(1)
    return m.mean(0), 1.96 ** 2 * np.atleast_2d(np.cov(B)), st.t.ppf(.975, max(S - 1, 1)) ** 2 * np.atleast_2d(np.cov(m.T)) / S
def fieller(x, y, V):
    qa, qb, qc = y * y - V[1, 1], x * y - V[0, 1], x * x - V[0, 0]; d = qb * qb - qa * qc
    return (float((qb - d ** .5) / qa), float((qb + d ** .5) / qa)) if qa > 0 and d >= 0 else (float('nan'),) * 2
def ladder():
    P = {}
    for f in glob.glob(str(HERE / 'runs_ratio/*.npz')):
        a, s = Path(f).stem.rsplit('_s', 1)
        if Path(f[:-4] + '.json').exists(): z = np.load(f); P[a, int(s)] = {k: 1e3 * z[k] for k in REP_EV}
    nm = lambda i: 'ref' if i == 0 else f'n{i}'; ns = lambda i: 'nosym' if i == 0 else f'n{i}_nosym'; CL = {k: clusters(k)[1] for k in REP_EV}
    have = lambda *a: sorted(set.intersection(*({s for b, s in P if b == x} for x in a))); L, x128 = {}, {}
    for i in range(8):
        L[i] = dict(n=182447 >> i)
        for k in REP_EV:
            ss = have(nm(i), ns(i)); a, b = (np.array([P[x, s][k].mean() for s in ss]) for x in (nm(i), ns(i)))
            m, Vg, Vs = interval(np.array([[P[nm(i), s][k] - P[ns(i), s][k]] for s in ss]), CL[k])
            v = L[i][k] = dict(sym=float(a.mean()), nosym=float(b.mean()), sd_sym=float(a.std(ddof=1)), sd_nosym=float(b.std(ddof=1)), seeds=len(ss), gain=dict(d=float(m[0]), h=float((Vg + Vs)[0, 0] ** .5)))
            if i < 7:      # full recipe at N: drop symmetry vs drop half the games
                ss = have(nm(i), ns(i), nm(i + 1)); (x, y), Vg, Vs = interval(np.array([[P[ns(i), s][k] - P[nm(i), s][k], P[nm(i + 1), s][k] - P[nm(i), s][k]] for s in ss]), CL[k]); V = Vg + Vs
                lo, hi = fieller(x, y, V); g = fieller(x, y, Vg); v['sym_vs_double'] = dict(r=float(x / y), lo=lo, hi=hi, lo_g=g[0], hi_g=g[1], sym=float(x), sym_h=float(V[0, 0] ** .5), half=float(y), half_h=float(V[1, 1] ** .5), seeds=len(ss))
    for i in range(1, 8):
        for k in REP_EV: q = L[i - 1][k]['sym_vs_double']; L[i][k]['next_doubling'] = dict(d=-q['half'], h=q['half_h'])
    for k in REP_EV: ss = have('ref', 'n7'); m, Vg, Vs = interval(np.array([[P['n7', s][k] - P['ref', s][k]] for s in ss]), CL[k]); x128[k] = dict(d=float(m[0]), h=float((Vg + Vs)[0, 0] ** .5), seeds=len(ss))
    return L, x128, len(P)
def skill_wide():
    """TrueSkill on every fresh non-tournament competitive game (run.py --out runs_wideskill --evals wide --lean --only '^(ref|skill)$')."""
    ids, cl = clusters('wide'); q = rt.reindex(ids); rated = q.skill_logit_blue.notna().to_numpy(); kn = np.where(rated, q.known, 0); o = {}
    Zs = [[np.load(HERE / f'runs_wideskill/{a}_s{s}.npz')['wide'] * 1e3 for a in ('ref', 'skill')] for s in range(3)]
    for nm, m in (('all', kn >= 0), ('rated', rated), ('known10', kn == 10), ('known5-9', (kn >= 5) & (kn < 10)), ('known1-4', (kn >= 1) & (kn < 5)), ('unrated', ~rated)):
        if m.sum() < 30: o[nm] = dict(n=int(m.sum())); continue
        c = np.unique(cl[m], return_inverse=True)[1]; d, Vg, Vs = interval(np.array([[a[m] - b[m]] for a, b in Zs]), c)
        o[nm] = dict(n=int(m.sum()), d=float(d[0]), h=float((Vg + Vs)[0, 0] ** .5), ref=float(np.mean([a[m].mean() for a, _ in Zs])))
        if nm != 'unrated' and nm != 'all': p = 1 / (1 + np.exp(-q.skill_logit_blue.to_numpy(float)[m])); w = q.blue_won.to_numpy(float)[m]; o[nm]['pregame_only'] = float(-1e3 * np.where(w == 1, np.log(p), np.log1p(-p)).mean())
    return o
if __name__ == '__main__':
    out = dict(ref={k: dict(game=float(np.mean([Z['ref', s][k].mean() for s in seeds('ref')])), state=float(np.mean([R['ref', s]['eval'][k]['state_mn'] for s in seeds('ref')])),
        acc=float(np.mean([R['ref', s]['eval'][k]['acc'] for s in seeds('ref')])), games=len(G[k]['ids']), states=int(G[k]['cnt'].sum())) for k in EV}, arms={})
    print('ref', json.dumps(out['ref']))
    for a in arms:
        if a == 'ref': continue
        o = {k: delta(a, k=k) for k in EV}
        for k in EV: o[k]['state'] = float(np.mean([R[a, s]['eval'][k]['state_mn'] - R['ref', s]['eval'][k]['state_mn'] for s in seeds(a)])); o[k]['acc'] = float(np.mean([R[a, s]['eval'][k]['acc'] - R['ref', s]['eval'][k]['acc'] for s in seeds(a)]))
        o['abs'] = {k: float(np.mean([Z[a, s][k].mean() for s in seeds(a)])) for k in EV}; o['trees'] = [R[a, s]['trees'] for s in seeds(a)]; o['fit_s'] = [R[a, s]['fit_seconds'] for s in seeds(a)]
        if a.startswith('only_'):   # gain over a coin flip, same interval recipe as delta()
            m = np.array([Z[a, s]['tourn'].mean() for s in seeds(a)]); sg = boot_se(np.mean([Z[a, s]['tourn'] for s in seeds(a)], axis=0), G['tourn']['cl'])
            o['alone'] = dict(d=float(1000 * np.log(2) - m.mean()), h=float(np.hypot(1.96 * sg, TQ95.get(len(m), 2.) * (m.std(ddof=1) if len(m) > 1 else 0) / np.sqrt(len(m)))), seeds=len(m))
        o['n_games'] = R[a, seeds(a)[0]]['n_games']; out['arms'][a] = o
        print(f"{a:22s} S{len(seeds(a))} " + ' | '.join(f"{k[:5]} {o[k]['d']:+7.2f} ±{o[k]['h']:.2f} (sd {o[k]['seed_sd']:.2f}, st {o[k]['state']:+.2f}, acc {100*o[k]['acc']:+.2f})" for k in EV))
    out['ladder'], out['x128'], out['ladder_reps'] = ladder(); W = out['skill_wide'] = skill_wide()
    for i, l in out['ladder'].items():
        for k in REP_EV: v = l[k]; q = v.get('sym_vs_double'); print('ladder', l['n'], k, f"S{v['seeds']} {v['sym']:.2f} sym {-v['gain']['d']:.2f}±{v['gain']['h']:.2f}", f"half {q['half']:.2f}±{q['half_h']:.2f} ratio {q['r']:.2f} [{q['lo']:.2f}, {q['hi']:.2f}] (games only [{q['lo_g']:.2f}, {q['hi_g']:.2f}]) S{q['seeds']}" if q else '')
    print('x128', out['x128']); print('skill_wide', json.dumps(W))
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
            keep = np.ones(len(rated), bool) if k == 'tourn' else ~np.isin(g['ids'], G['tourn']['ids'])       # a fifth of the competitive sample is tournament play
            for nm, m in (('rated', rated), ('unrated', ~rated), ('known10', kn == 10), ('known5-9', (kn >= 5) & (kn < 10)), ('known1-4', (kn >= 1) & (kn < 5))):
                m = m & keep
                if m.sum() < 100: continue
                e = delta('skill', k=k, mask=m); e['ref'] = float(np.mean([Z['ref', s][k][m].mean() for s in seeds('ref')]))
                if nm != 'unrated': q = 1 / (1 + np.exp(-g['logit'][m])); w = g['won'][m]; e['pregame_only'] = float(-1e3 * np.where(w == 1, np.log(q), np.log1p(-q)).mean())
                out['skill'][f'{k}/{nm}'] = e; print('skill', k, nm, {x: (round(v, 2) if isinstance(v, float) else v) for x, v in e.items()})
    B = [0, 30, 60, 90, 120, 180, 300]; out['clock'] = {}
    for a in ('ref', 'skill', 'nosym', 'feat52'):
        if (a, 0) in R:
            for k in EV: out['clock'][f'{a}/{k}'] = (1e3 * np.mean([np.array(R[a, s]['eval'][k]['bucket_sum']) / np.array(R[a, s]['eval'][k]['bucket_n']) for s in seeds(a)], axis=0)).round(2).tolist()
    n = np.array(R['ref', 0]['eval']['tourn']['bucket_n']); out['clock_share'] = (n / n.sum()).round(3).tolist(); print('clock', B, out['clock'], out['clock_share'])
    # TrueSkill's worth by game clock, per state, with intervals (skill predictions saved by: run.py --out runs_clock --only '^skill$')
    fs = [s for s in range(3) if (C / f'pred_runs_clock_skill_s{s}_tourn.npy').exists()]
    if fs:
        y, g_, t_ = [np.load(C / f'eval_tourn_{c}.npy') for c in 'ygt']; ids, inv = np.unique(g_, return_inverse=True); assert (ids == G['tourn']['ids']).all()
        cl = G['tourn']['cl'][inv]; nc = cl.max() + 1; end = np.zeros(len(ids)); np.maximum.at(end, inv, t_)      # the last state is the end of the game
        def ll(f): p = np.clip(np.load(C / f).astype(float), 1e-7, 1 - 1e-7); return -1e3 * np.where(y == 1, np.log(p), np.log1p(-p))
        pr = [(ll(f'pred_runs_ref_s{s}_tourn.npy'), ll(f'pred_runs_clock_skill_s{s}_tourn.npy')) for s in fs]
        def worth(b, nb):
            key = b * nc + cl; cnt = np.bincount(key, minlength=nb * nc).reshape(nb, nc); W = np.array([np.bincount(key, r_ - s_, nb * nc).reshape(nb, nc) for r_, s_ in pr])
            m = W.sum(2) / cnt.sum(1); ix = np.random.default_rng(0).integers(0, nc, (1000, nc)); mw = W.mean(0)
            se = (mw[:, ix].sum(2) / cnt[:, ix].sum(2)).std(1); h = np.hypot(1.96 * se, TQ95[len(fs)] * m.std(0, ddof=1) / len(fs) ** .5)
            return dict(d=m.mean(0).tolist(), h=h.tolist(), seeds=len(fs), share=(cnt.sum(1) / cnt.sum()).tolist(), ref=np.mean([np.bincount(b, r_, nb) for r_, _ in pr], 0).__truediv__(cnt.sum(1)).tolist())
        out['clock_worth'] = worth(np.digitize(t_, B) - 1, 7)
        out['left_worth'] = worth(np.minimum((10 * t_ / end[inv]).astype(int), 9), 10)       # tenths of the game played: 0 = 100-90% left
        for q in ('clock_worth', 'left_worth'): print(q, *(f"{r_:.0f}: {d_:.1f}±{h_:.1f}" for r_, d_, h_ in zip(out[q]['ref'], out[q]['d'], out[q]['h'])))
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
    # kept so build_page.py builds without runs/ (only on the machine that ran them)
    out['n_runs'] = len(R); out['ref_fit_s_median'] = float(np.median([r['fit_seconds'] for (a, _), r in R.items() if a == 'ref']))
    print('noise', out['noise']); json.dump(out, open(HERE / 'summary.json', 'w'), indent=1)

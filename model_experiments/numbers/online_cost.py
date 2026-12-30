#!/usr/bin/env python3
"""What it cost to make the GRU's player, team and session inputs causal (state_seq commit 1c41f97), in the page's units.

Same fold-0 test games (game_id % 5 == 0) for every arm. Per-game mn, new minus old, so positive = worse. The intervals
are a cabinet-day bootstrap and leave out training-seed noise unless an arm pair has several seeds.

usage: python online_cost.py <~/KQuity/state_seq> > online_cost.json      (prediction files live on Beast)
"""
import glob, json, re, sys
import numpy as np
S = sys.argv[1]; C, R = f'{S}/cache_scale/queens/all', f'{S}/runs/mem_pre_queens'; T95 = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78}
ARMS = dict(batch='@seat@pre-statsid+tdelta@rates-attn', strict='@seat@pre-statsid+tdeltas@rates-attn@strict', strict_oridge='@seat@pre-oridge+tdeltas@rates-attn@strict',
            online='@seat@pre-oridge@rates-attn@online', batch_noteam='@seat@pre-statsid@rates-attn', online_noteam='@seat@pre-oridge_noteam@rates-attn@online', memory='@seat')
PAIRS = dict(causal=('online', 'strict'), holdout=('strict', 'batch'), both=('online', 'batch'), ridge_part=('strict_oridge', 'strict'), team_part=('online', 'strict_oridge'), both_noteam=('online_noteam', 'batch_noteam'), team_online=('online', 'online_noteam'), online_vs_memory=('online', 'memory'))
z = np.load(f'{S}/runs/catboost_pregame/preds_f0.npz'); rows, y = z['rows'], z['y'].astype(np.float64)
off = np.load(f'{C}/game_offsets.npy'); gid_g = np.load(f'{C}/pregame_logits_f0.npz')['gid']; g = np.searchsorted(off, rows, 'right') - 1
ug, inv = np.unique(g, return_inverse=True); n = np.bincount(inv); tour = np.load(f'{C}/team.npz')['tournament'][ug] >= 0; st = tour[inv]
G = np.load(f'{S}/cache_scale/sessions/games.npz'); o = np.argsort(G['game_id']); r = o[np.searchsorted(G['game_id'][o], gid_g[ug])]; assert (G['game_id'][r] == gid_g[ug]).all()
cl = np.unique(np.c_[G['cabinet'][r], (G['start'][r] - 36000) // 86400], axis=0, return_inverse=True)[1].ravel(); nc = cl.max() + 1
def load(p):
    q = np.load(p); assert (q['rows'] == rows).all(); l = q['logit'].astype(np.float64); return np.bincount(inv, 1e3 * (np.logaddexp(0, l) - y * l))   # per-game sums
L = {k: {int(re.search(r'_s(\d+)\.npz', p)[1]): load(p) for p in sorted(glob.glob(f'{R}/ne+in+end{a}_f0_s*.npz'))} for k, a in ARMS.items()}
W = np.random.default_rng(0).multinomial(nc, np.full(nc, 1 / nc), 2000).astype(np.float64)
def diff(a, b, m):
    ss = sorted(L[a].keys() & L[b].keys()); D = np.array([L[a][s] - L[b][s] for s in ss]); d = D.mean(0) / n
    bs = (W @ np.bincount(cl[m], d[m], nc)) / (W @ np.bincount(cl[m], minlength=nc)); s = (D / n)[:, m].mean(1); k = len(ss)
    hs = float(T95[k] * s.std(ddof=1) / k ** .5) if k > 1 else None
    return dict(d=float(s.mean()), h=float(np.hypot(1.96 * bs.std(), hs or 0)), h_games=float(1.96 * bs.std()), seeds=ss, by_seed=s.round(2).tolist(), n=int(m.sum()), state=float(D.mean(0)[m].sum() / n[m].sum()))
sub = dict(all=tour | True, tourn=tour, other=~tour)
json.dump(dict(commit='1c41f97', fold=0, arms={k: {s: {sd: float((v / n)[m].mean()) for sd, v in q.items()} for s, m in sub.items()} for k, q in L.items()},
               pairs={k: {s: diff(a, b, m) for s, m in sub.items()} for k, (a, b) in PAIRS.items()}), sys.stdout, indent=1)

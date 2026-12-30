#!/usr/bin/env python3
"""The session-memory GRU on a causal split (time_split/): trained on games before 2026-01-16, scored on later ones.

Same idea as new_gru.py, without its two leaks (training on other games from the test nights; player terms fitted on
later games). Per-game mn, seeds paired; 95% intervals combine a cabinet-day bootstrap with a t interval over seeds.

usage: python new_gru_causal.py <~/KQuity-causal/state_seq> > new_gru_causal.json      (prediction files live on Beast)
"""
import glob, json, os, sys
import numpy as np
S = sys.argv[1]; sys.path.insert(0, S); import time_split as TS
C, R = f'{S}/cache_scale/queens/all', f'{S}/runs'; T95 = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78}
off = np.load(f'{C}/game_offsets.npy'); y_all = np.load(f'{C}/labels.npy', mmap_mode='r'); P = np.load(f'{C}/pregame_logits_f0.npz'); gid_g = P['gid']
ARMS = dict(gru='', mem='@seat', gru_ts='@pre-strength', mem_ts='@seat@pre-strength', mem_stats='@seat@pre-stats', mem_id='@seat@pre-statsid', mem_attn='@seat@rates-attn', new='@seat@pre-statsid@rates-attn')
seeds = [s for s in range(5) if all(os.path.exists(f'{R}/causal/ne+in+end{a}_f0_s{s}.npz') for a in ARMS.values()) and os.path.exists(f'{R}/catboost_pregame_causal_s{s}/preds_f0.npz')]
rows = np.sort(np.load(f'{R}/causal/ne+in+end_f0_s{seeds[0]}.npz')['rows']); y = np.asarray(y_all[rows]).astype(np.float64); g = np.searchsorted(off, rows, 'right') - 1
ug, inv = np.unique(g, return_inverse=True); n = np.bincount(inv); gid = gid_g[ug]; assert (TS.start(gid) >= TS.CUT).all()
tour = np.load(f'{C}/team.npz')['tournament'][ug] >= 0; G = np.load(f'{S}/cache_scale/sessions/games.npz'); o = np.argsort(G['game_id']); r = o[np.searchsorted(G['game_id'][o], gid)]
cl = np.unique(np.c_[G['cabinet'][r], (G['start'][r] - 36000) // 86400], axis=0, return_inverse=True)[1].ravel(); nc = cl.max() + 1


def per_game(rw, l):
    k = np.argsort(rw); assert (rw[k] == rows).all(); l = l[k].astype(np.float64); return np.bincount(inv, 1e3 * (np.logaddexp(0, l) - y * l)) / n


def cat(col, s):
    z = np.load(f'{R}/catboost_pregame_causal_s{s}/preds_f0.npz'); p = np.clip(z[col].astype(np.float64), 1e-7, 1 - 1e-7); return per_game(z['rows'], np.log(p / (1 - p)))


def gru(a, s):
    z = np.load(f'{R}/causal/ne+in+end{a}_f0_s{s}.npz'); return per_game(z['rows'], z['logit'])


L = {k: np.array([gru(a, s) for s in seeds]) for k, a in ARMS.items()}; L['cb60'] = np.array([cat('cb60', s) for s in seeds]); L['cb60_pre'] = np.array([cat('cb60Ppre', s) for s in seeds])
PAIRS = dict(ridge=('mem_id', 'mem'), ridge_id_only=('mem_id', 'mem_stats'), trueskill_stats=('mem_ts', 'mem'), ridge_vs_trueskill=('mem_id', 'mem_ts'), attention=('new', 'mem_id'), players=('new', 'mem'),
             memory=('mem', 'gru'), new_vs_cb60=('new', 'cb60'), new_vs_cb60_pre=('new', 'cb60_pre'), gru_vs_cb60=('gru', 'cb60'), stats=('mem_stats', 'mem'), strength_no_memory=('gru_ts', 'gru'),
             memory_given_strength=('mem_ts', 'gru_ts'), attention_alone=('mem_attn', 'mem'), ridge_given_attention=('new', 'mem_attn'))
W = np.random.default_rng(0).multinomial(nc, np.full(nc, 1 / nc), 2000).astype(np.float64)


def diff(D, m):
    d = D.mean(0); b = (W @ np.bincount(cl[m], d[m], nc)) / (W @ np.bincount(cl[m], minlength=nc)); s = D[:, m].mean(1); S_ = len(s)
    return dict(d=float(s.mean()), h=float(np.hypot(1.96 * b.std(), T95[S_] * s.std(ddof=1) / S_ ** .5 if S_ > 1 else 0)), h_games=float(1.96 * b.std()), seeds=s.round(2).tolist(), n=int(m.sum()))


ll = lambda m, j: float(1e3 * (np.logaddexp(0, P['logit'][ug, j]) - y[np.r_[0, np.cumsum(n)[:-1]]] * P['logit'][ug, j])[m].mean())
sub = dict(all=tour | True, tourn=tour, other=~tour)
json.dump(dict(split='train before 2026-01-16, test after', seeds=seeds, states=len(rows), clusters=int(nc), arms={k: {s: float(v[:, m].mean()) for s, m in sub.items()} for k, v in L.items()},
               pairs={k: {s: diff(L[a] - L[b], m) for s, m in sub.items()} for k, (a, b) in PAIRS.items()}, pregame_only={nm: {s: ll(m, j) for s, m in sub.items()} for j, nm in enumerate(P['names'].tolist())}), sys.stdout, indent=1)

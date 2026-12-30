#!/usr/bin/env python3
"""The session-memory GRU with ridge-fitted player strength, scored the way the numbers page scores everything.

Reads the held-out fold-0 predictions (game_id % 5 == 0) of state_seq/train_gru_fast.py (runs/mem_pre_queens) and of
CatBoost-60, and writes new_gru.json: per-game mn (events averaged within a game, then over games) and paired
differences with cabinet-day bootstrap 95% intervals, for all games and for tournament games.

usage: python new_gru.py <queen cache>/all <state_seq/runs> <sessions dir> > new_gru.json   (prediction files live on Beast)
"""
import glob, json, sys
import numpy as np
C, R, SD = sys.argv[1:4]; log = lambda *a: print(*a, file=sys.stderr, flush=True)
z = np.load(f'{R}/catboost_pregame/preds_f0.npz'); rows = z['rows']; y = z['y'].astype(np.float64)
off = np.load(f'{C}/game_offsets.npy'); gid_g = np.load(f'{C}/pregame_logits_f0.npz')['gid']; g = np.searchsorted(off, rows, 'right') - 1
assert (gid_g[np.unique(g)] % 5 == 0).all()
ug, inv = np.unique(g, return_inverse=True); n = np.bincount(inv); t = np.load(f'{C}/team.npz'); tour = t['tournament'][ug] >= 0
G = np.load(f'{SD}/games.npz'); o = np.argsort(G['game_id']); r = o[np.searchsorted(G['game_id'][o], gid_g[ug])]; assert (G['game_id'][r] == gid_g[ug]).all()
day = ((G['start'][r] - 36000) // 86400).astype(np.int64); cl = np.unique(np.c_[G['cabinet'][r], day], axis=0, return_inverse=True)[1].ravel(); nc = cl.max() + 1

def per_game(l):
    l = l.astype(np.float64)
    b = 1e3 * (np.logaddexp(0, l.astype(np.float64)) - y * l); return np.bincount(inv, b) / n, b.mean()

def arm(name):
    p = np.load(f'{R}/mem_pre_queens/ne+in+end{name}_f0_s0.npz'); assert (p['rows'] == rows).all(); return per_game(p['logit'])

def cb(name):   # these columns are probabilities, not logits
    p = z[name].astype(np.float64); assert 0 <= p.min() and p.max() <= 1, (p.min(), p.max()); p = np.clip(p, 1e-7, 1 - 1e-7); return per_game(np.log(p / (1 - p)))

L = dict(released=cb('released_catboost_nl90_cv'), cb60=cb('cb60'), cb60_pre=cb('cb60Ppre'), gru=arm(''), mem=arm('@seat'),
         mem_ts=arm('@seat@pre-strength'), gru_ts=arm('@pre-strength'), mem_stats=arm('@seat@pre-stats'), mem_id=arm('@seat@pre-statsid'), mem_attn=arm('@seat@rates-attn'), new=arm('@seat@pre-statsid@rates-attn'))
PAIRS = dict(ridge=('mem_id', 'mem'), ridge_id_only=('mem_id', 'mem_stats'), trueskill_stats=('mem_ts', 'mem'), ridge_vs_trueskill=('mem_id', 'mem_ts'), attention=('new', 'mem_id'), players=('new', 'mem'),
             memory=('mem', 'gru'), new_vs_cb60=('new', 'cb60'), new_vs_released=('new', 'released'), new_vs_cb60_pre=('new', 'cb60_pre'), gru_vs_cb60=('gru', 'cb60'),
             stats=('mem_stats', 'mem'), strength_no_memory=('gru_ts', 'gru'), memory_given_strength=('mem_ts', 'gru_ts'), attention_alone=('mem_attn', 'mem'), ridge_given_attention=('new', 'mem_attn'))
W = np.random.default_rng(0).multinomial(nc, np.full(nc, 1 / nc), 2000).astype(np.float32)   # cabinet-day bootstrap

def diff(d, m):
    a = np.bincount(cl[m], d[m], nc); c = np.bincount(cl[m], minlength=nc); b = (W @ a) / (W @ c)
    return dict(d=float(d[m].mean()), h=float(1.96 * b.std()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), n=int(m.sum()))

res = dict(fold=0, seeds=1, states=len(rows), clusters=int(nc), coin=1e3 * float(np.log(2)), arms={k: dict(state=float(s), all=float(v.mean()), tourn=float(v[tour].mean())) for k, (v, s) in L.items()},
           pairs={k: dict(all=diff(L[a][0] - L[b][0], tour | True), tourn=diff(L[a][0] - L[b][0], tour), other=diff(L[a][0] - L[b][0], ~tour), state=float(L[a][1] - L[b][1])) for k, (a, b) in PAIRS.items()})
json.dump(res, sys.stdout, indent=1)

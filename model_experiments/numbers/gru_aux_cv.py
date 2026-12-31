#!/usr/bin/env python3
"""What the GRU's auxiliary losses are worth: 5-fold CV of the online session-memory GRU, with and without them.

Arms (state_seq/aux_losses_cv.md): control = win probability only; aux1 = next_event:0.3+intent_next:1+game_end:0.3, both
with seat memory, stat attention and the online ridge pregame logit, 2 epochs, seeds 0 and 1. Every game is held out once
(game_id % 5). Per-game mn, seeds paired; 95% intervals combine a cabinet-day bootstrap with a t interval over seeds, as
new_gru_causal.py. d = aux1 - control (negative: the aux losses help).

usage: python gru_aux_cv.py <state_seq dir> > gru_aux_cv.json      (prediction files live on Beast)
"""
import json, sys
import numpy as np
S = sys.argv[1]; C = f'{S}/cache_scale/queens/all'; T95 = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78}; seeds = [0, 1]
NAME = '{m}@seat@pre-oridge@rates-attn@online@role_f{k}_s{s}.npz'
DIR = lambda k: f'{S}/runs/' + ('mem_aux_scale' if k == 0 else 'mem_aux_cv')
off = np.load(f'{C}/game_offsets.npy'); n_all = np.diff(off); y_all = np.load(f'{C}/labels.npy', mmap_mode='r')
gid = np.load(f'{C}/game_ids.npy', mmap_mode='r')[off[:-1]]; G_ = len(n_all)


def per_game(m, s):
    out = np.full(G_, np.nan)
    for k in range(5):
        z = np.load(f'{DIR(k)}/' + NAME.format(m=m, k=k, s=s)); r = z['rows']; l = z['logit'].astype(np.float64)
        g = np.searchsorted(off, r, 'right') - 1; assert (gid[g] % 5 == k).all()
        y = np.asarray(y_all[r], np.float64); out_k = np.bincount(g, 1e3 * (np.logaddexp(0, l) - y * l), G_) / n_all
        h = np.unique(g); out[h] = out_k[h]
    assert np.isfinite(out).all(); return out


L = {m: np.array([per_game(m, s) for s in seeds]) for m in ('control', 'aux1')}
tour = np.load(f'{C}/team.npz')['tournament'] >= 0
Gs = np.load(f'{S}/cache_scale/sessions/games.npz'); o = np.argsort(Gs['game_id']); r = o[np.searchsorted(Gs['game_id'][o], gid)]
assert (Gs['game_id'][r] == gid).all()
cl = np.unique(np.c_[Gs['cabinet'][r], (Gs['start'][r] - 36000) // 86400], axis=0, return_inverse=True)[1].ravel(); nc = cl.max() + 1
W = np.random.default_rng(0).multinomial(nc, np.full(nc, 1 / nc), 2000).astype(np.float64)


def diff(D, m):
    d = D.mean(0); b = (W @ np.bincount(cl[m], d[m], nc)) / (W @ np.bincount(cl[m], minlength=nc)); s = D[:, m].mean(1); S_ = len(s)
    return dict(d=float(s.mean()), h=float(np.hypot(1.96 * b.std(), T95[S_] * s.std(ddof=1) / S_ ** .5)), h_games=float(1.96 * b.std()), seeds=s.round(2).tolist(), n=int(m.sum()))


sub = dict(all=tour | True, tourn=tour, other=~tour)
json.dump(dict(split='5-fold CV, game_id % 5, online inputs', seeds=seeds, games=G_, clusters=int(nc),
               arms={k: {s: float(v[:, m].mean()) for s, m in sub.items()} for k, v in L.items()},
               pairs=dict(aux={s: diff(L['aux1'] - L['control'], m) for s, m in sub.items()})), sys.stdout, indent=1)

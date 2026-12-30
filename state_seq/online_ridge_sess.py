#!/usr/bin/env python3
"""Online ridge + cabinet-seat terms: who is standing at each station, learned from the games just played there.

online_ridge.py's Bayesian logistic filter (stats, per-player strengths, tournament team terms; same prepare(), same
fold-k holdout) with one more Gaussian term per cabinet and station (pid slot: blue queen, blue workers pids 4/6/8/10,
gold queen, gold workers pids 3/5/7/9), sign + for blue. It needs no login, so it covers anonymous seats.

The person at a station changes between matches, not during one. Before each game, a station's belief (mean u, variance
v) is mixed with a fresh prior N(0, s^2) by keep = rho + (1 - rho) * P(same match | gap), where gap is the time from the
end of the station's last visible game to this game's start (P from session_memory.KEEP_GAP / KEEP_P, tournament match
ids; keep = 0 past SESSION_GAP, 2 h). Moment-matched: u <- keep u, v <- keep v + (1 - keep) s^2 + keep (1 - keep) u^2.
rho is the chance the same person stays across a match change.

Holdout: fold-k games are predicted but change no state (the reset is applied to a copy for them). Only the queen cache's
games update the stations (85% of a cache game's previous cabinet games are in the cache).
Hyperparameters s_cq (queen stations), s_cw (worker stations), rho on the visible games' prequential loss, with the
other five fixed at online_ridge's chosen values for the fold (results_online_ridge_online_f<k>.json).

Writes <cache>/all/pregame_online_sess_f<k>.npz (logit (G, 2): oridge_sess, oridge as recomputed here),
results_online_ridge_sess_f<k>.{txt,json}.
usage: ~/envs/kquity/bin/python state_seq/online_ridge_sess.py [--fold 0]
"""
import argparse
import itertools
import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import online_ridge as OR  # noqa: E402
import player_strength as PS  # noqa: E402

SESS = os.path.join(HERE, 'cache_scale', 'sessions')
KEEP_GAP = (0, 82, 97, 112, 135, 165, 210, 270, 450, 1200, 7200)   # session_memory (not imported: it needs torch)
KEEP_P = (.99, .976, .899, .714, .364, .145, .089, .062, .054, .02, .005)
SESSION_GAP = 7200.0
SIGN = np.r_[OR.SIGN, OR.SIGN[:10]]
_S = {}


def prepare(fold):
    S = OR.prepare(fold)
    g = dict(np.load(os.path.join(SESS, 'games.npz')))
    o = np.argsort(g['game_id']); r = o[np.searchsorted(g['game_id'], S['gid'], sorter=o)]
    assert (g['game_id'][r] == S['gid']).all()
    cab = g['cabinet'][r]; uc, ci = np.unique(cab, return_inverse=True)
    base = S['nq'] + S['nw'] + S['nt'] + S['nn']
    S['idx'] = np.c_[S['idx'], base + ci[:, None] * 10 + np.arange(10)]
    S.update(nc=len(uc) * 10, start=g['start'][r], end=g['end'][r])
    return S


def run(S, s_q, s_w, tau, s_b, s_t, s_n, s_cq, s_cw, rho, keep=False):
    X, idx, y, era, hide = S['X'], S['idx'], S['y'], S['era'], S['hide']
    start, end = S['start'], S['end']
    G, F = X.shape
    n0 = S['nq'] + S['nw'] + S['nt'] + S['nn']
    cq = np.tile(OR.IS_Q, S['nc'] // 10)
    prior = np.r_[np.full(S['nq'], s_q ** 2), np.full(S['nw'], s_w ** 2), np.full(S['nt'], s_t ** 2),
                  np.full(S['nn'], s_n ** 2), np.where(cq, s_cq ** 2, s_cw ** 2)]
    n = len(prior)
    u, var, last = np.zeros(n), prior.copy(), np.full(n, np.nan)
    last_end = np.full(n, np.nan)
    b, C = np.zeros(F), np.eye(F) * s_b ** 2
    out_m, out_v = np.zeros(G), np.zeros(G)
    if keep:
        cu, cs = np.zeros((G, 10)), np.zeros((G, 10))
    k8 = np.pi / 8; t2 = tau ** 2
    use_c = s_cq > 0 or s_cw > 0
    for g in S['order']:
        a = X[g]; ii = idx[g] if use_c else idx[g][:-10]
        ok = ii >= 0; pl = ii[ok]; sg = SIGN[:len(ii)][ok]
        isc = pl >= n0
        lt = last[pl]
        grow = np.where(np.isnan(lt) | isc, 0.0, (era[g] - np.nan_to_num(lt)) * t2)
        vc = np.minimum(var[pl] + np.maximum(grow, 0.0), prior[pl])
        uc = u[pl].copy()
        if use_c:   # station reset: mix with a fresh player by P(same person | gap)
            c = pl[isc]; le = last_end[c]
            gap = np.where(np.isnan(le), np.inf, np.maximum(start[g] - np.nan_to_num(le), 0.0))
            kp = np.where(gap > SESSION_GAP, 0.0, rho + (1 - rho) * np.interp(gap, KEEP_GAP, KEEP_P))
            uo, vo = u[c], var[c]
            uc[isc] = kp * uo
            vc[isc] = kp * vo + (1 - kp) * prior[c] + kp * (1 - kp) * uo ** 2
        if not hide[g]:
            var[pl] = vc; u[pl] = uc
        Ca = C @ a
        vu = vc.sum()
        m = a @ b + (sg * uc).sum(); v = a @ Ca + vu
        out_m[g], out_v[g] = m, v
        if keep and use_c:
            cu[g] = uc[isc] if isc.sum() == 10 else 0; cs[g] = np.sqrt(vc[isc]) if isc.sum() == 10 else 0
        if hide[g]:
            continue
        p = 1 / (1 + np.exp(-m / np.sqrt(1 + k8 * v)))
        h = p * (1 - p); den = 1 + h * v; r = (y[g] - p) / den
        b += Ca * r
        C -= np.outer(Ca, Ca) * (h / den)
        u[pl] += var[pl] * sg * r
        var[pl] -= var[pl] ** 2 * (h / den)
        last[pl] = era[g]; last_end[pl] = end[g]
    logit = out_m / np.sqrt(1 + k8 * out_v)
    res = dict(logit=logit, m=out_m, v=out_v)
    if keep and use_c:
        res.update(cab_u=cu, cab_sd=cs)
    return res


def _score(hp):
    r = run(_S, *hp)
    vis = ~_S['hide']
    return hp, 1000 * float(OR.nll(r['logit'][vis], _S['y'][vis]).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--grid', default='0.1,0.2,0.3/0.05,0.1,0.15/0,0.3,0.6', help='s_cq values/s_cw values/rho values')
    a = ap.parse_args()
    t0 = time.time(); start = OR.time.strftime('%Y-%m-%d %H:%M:%S %Z')
    base_hp = tuple(json.load(open(os.path.join(HERE, f'results_online_ridge_online_f{a.fold}.json')))['hp'])
    S = prepare(a.fold); _S.update(S)
    print(f'prepared {len(S["y"])} games, {S["nc"] // 10} cabinets; base hp {base_hp} ({time.time() - t0:.0f}s)', flush=True)
    vals = [[float(x) for x in p.split(',')] for p in a.grid.split('/')]
    grid = [base_hp + (0.0, 0.0, 0.0)] + [base_hp + h for h in itertools.product(*vals)]
    scores = []
    with get_context('fork').Pool(a.workers) as pool:
        for hp, s in pool.imap_unordered(_score, grid):
            scores.append((hp, s)); print(f'  s_cq, s_cw, rho {hp[6:]}: prequential (visible games) {s:.2f} mn/game', flush=True)
    scores.sort(key=lambda t: t[1])
    hp = scores[0][0]
    r = run(S, *hp, keep=True); r0 = run(S, *(base_hp + (0.0, 0.0, 0.0)))
    y, hide, tour = S['y'], S['hide'], S['tour']
    L = lambda zz, m: 1000 * float(OR.nll(zz[m], y[m]).mean())  # noqa: E731
    lines = [f'online_ridge_sess fold {a.fold}: hp (s_q, s_w, tau, s_b, s_t, s_n, s_cq, s_cw, rho) {hp}', '',
             f'  {"held-out mn/game":28s} {"all":>8s} {"tourn":>8s} {"casual":>8s}']
    for nm, zz in (('online ridge + cabinet seats', r['logit']), ('online ridge', r0['logit'])):
        lines.append(f'  {nm:28s} {L(zz, hide):8.2f} {L(zz, hide & tour):8.2f} {L(zz, hide & ~tour):8.2f}')
    d = OR.nll(r['logit'], y) - OR.nll(r0['logit'], y)
    late = S['era'] >= np.median(S['era'])
    for nm, m in (('all', hide), ('tourn', hide & tour), ('casual', hide & ~tour), ('1st half', hide & ~late),
                  ('2nd half', hide & late)):
        ci = PS.boot(d[m])
        lines.append(f'  cabinet seats {nm:8s} {1000 * d[m].mean():+7.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]')
    lines.append(f'  visible (training) games, prequential {L(r["logit"], ~hide):.2f} (base {L(r0["logit"], ~hide):.2f})')
    txt = '\n'.join(lines); print(txt)
    np.savez(os.path.join(OR.CACHE, 'all', f'pregame_online_sess_f{a.fold}.npz'), gid=S['gid'], fold=a.fold,
             logit=np.c_[r['logit'], r0['logit']].astype(np.float32), names=np.array(['oridge_sess', 'oridge']),
             hp=np.array(hp), cab_u=r['cab_u'].astype(np.float32), cab_sd=r['cab_sd'].astype(np.float32),
             grid=np.array([list(h) + [s] for h, s in scores]))
    out = os.path.join(HERE, f'results_online_ridge_sess_f{a.fold}')
    open(out + '.txt', 'w').write(txt + '\n')
    json.dump(dict(cmd=' '.join(sys.argv), start=start, end=OR.time.strftime('%Y-%m-%d %H:%M:%S %Z'), hp=hp,
                   grid=[dict(hp=h, prequential=s) for h, s in scores]), open(out + '.json', 'w'), indent=1)
    print(f'done ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()

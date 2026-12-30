#!/usr/bin/env python3
"""Online ridge: the statsid pregame model (stats + a ridge-penalized identity term per player) run forward in time as a
Bayesian logistic filter, so every game's pregame logit comes from earlier games only. No cross-fitting, no refits.

Model: logit(P(blue wins)) = b . x + sum_seats sign * u_player,role
  x      the 101 blue - gold past-only player stat columns (player_strength.past_features) standardized on the
         visible games, plus a bias; b ~ N(0, s_b^2 I) at the start, full covariance.
  u      one strength per player per role (queens and workers apart), u ~ N(0, s_q^2 or s_w^2) when first seen; the
         variance grows by tau^2 per year since the player's last game (capped at the prior), so skill can drift.
Each game, in time order (era, then game id): predict with the current beliefs (mean m, variance v of the logit;
logit = m / sqrt(1 + pi v / 8)), then, unless the game is hidden, one extended-Kalman step on the outcome: with
p = sigmoid(logit), h = p (1 - p), every coefficient with input a moves by Sigma a (y - p) / (1 + h v) and its
covariance shrinks by Sigma a a' Sigma h / (1 + h v) (b and the u's are kept independent of each other). The prior
variances play the role of the ridge penalty.

Holdout: fold-k games (game_id % 5 == k) are predicted but never update anything, and their stats never enter anyone's
rates. Every input is online: the stat columns come from player_strength.past_features (running population rates) and
are standardized by running means and sds over the visible games before each game (0 for the first 50).
Hyperparameters are picked on the visible games' prequential log loss (each scored before its own update), so held-out
games choose nothing.

Tournament games get two more terms, each a Gaussian belief updated like a player's: the team in this tournament
(team.npz 'team', prior s_t, sign + for blue) and the team name across tournaments ('team_name', prior s_n).

Writes <cache>/all/online_ridge_online_f<k>.npz: logit (G,), m, v, seat mean u (G, 10) and sd (G, 10) before the game
(slot order: queen blue, blue workers, queen gold, gold workers; unknown seats 0), n_seen (G, 10), the chosen
hyperparameters and the grid's scores; pregame_online_f<k>.npz (logit (G, 2): oridge, the best setting; oridge_noteam,
the best with s_t = s_n = 0), which train_gru_fast.py --pregame / --late reads; results_online_ridge_online_f<k>.{txt,json}.

usage: python state_seq/online_ridge.py [--fold 0] [--grid small|none]
"""
import argparse
import itertools
import json
import os
import sys
import time
from multiprocessing import get_context
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import player_strength as PS  # noqa: E402

CACHE = os.path.join(HERE, 'cache_scale', 'queens')
SIGN = np.array([1, 1, 1, 1, 1, -1, -1, -1, -1, -1, 1, -1, 1, -1], np.float64)   # 10 seats, team b/g, name b/g
IS_Q = np.array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0], bool)
_S = {}


def running_standardize(X, vis, order, min_n=50):
    """(X - mean) / sd with the mean and sd of the visible games strictly before each game in time; 0 before min_n."""
    v = vis[order].astype(np.float64)[:, None]; Xo = X[order]
    n = np.cumsum(v, 0) - v; s1 = np.cumsum(Xo * v, 0) - Xo * v; s2 = np.cumsum(Xo ** 2 * v, 0) - Xo ** 2 * v
    m = s1 / np.maximum(n, 1); sd = np.sqrt(np.maximum(s2 / np.maximum(n, 1) - m ** 2, 0)) + 1e-9
    Z = np.where(n >= min_n, (Xo - m) / sd, 0.0)
    out = np.empty_like(Z); out[order] = Z
    return out


def load_data():
    return PS.Data(SimpleNamespace(cache=CACHE, net_value=os.path.join(PS.OTHER, 'net_value', 'per_game.npz'),
                                   highlevel=os.path.join(PS.OTHER, 'highlevel_events', 'per_game.npz')))


def prepare(fold, prior_games=5.0, D=None, y=None):
    """Arrays for run(). D: a PS.Data to use (default: load it); y: outcomes to use instead of D.y (for tests)."""
    D = load_data() if D is None else D
    hide = D.gid % 5 == fold
    order = np.lexsort((D.gid, D.era))
    X, _, _ = PS.past_features(D, prior_games, hide)
    X = np.c_[running_standardize(X, ~hide, order), np.ones(D.G)]
    # per seat: role-local player index (queens and workers in one array: workers offset by the number of queens)
    idx = np.full((D.G, 10), -1, np.int64)
    uq = np.unique(D.P[:, PS.QSLOT][D.P[:, PS.QSLOT] >= 0])
    uw = np.unique(D.P[:, PS.WSLOT][D.P[:, PS.WSLOT] >= 0])
    for slots, u, off in ((PS.QSLOT, uq, 0), (PS.WSLOT, uw, len(uq))):
        U = D.P[:, slots]
        idx[:, slots] = np.where(U >= 0, np.searchsorted(u, np.maximum(U, 0)) + off, -1)
    # team in this tournament, team name across tournaments (tournament games only)
    t = np.load(os.path.join(CACHE, 'all', 'team.npz'))
    ok = (t['tournament'] >= 0)[:, None] & (t['team'] >= 0) & (t['team_name'] >= 0)
    ut, un = np.unique(t['team'][ok]), np.unique(t['team_name'][ok])
    nt, nn = len(ut), len(un)
    off = len(uq) + len(uw)
    it = np.where(ok, np.searchsorted(ut, np.maximum(t['team'], 0)) + off, -1)
    iname = np.where(ok, np.searchsorted(un, np.maximum(t['team_name'], 0)) + off + nt, -1)
    idx = np.c_[idx, it, iname]
    return dict(X=X, idx=idx, nq=len(uq), nw=len(uw), nt=nt, nn=nn, y=D.y if y is None else y, era=D.era, hide=hide, order=order,
                gid=D.gid, tour=D.tour)


def run(S, s_q, s_w, tau, s_b, s_t=0.0, s_n=0.0, keep=False):
    """One forward pass. Returns per game logit (moderated), m, v, and (keep) per seat means / sds / counts."""
    X, idx, y, era, hide = S['X'], S['idx'], S['y'], S['era'], S['hide']
    G, F = X.shape
    n = S['nq'] + S['nw'] + S['nt'] + S['nn']
    prior = np.r_[np.full(S['nq'], s_q ** 2), np.full(S['nw'], s_w ** 2), np.full(S['nt'], s_t ** 2),
                  np.full(S['nn'], s_n ** 2)]
    u, var, last, seen = np.zeros(n), prior.copy(), np.full(n, np.nan), np.zeros(n, np.int64)
    b, C = np.zeros(F), np.eye(F) * s_b ** 2
    out_m, out_v = np.zeros(G), np.zeros(G)
    if keep:
        su, ss, sn = np.zeros((G, 10)), np.zeros((G, 10)), np.zeros((G, 10), np.int32)
    k8 = np.pi / 8
    t2 = tau ** 2
    for g in S['order']:
        a = X[g]; ii = idx[g]; ok = ii >= 0; pl = ii[ok]; sg = SIGN[:len(ii)][ok]
        lt = last[pl]
        grow = np.where(np.isnan(lt), 0.0, (era[g] - np.nan_to_num(lt)) * t2)
        vc = np.minimum(var[pl] + np.maximum(grow, 0.0), prior[pl])   # drifted variance for this prediction
        if not hide[g]:                # a held-out game must not change any state, not even the drift bookkeeping
            var[pl] = vc
        Ca = C @ a
        vu = vc.sum()
        m = a @ b + (sg * u[pl]).sum(); v = a @ Ca + vu
        out_m[g], out_v[g] = m, v
        if keep:
            o10 = ok[:10]; k10 = o10.sum()        # seats only (the team terms come first after them in pl)
            su[g, o10] = u[pl[:k10]]; ss[g, o10] = np.sqrt(vc[:k10]); sn[g, o10] = seen[pl[:k10]]
        if hide[g]:
            continue
        p = 1 / (1 + np.exp(-m / np.sqrt(1 + k8 * v)))
        h = p * (1 - p); den = 1 + h * v; r = (y[g] - p) / den
        b += Ca * r
        C -= np.outer(Ca, Ca) * (h / den)
        u[pl] += var[pl] * sg * r
        var[pl] -= var[pl] ** 2 * (h / den)
        last[pl] = era[g]; seen[pl] += 1
    logit = out_m / np.sqrt(1 + k8 * out_v)
    res = dict(logit=logit, m=out_m, v=out_v)
    if keep:
        res.update(u=su, sd=ss, n_seen=sn)
    return res


def nll(z, y):
    return np.logaddexp(0, z) - y * z


def _score(hp):
    r = run(_S, *hp)
    vis = ~_S['hide']
    return hp, 1000 * float(nll(r['logit'][vis], _S['y'][vis]).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--grid', default='small', choices=['small', 'none'])
    ap.add_argument('--hp', default='0.15,0.07,0.1,0.04,0.6,0.3', help='s_q,s_w,tau,s_b,s_t,s_n with --grid none')
    ap.add_argument('--workers', type=int, default=8, help='forked after the data is built (shared copy-on-write)')
    a = ap.parse_args()
    t0 = time.time()
    start = time.strftime('%Y-%m-%d %H:%M:%S %Z')
    S = prepare(a.fold)
    _S.update(S)                  # workers fork from here and share these arrays; they never rebuild PS.Data
    print(f'prepared {len(S["y"])} games, {S["nq"]} queens, {S["nw"]} workers, {S["nt"]} teams, {S["nn"]} team names '
          f'({time.time() - t0:.0f}s)', flush=True)
    if a.grid == 'none':
        grid = [tuple(float(x) for x in a.hp.split(','))]
        scores = []
    else:
        # earlier grids (logs/online_ridge_strict_f0*.log, logs/online_ridge_online_f0_grid1.log) put s_q near 0.2,
        # s_w 0.07-0.1, tau 0.1, s_b 0.04, s_t near 0.6 and s_n near 0.3; this grid is centred there
        grid = list(itertools.product([0.15, 0.2, 0.3], [0.07, 0.1], [0.1], [0.02, 0.04],
                                      [0.0, 0.4, 0.6, 0.8], [0.0, 0.2, 0.3]))
        with get_context('fork').Pool(a.workers) as pool:
            scores = []
            for hp, s in pool.imap_unordered(_score, grid):
                scores.append((hp, s)); print(f'  hp {hp}: prequential (visible games) {s:.2f} mn/game', flush=True)
        scores.sort(key=lambda t: t[1])
        grid = [scores[0][0]]
    hp = grid[0]
    r = run(S, *hp, keep=True)
    hp0 = next((h for h, _ in scores if h[4] == 0 and h[5] == 0), hp[:4] + (0.0, 0.0))
    r0 = run(S, *hp0)
    y, hide, tour = S['y'], S['hide'], S['tour']
    L = lambda zz, m: 1000 * float(nll(zz[m], y[m]).mean())  # noqa: E731
    lines = [f'online_ridge fold {a.fold}: hp (s_q, s_w, tau, s_b, s_t, s_n) {hp}; without team terms {hp0}', '',
             f'  {"held-out mn/game":24s} {"all":>8s} {"tourn":>8s} {"casual":>8s}']
    for nm, zz in (('online ridge', r['logit']), ('  without team terms', r0['logit'])):
        lines.append(f'  {nm:24s} {L(zz, hide):8.2f} {L(zz, hide & tour):8.2f} {L(zz, hide & ~tour):8.2f}')
    d = nll(r['logit'], y) - nll(r0['logit'], y)
    late = S['era'] >= np.median(S['era'])
    for nm, m in (('all', hide), ('tourn', hide & tour), ('casual', hide & ~tour), ('1st half', hide & ~late),
                  ('2nd half', hide & late)):
        ci = PS.boot(d[m])
        lines.append(f'  team terms {nm:8s} {1000 * d[m].mean():+7.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]')
    lines.append(f'  visible (training) games, prequential {L(r["logit"], ~hide):.2f}')
    txt = '\n'.join(lines); print(txt)
    np.savez(os.path.join(CACHE, 'all', f'online_ridge_online_f{a.fold}.npz'), gid=S['gid'], fold=a.fold,
             hp=np.array(hp), **{k: v.astype(np.float32) if v.dtype == np.float64 else v for k, v in r.items()},
             grid=np.array([list(h) + [s] for h, s in scores]) if scores else np.zeros((0, 7)))
    np.savez(os.path.join(CACHE, 'all', f'pregame_online_f{a.fold}.npz'), gid=S['gid'], fold=a.fold,
             logit=np.c_[r['logit'], r0['logit']].astype(np.float32), names=np.array(['oridge', 'oridge_noteam']),
             hp=np.array(hp), hp_noteam=np.array(hp0))
    base = os.path.join(HERE, f'results_online_ridge_online_f{a.fold}')
    open(base + '.txt', 'w').write(txt + '\n')
    json.dump(dict(cmd=' '.join(sys.argv), start=start, end=time.strftime('%Y-%m-%d %H:%M:%S %Z'), hp=hp, hp_noteam=hp0,
                   grid=[dict(hp=h, prequential=s) for h, s in scores]), open(base + '.json', 'w'), indent=1)
    print(f'done ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()

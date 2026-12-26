#!/usr/bin/env python3
"""Pregame team strength from per-player stats, fitted to game outcomes (a Bradley-Terry-style logistic model), on
the queen cache (cache_scale/queens, 154K games), 5 folds (game_id % 5).

Each player (queens and workers kept apart) gets a vector of shrunk per-player rates, computed from the fold's
training games only. A team's vector is its queen's plus the sum of its 4 workers'; the model sees blue - gold and
predicts P(blue wins). Unknown players (no login, or no training games) sit at the population rate, i.e. 0.

Cross-fitting: a player's stats must not include the game being predicted (kills in a game predict that game's
winner). Training games are split into 5 chunks by (game_id // 5) % 5; a training game's player rates come from the
other 4 chunks. Held-out games use rates from all training games.

Stat groups (per player, each a sum of numerators over a sum of denominators across games, shrunk toward the
population with a prior worth --prior-games median games):
  military  net_value.py per position: kill value, death value, bump-assist value, kills, deaths, assists per minute
            in that position (queen: queen; workers: drone, warrior, speed warrior)
  uptime    workers: share of time as warrior, as speed warrior
  events    highlevel_events.py: snail rider kills, berry runner kills (and near the hive) per minute; queens: wrong
            colours per game
  bump      bump assists (build_bump_assists.py), gate delays, snail resists per game
  gate      the player's team's time-weighted share of speed and warrior gates (net_value/highlevel gate)
  actions   per action of intents_skdbg (29): changes of the player's next action to it, per minute
  exp       log1p of the player's training games in the role
Other inputs:
  ts        KQTrueSkill context (context.npy, exact prior-day ratings): queen mu and known, drone mu sum and share
  id        one +-1 column per player with >= --id-min-games training games (L2 ridge: the free residual)

Each model is a logistic regression on standardized dense columns (plus id columns scaled by --id-scale); C is chosen
on the fold's early-stopping games ((gid // 5) % 10 == 0 of training) and the model refit on all training games.
Metric: held-out log loss per game in mn (1000 x nats; coin flip 693), with paired game bootstrap 95% intervals.

--past: each game's player stats come from the players' earlier games only (any fold), so the stats, like the
TrueSkill context, use no future games. The 'id' models still fit identities on all training games (future included):
read them as a ceiling, not a production model.

Writes results_player_strength.{txt,json} and player_strength/heldout.npz (per game held-out logits of every model,
y, fold, source, tournament) and player_strength/coef.json (per fold coefficients of the full model).

usage: python state_seq/player_strength.py [--limit N]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__))
OTHER = '/home/rrenaud/.t3/worktrees/KQuity/t3-001cf8da-4a825b0cd9c1b9d0/state_seq'
QSLOT = [0, 5]
WSLOT = [1, 2, 3, 4, 6, 7, 8, 9]
GROUPS = ('military', 'uptime', 'events', 'bump', 'gate', 'actions', 'exp')


def slot_of(pid):
    pid = np.asarray(pid)
    return np.where(pid % 2 == 0, 0, 5) + np.where(pid <= 2, 0, 1 + (pid - 3) // 2)


def count_per_slot(G, gidx, slots, n_slots=10):
    return np.bincount(gidx * n_slots + slots, minlength=G * n_slots).reshape(G, n_slots).astype(np.float32)


class Data:
    """Per game and slot numerators and denominators of every stat, for each role."""

    def __init__(self, a):
        d = os.path.join(a.cache, 'all')
        off = np.load(os.path.join(d, 'game_offsets.npy'))
        G = len(off) - 1
        self.gid = np.load(os.path.join(d, 'game_ids.npy'), mmap_mode='r')[off[:-1]].astype(np.int64)
        self.y = np.load(os.path.join(d, 'labels.npy'), mmap_mode='r')[off[:-1]].astype(np.float64)  # 1 = blue wins
        self.src = np.load(os.path.join(d, 'source.npy'))
        self.tour = np.load(os.path.join(d, 'team.npz'))['tournament'] >= 0
        self.ctx = np.load(os.path.join(d, 'context.npy')).astype(np.float64)
        self.era = np.load(os.path.join(d, 'era.npy')).astype(np.float64)   # years; ~8 s resolution, for --past
        P = np.full((G, 10), -1, np.int64)
        P[:, 0] = np.load(os.path.join(d, 'queen_blue.npy'))
        P[:, 5] = np.load(os.path.join(d, 'queen_gold.npy'))
        P[:, WSLOT] = np.load(os.path.join(d, 'workers.npy'))
        self.P, self.G = P, G
        nv = np.load(a.net_value)
        hl = np.load(a.highlevel)
        assert (nv['game_id'] == self.gid).all() and (hl['game_id'] == self.gid).all()
        S = nv['S'].astype(np.float64)            # (G, 10, 4 pos, 7): seconds, kill_v, death_v, assist_v, k, d, a
        C = hl['C'].astype(np.float64)            # (G, 10, 4 pos, 5): seconds, rider kills, runner kills, near hive, wrong colours
        gate = hl['gate'].astype(np.float64)      # (G, 2 teams, 2: speed, warrior)
        team_of = np.array([0] * 5 + [1] * 5)
        one = np.ones((G, 10))
        tot = S[:, :, :, 0].sum(2) / 60           # minutes played
        bump = np.load(os.path.join(d, 'bump_assists.npz'))
        gd = np.load(os.path.join(d, 'gate_delays.npz'))
        sr = np.load(os.path.join(d, 'intents_skdbg', 'snail_resists.npz'))
        order = np.argsort(self.gid)
        gmap = lambda g: order[np.searchsorted(self.gid[order], g)]  # noqa: E731
        ba = count_per_slot(G, gmap(bump['game_id']), slot_of(bump['assister']))
        gdl = count_per_slot(G, gmap(gd['game_id']), slot_of(gd['bumper']))
        srs = count_per_slot(G, gmap(sr['game_id']), slot_of(sr['rider']))
        nx = np.load(os.path.join(d, 'intents_skdbg', 'int_next.npy'), mmap_mode='r')
        acts = json.load(open(os.path.join(d, 'intents_skdbg', 'meta.json')))['actions']
        K = len(acts)
        gall = np.repeat(np.arange(G), np.diff(off))
        A = np.zeros(G * 10 * K)
        CH, Nr, prev = 2_000_000, int(off[-1]), None
        for s0 in range(0, Nr, CH):               # count changes of each slot's next action, per game
            s1 = min(Nr, s0 + CH)
            x = np.asarray(nx[s0:s1]).astype(np.int64); g = gall[s0:s1]
            ch = np.ones_like(x, bool)
            ch[1:] = (x[1:] != x[:-1]) | (g[1:] != g[:-1])[:, None]
            if prev is not None:
                ch[0] = (x[0] != prev[0]) | (g[0] != prev[1])
            prev = (x[-1], g[-1])
            key = ((g[:, None] * 10 + np.arange(10)) * K + x)[ch]
            A += np.bincount(key, minlength=G * 10 * K)
        A = A.reshape(G, 10, K)
        # stats: name -> (group, role, numerator (G, 10), denominator (G, 10))
        st = {}
        for r, posn in (('q', [(0, 'queen')]), ('w', [(1, 'drone'), (2, 'warrior'), (3, 'speed')])):
            for p, pn in posn:
                for j, sn in enumerate(nv['stats'][1:], 1):
                    st[f'{r} {pn} {sn}/min'] = ('military', r, S[:, :, p, j], S[:, :, p, 0] / 60)
        st['w warrior share'] = ('uptime', 'w', S[:, :, 2, 0] / 60, tot)
        st['w speed warrior share'] = ('uptime', 'w', S[:, :, 3, 0] / 60, tot)
        for r in ('q', 'w'):
            for j, cn in enumerate(hl['cols'][1:4], 1):
                st[f'{r} {cn}/min'] = ('events', r, C[:, :, :, j].sum(2), tot)
        st['q wrong_colors/game'] = ('events', 'q', C[:, :, 0, 4], one)
        for r in ('q', 'w'):
            st[f'{r} bump assists/game'] = ('bump', r, ba, one)
        st['w gate delays/game'] = ('bump', 'w', gdl, one)
        st['w snail resists/game'] = ('bump', 'w', srs, one)
        for r in ('q', 'w'):
            for k, kn in enumerate(('speed', 'warrior')):
                st[f'{r} team {kn} gate share'] = ('gate', r, gate[:, team_of, k], one)
        for r in ('q', 'w'):
            for k, an in enumerate(acts):
                st[f'{r} act {an}/min'] = ('actions', r, A[:, :, k], tot)
        self.stats = st
        self.names = {r: [n for n, v in st.items() if v[1] == r] for r in ('q', 'w')}
        self.slots = {'q': QSLOT, 'w': WSLOT}
        # (G * n_slots, F) per role, slot-major within game
        self.num = {r: np.stack([st[n][2][:, self.slots[r]] for n in self.names[r]], -1).reshape(-1, len(self.names[r]))
                    for r in ('q', 'w')}
        self.den = {r: np.stack([st[n][3][:, self.slots[r]] for n in self.names[r]], -1).reshape(-1, len(self.names[r]))
                    for r in ('q', 'w')}
        self.users = {r: P[:, self.slots[r]].reshape(-1) for r in ('q', 'w')}
        self.group = {r: np.array([st[n][0] for n in self.names[r]]) for r in ('q', 'w')}


def player_rates(D, r, games, prior_games):
    """Shrunk rates (minus the population rate) and log1p game counts per user, from the games in `games` (bool G)."""
    ns = len(D.slots[r])
    rows = np.repeat(games, ns) & (D.users[r] >= 0)
    u = D.users[r][rows]
    uniq, inv = np.unique(u, return_inverse=True)
    M = sp.csr_matrix((np.ones(len(u)), (inv, np.arange(len(u)))), shape=(len(uniq), len(u)))
    N = M @ D.num[r][rows]; Dd = M @ D.den[r][rows]
    allrows = np.repeat(games, ns)
    mu = D.num[r][allrows].sum(0) / np.maximum(D.den[r][allrows].sum(0), 1e-9)
    k0 = prior_games * np.maximum(np.median(np.where(D.den[r][allrows] > 0, D.den[r][allrows], np.nan), 0), 1e-6)
    k0 = np.nan_to_num(k0, nan=1.0)
    rate = (N + k0 * mu) / (Dd + k0) - mu
    ng = np.asarray(M.sum(1)).ravel()
    return uniq, rate, np.log1p(ng)


def team_features(D, r, games_rows, uniq, rate, lg):
    """(n, F + 1) blue - gold sums of the role's player rates (and log1p games) for game rows `games_rows`."""
    ns = len(D.slots[r])
    U = D.P[games_rows][:, D.slots[r]]
    idx = np.searchsorted(uniq, U)
    idx = np.clip(idx, 0, len(uniq) - 1)
    ok = (U >= 0) & (uniq[idx] == U)
    F = np.concatenate([rate, lg[:, None]], 1)
    X = np.where(ok[..., None], F[idx], 0.0)
    sign = np.where(np.arange(ns) < ns // 2, 1.0, -1.0)
    return (X * sign[None, :, None]).sum(1)


def ctx_features(D, rows):
    c = D.ctx[rows]
    bq, bk, bd, bs, gq, gk, gdm, gs = c.T
    return np.stack([bq - gq, bk - gk, 4 * bd * bs - 4 * gdm * gs, bs - gs], 1)


def past_features(D, prior_games):
    """Dense stat features for every game from each player's earlier games only (by era, then game id): what a
    production model would know before the game. No cross-fitting needed: a game never sees itself."""
    out = {}
    for r in ('q', 'w'):
        ns = len(D.slots[r])
        u = D.users[r]; t = np.repeat(D.era, ns); g = np.repeat(D.gid, ns)
        rows = np.where(u >= 0)[0]
        o = rows[np.lexsort((g[rows], t[rows], u[rows]))]
        uo = u[o]
        first = np.r_[True, uo[1:] != uo[:-1]]
        start = np.maximum.accumulate(np.where(first, np.arange(len(o)), 0))
        F = len(D.names[r])
        N = np.zeros((len(u), F)); Dd = np.zeros((len(u), F)); ng = np.zeros(len(u))
        for X, Y in ((D.num[r], N), (D.den[r], Dd)):
            cs = np.cumsum(X[o], 0)
            base = np.where(start[:, None] > 0, cs[np.maximum(start - 1, 0)], 0.0)
            Y[o] = cs - base - X[o]               # exclusive: this player's earlier games only
        ng[o] = np.arange(len(o)) - start
        mu = D.num[r].sum(0) / np.maximum(D.den[r].sum(0), 1e-9)
        k0 = prior_games * np.nan_to_num(np.nanmedian(np.where(D.den[r] > 0, D.den[r], np.nan), 0), nan=1.0)
        rate = np.where((u >= 0)[:, None], (N + k0 * mu) / (Dd + k0) - mu, 0.0)
        Fz = np.concatenate([rate, np.where(u >= 0, np.log1p(ng), 0.0)[:, None]], 1).reshape(D.G, ns, F + 1)
        sign = np.where(np.arange(ns) < ns // 2, 1.0, -1.0)
        out[r] = (Fz * sign[None, :, None]).sum(1)
    names = list(D.names['q']) + ['q exp'] + D.names['w'] + ['w exp']
    groups = list(D.group['q']) + ['exp'] + list(D.group['w']) + ['exp']
    return np.concatenate([out['q'], out['w']], 1), names, np.array(groups)


def stat_features(D, fold, prior_games, chunks=5):
    """Dense stat features for every game under outer fold `fold` (cross-fitted for training games)."""
    test = D.gid % 5 == fold
    train = ~test
    ch = (D.gid // 5) % chunks
    out = {}
    for r in ('q', 'w'):
        F = len(D.names[r]) + 1
        X = np.zeros((D.G, F))
        u, rt, lg = player_rates(D, r, train, prior_games)
        X[test] = team_features(D, r, np.where(test)[0], u, rt, lg)
        for c in range(chunks):
            sel = train & (ch == c)
            u, rt, lg = player_rates(D, r, train & (ch != c), prior_games)
            X[sel] = team_features(D, r, np.where(sel)[0], u, rt, lg)
        out[r] = X
    names = [f'{n}' for n in D.names['q']] + ['q exp'] + D.names['w'] + ['w exp']
    groups = list(D.group['q']) + ['exp'] + list(D.group['w']) + ['exp']
    return np.concatenate([out['q'], out['w']], 1), names, np.array(groups)


def id_features(D, train, min_games):
    """Sparse +-1 identity columns (queens and workers separately) for players with >= min_games training games."""
    cols = []
    for r in ('q', 'w'):
        ns = len(D.slots[r])
        U = D.P[:, D.slots[r]]
        u, c = np.unique(U[train][U[train] >= 0], return_counts=True)
        keep = u[c >= min_games]
        idx = np.searchsorted(keep, U); idx = np.clip(idx, 0, max(len(keep) - 1, 0))
        ok = (U >= 0) & (keep[idx] == U) if len(keep) else np.zeros_like(U, bool)
        sign = np.where(np.arange(ns) < ns // 2, 1.0, -1.0)
        g, s = np.nonzero(ok)
        cols.append(sp.csr_matrix((sign[s], (g, idx[g, s])), shape=(D.G, len(keep))))
    return sp.hstack(cols).tocsr()


def ll(p, y):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def fit(Xd, Xs, y, train, es, Cs, id_scale):
    """Logistic regression; C picked on es (fit on train & ~es), refit on train. Returns logit for all games."""
    mu = Xd[train].mean(0); sd = Xd[train].std(0) + 1e-9
    Z = (Xd - mu) / sd
    M = sp.hstack([sp.csr_matrix(Z), Xs * id_scale]).tocsr() if Xs is not None else Z
    best = None
    fit_rows = train & ~es
    for C in Cs:
        m = LogisticRegression(C=C, max_iter=5000, tol=1e-6)
        m.fit(M[fit_rows], y[fit_rows])
        v = ll(m.predict_proba(M[es])[:, 1], y[es]).mean()
        if best is None or v < best[0]:
            best = (v, C)
    m = LogisticRegression(C=best[1], max_iter=5000, tol=1e-6).fit(M[train], y[train])
    return m.decision_function(M), best[1], m.coef_.ravel(), mu, sd


def boot(delta, seed=0, B=2000):
    rng = np.random.default_rng(seed)
    b = delta[rng.integers(0, len(delta), (B, len(delta)))].mean(1) * 1000
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', default=os.path.join(HERE, 'cache_scale', 'queens'))
    ap.add_argument('--net-value', default=os.path.join(OTHER, 'net_value', 'per_game.npz'))
    ap.add_argument('--highlevel', default=os.path.join(OTHER, 'highlevel_events', 'per_game.npz'))
    ap.add_argument('--folds', default='0,1,2,3,4')
    ap.add_argument('--prior-games', type=float, default=5.0)
    ap.add_argument('--id-min-games', type=int, default=10)
    ap.add_argument('--id-scale', type=float, default=0.3)
    ap.add_argument('--Cs', default='0.003,0.01,0.03,0.1,1,3')
    ap.add_argument('--past', action='store_true', help="stats from each player's earlier games only (production-like)")
    ap.add_argument('--tag', default='')
    a = ap.parse_args(argv)
    t0 = time.time()
    start = time.strftime('%Y-%m-%d %H:%M:%S %Z')
    D = Data(a)
    print(f'loaded {D.G} games, {len(D.names["q"])} queen + {len(D.names["w"])} worker stats ({time.time() - t0:.0f}s)', flush=True)
    folds = [int(f) for f in a.folds.split(',')]
    Cs = [float(c) for c in a.Cs.split(',')]
    models = {}                                    # name -> (use ctx, stat groups, use id)
    allg = set(GROUPS)
    models['prior'] = (False, set(), False)
    models['ts'] = (True, set(), False)
    models['stats'] = (False, allg, False)
    models['ts+stats'] = (True, allg, False)
    models['id'] = (False, set(), True)
    models['ts+id'] = (True, set(), True)
    models['stats+id'] = (False, allg, True)
    models['ts+stats+id'] = (True, allg, True)
    models['ts+exp'] = (True, {'exp'}, False)
    for g in GROUPS:
        if g != 'exp':
            models[f'ts+exp+{g}'] = (True, {g, 'exp'}, False)
        models[f'ts+stats-{g}'] = (True, allg - {g}, False)
    sfx = f'_{a.tag}' if a.tag else ''
    odir = os.path.join(HERE, 'player_strength'); os.makedirs(odir, exist_ok=True)
    logit = {m: np.full(D.G, np.nan, np.float32) for m in models}
    chosen = {m: {} for m in models}
    coef = {}
    for k in folds:
        tf = time.time()
        test = D.gid % 5 == k; train = ~test
        es = train & ((D.gid // 5) % 10 == 0)
        if a.past:
            if k == folds[0]:
                Xpast = past_features(D, a.prior_games)
            Xst, names, groups = Xpast
        else:
            Xst, names, groups = stat_features(D, k, a.prior_games)
        Xc = ctx_features(D, np.arange(D.G))
        Xid = None
        print(f'fold {k}: features {Xst.shape[1]} stats ({time.time() - tf:.0f}s)', flush=True)
        for m, (use_ctx, gs, use_id) in models.items():
            cols = [Xc] if use_ctx else []
            sel = np.isin(groups, list(gs))
            if sel.any():
                cols.append(Xst[:, sel])
            Xd = np.concatenate(cols, 1) if cols else np.zeros((D.G, 0))
            if use_id and Xid is None:
                Xid = id_features(D, train, a.id_min_games)
            if Xd.shape[1] == 0 and not use_id:
                p = D.y[train].mean()
                z = np.full(D.G, np.log(p / (1 - p))); C = None; w = np.zeros(0)
            else:
                if Xd.shape[1] == 0:
                    Xd = np.zeros((D.G, 1))
                z, C, w, mu, sd = fit(Xd, Xid if use_id else None, D.y, train, es, Cs, a.id_scale)
            logit[m][test] = z[test]; chosen[m][k] = C
            v = ll(1 / (1 + np.exp(-z[test])), D.y[test]).mean() * 1000
            print(f'  {m:24s} C={C}  held-out {v:.2f} mn/game', flush=True)
            if m == 'ts+stats':
                fn = ['ts q mu', 'ts q known', 'ts d mu sum', 'ts d share'] + list(np.array(names)[sel])
                coef[k] = dict(zip(fn, [float(x) for x in w[:len(fn)]]))
        np.savez_compressed(os.path.join(odir, f'heldout{sfx}.npz'), y=D.y, gid=D.gid, src=D.src, tour=D.tour,
                            **{m.replace('+', 'P').replace('-', 'M'): v for m, v in logit.items()})
        json.dump(coef, open(os.path.join(odir, f'coef{sfx}.json'), 'w'), indent=1)
        print(f'fold {k} done ({time.time() - tf:.0f}s)', flush=True)
    # report
    done = np.isin(D.gid % 5, folds)
    y = D.y[done]
    L = {m: ll(1 / (1 + np.exp(-v[done].astype(np.float64))), y) for m, v in logit.items()}
    tour = D.tour[done]; src = D.src[done]; fo = D.gid[done] % 5
    lines = [f'player_strength{sfx}: pregame held-out log loss, mn per game (folds {folds}, {done.sum():,} games; '
             f'tournament {tour.sum():,}). Deltas: paired game bootstrap 95%.', '']
    lines.append(f'  {"model":26s} {"all":>8s} {"tourn":>8s} {"casual":>8s} {"qf":>8s} {"li":>8s}')
    for m in models:
        x = L[m]
        lines.append(f'  {m:26s} {1000 * x.mean():8.2f} {1000 * x[tour].mean():8.2f} {1000 * x[~tour].mean():8.2f} '
                     f'{1000 * x[src == 0].mean():8.2f} {1000 * x[src == 1].mean():8.2f}')
    lines.append('')
    out = dict(cmd=' '.join(sys.argv), args=vars(a), start=start, models={}, deltas={}, coef=coef, C=chosen)
    pairs = [('ts', 'prior'), ('stats', 'prior'), ('id', 'prior'), ('ts+stats', 'ts'), ('ts+id', 'ts'),
             ('ts+stats+id', 'ts+id'), ('ts+stats+id', 'ts+stats'), ('stats+id', 'id'), ('ts+exp', 'ts')]
    pairs += [(f'ts+exp+{g}', 'ts+exp') for g in GROUPS if g != 'exp']
    pairs += [('ts+stats', f'ts+stats-{g}') for g in GROUPS]
    for m1, m0 in pairs:
        dlt = L[m1] - L[m0]
        ci = boot(dlt); cit = boot(dlt[tour])
        pf = ' '.join(f'{f}:{1000 * dlt[fo == f].mean():+.2f}' for f in folds)
        lines.append(f'  {m1 + " - " + m0:34s} {1000 * dlt.mean():+7.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]   tourn '
                     f'{1000 * dlt[tour].mean():+7.2f} [{cit[0]:+.2f}, {cit[1]:+.2f}]   per fold {pf}')
        out['deltas'][f'{m1} - {m0}'] = dict(mean=1000 * float(dlt.mean()), ci=ci, tourn=1000 * float(dlt[tour].mean()),
                                              ci_tourn=cit)
    for m in models:
        out['models'][m] = dict(all=1000 * float(L[m].mean()), tourn=1000 * float(L[m][tour].mean()))
    out['end'] = time.strftime('%Y-%m-%d %H:%M:%S %Z')
    txt = '\n'.join(lines)
    print(txt)
    open(os.path.join(HERE, f'results_player_strength{sfx}.txt'), 'w').write(txt + '\n')
    json.dump(out, open(os.path.join(HERE, f'results_player_strength{sfx}.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()

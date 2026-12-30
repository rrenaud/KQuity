#!/usr/bin/env python3
"""Per-player stats of the queen cache (cache_scale/queens, 154K games) and their online, past-only shrunk rates: the
player inputs of build_player_rates.py and online_ridge.py (train_gru_fast.py --rates / --pregame).

Data: per game and seat, the numerator and denominator of every stat, for each role (queens and workers kept apart):
  military  net_value.py per position: kill value, death value, bump-assist value, kills, deaths, assists per minute
            in that position (queen: queen; workers: drone, warrior, speed warrior)
  uptime    workers: share of time as warrior, as speed warrior
  events    highlevel_events.py: snail rider kills, berry runner kills (and near the hive) per minute; queens: wrong
            colours per game
  bump      bump assists (build_bump_assists.py), gate delays, snail resists per game
  gate      the player's team's time-weighted share of speed and warrior gates (net_value/highlevel gate)
  actions   per action of intents_skdbg (29): changes of the player's next action to it, per minute
past_rates: each player's rates from their earlier visible games only (sums of numerators over sums of denominators,
shrunk toward the running population rate with a prior worth prior_games games), plus log1p(earlier games); the
held-out games never count, and nothing comes from a later game.

The batch version of this module (rates and identity ridge columns fitted on all of a fold's training games, future
included, and the KQTrueSkill context) was removed on 2026-12-29: every player-indexed input is online now. Its results
are in results_player_strength.{txt,json}; the code is in git history (commit c5f9368).
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OTHER = '/home/rrenaud/.t3/worktrees/KQuity/t3-001cf8da-4a825b0cd9c1b9d0/state_seq'
QSLOT = [0, 5]
WSLOT = [1, 2, 3, 4, 6, 7, 8, 9]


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
        self.era = np.load(os.path.join(d, 'era.npy')).astype(np.float64)   # years; ~8 s resolution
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


def past_rates(D, prior_games, hide):
    """Per game and seat, each player's shrunk rates (minus the population rate) and log1p(earlier games) from their
    earlier games only (by era, then game id): {'q': (G, 2, 43), 'w': (G, 8, 58)}, seats in slot order (blue first).
    Seats without a known player are 0. A game never sees itself.
    hide (G,) bool: the held-out games; their stats never count toward anyone's rates (nor the population rate).
    The population rate and the prior's size (prior_games x the mean nonzero per-game denominator) are running values
    over the visible games before this one, so nothing comes from a later game."""
    vis = ~np.asarray(hide, bool)
    gord = np.lexsort((D.gid, D.era)); rank = np.empty(D.G, np.int64); rank[gord] = np.arange(D.G)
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
        vr = np.repeat(vis, ns).astype(np.float64)
        N = np.zeros((len(u), F)); Dd = np.zeros((len(u), F)); ng = np.zeros(len(u))
        for X, Y in ((D.num[r] * vr[:, None], N), (D.den[r] * vr[:, None], Dd), (vr[:, None], ng[:, None])):
            cs = np.cumsum(X[o], 0)
            base = np.where(start[:, None] > 0, cs[np.maximum(start - 1, 0)], 0.0)
            Y[o] = cs - base - X[o]               # exclusive: this player's earlier (visible) games only
        def before(X):  # per game: sums over the visible games strictly before it in time
            Xg = (X * vr[:, None]).reshape(D.G, ns, F).sum(1)[gord]
            cs = np.cumsum(Xg, 0) - Xg
            return np.repeat(cs[rank], ns, 0)
        sn, sd_, nz = before(D.num[r]), before(D.den[r]), before((D.den[r] > 0).astype(np.float64))
        mu = np.where(sd_ > 0, sn / np.maximum(sd_, 1e-9), 0.0)
        k0 = prior_games * np.where(nz > 0, sd_ / np.maximum(nz, 1), 1.0)
        rate = np.where((u >= 0)[:, None], (N + k0 * mu) / (Dd + k0) - mu, 0.0)
        out[r] = np.concatenate([rate, np.where(u >= 0, np.log1p(ng), 0.0)[:, None]], 1).reshape(D.G, ns, F + 1)
    return out


def past_features(D, prior_games, hide):
    """Team (blue - gold) sums of past_rates: what a production model would know before the game."""
    R = past_rates(D, prior_games, hide)
    out = {}
    for r in ('q', 'w'):
        ns = R[r].shape[1]
        sign = np.where(np.arange(ns) < ns // 2, 1.0, -1.0)
        out[r] = (R[r] * sign[None, :, None]).sum(1)
    names = list(D.names['q']) + ['q exp'] + D.names['w'] + ['w exp']
    groups = list(D.group['q']) + ['exp'] + list(D.group['w']) + ['exp']
    return np.concatenate([out['q'], out['w']], 1), names, np.array(groups)


def boot(delta, seed=0, B=2000):
    rng = np.random.default_rng(seed)
    b = delta[rng.integers(0, len(delta), (B, len(delta)))].mean(1) * 1000
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]

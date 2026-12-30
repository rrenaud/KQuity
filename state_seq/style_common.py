#!/usr/bin/env python3
"""Shared pieces of the per-player style model (player_style.py): the queen cache's game pool with folds and
per-game context, the pretrained GRU loader, the next-action set, and the evaluation helpers.

Data: build_queen_cache.py (games with a known queen, cache_scale/queens/all), build_queen_context.py (skill and
scene context, era and game version group). Fold k holds out game_id % 5 == k; 10% of the training games
((game_id // 5) % 10 == 0) are the early-stopping set.
"""
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import train_mlp as M  # noqa: E402
import train_rnn as RN  # noqa: E402
from build_data import load_split  # noqa: E402
import build_intents as BI  # noqa: E402
from build_intents import ACTIONS, K as N_ACT, N_END, N_PLAYERS  # noqa: E402,F401

SPLIT = 'all'
FOLDS = 5
N_CTX = 8       # build_queen_context.py: [bq_mu, bq_known, bd_mu, bd_share, gq_mu, gq_known, gd_mu, gd_share]
CTX_SWAP = [4, 5, 6, 7, 0, 1, 2, 3]
ERA_MID, ERA_SCALE = 2.0, 1.25  # era (years since 2022-09-01, 0..4.3) -> about -1.6..1.8


def set_actions(intents):
    """Choose the per-player action set (build_intents.ACTION_SETS): 'intents' (21 actions), 'intents_sk' (23: kills
    of speed warriors and speed workers split out), 'intents_skd' (26: also deaths by killer; build_speed_kills.py)
    or 'intents_skdb' (27: also bump assists).
    Sets the module's ACTIONS, N_ACT and PARENTS (new class -> the 21-action class it splits)."""
    global ACTIONS, N_ACT, PARENTS
    ACTIONS, PARENTS = BI.ACTION_SETS[intents]
    N_ACT = len(ACTIONS)


PARENTS = {}
NEW_ACTION_P = 0.01   # starting probability of an action with no parent (intents_skdb's bump_assist)


def load_base(path, a, states=None):
    """The pretrained GRU. With wider inputs (--features features60_lag: 52 + 8 new columns), the encoder keeps
    the pretrained standardisation of the first 52 columns (new columns: fit on `states`), and the first GRU
    layer's input weights for the new columns start at zero, so the model starts as the pretrained one."""
    ck = torch.load(path, map_location='cpu', weights_only=False)
    info, sd = ck['info'], dict(ck['state_dict'])
    n_old = sd['encoder.mu'].shape[0]
    n_new = states.d[states.fkey].shape[1] if states is not None else n_old
    if n_new != n_old:
        Xs = states.sample_features(1_000_000)
        mu, s = Xs.mean(0), Xs.std(0); s[s < 1e-6] = 1.0
        mu[:n_old], s[:n_old] = sd['encoder.mu'].numpy(), sd['encoder.sd'].numpy()
        sd['encoder.mu'], sd['encoder.sd'] = torch.as_tensor(mu, dtype=torch.float32), torch.as_tensor(s, dtype=torch.float32)
        w = sd['gru.0.weight_ih_l0']  # (3H, n_old + extras): features, then the clock extras
        nw = torch.zeros(w.shape[0], n_new + RN.N_STEP_EXTRA)
        nw[:, :n_old] = w[:, :n_old]; nw[:, n_new:] = w[:, n_old:]
        sd['gru.0.weight_ih_l0'] = nw
    enc = M.Standardize(np.zeros(n_new), np.ones(n_new))
    m = RN.SeqModel('2a', enc, info['hidden'], info['layers'], 0, None, info.get('dropout', 0.0))
    from build_events import N_DT
    m.ne = nn.ModuleList([nn.Linear(info['hidden'], sd['ne.0.weight'].shape[0]), nn.Linear(info['hidden'], N_DT)])
    m.intent = nn.Linear(info['hidden'], N_PLAYERS * N_ACT)
    m.end = nn.Linear(info['hidden'], N_END)
    k_old = sd['intent.weight'].shape[0] // N_PLAYERS
    if k_old != N_ACT:  # finer classes: each starts as a copy of its parent, the parent's mass split evenly among them
        H = sd['intent.weight'].shape[1]
        w, b = sd['intent.weight'].view(N_PLAYERS, k_old, H), sd['intent.bias'].view(N_PLAYERS, k_old)
        nw, nb = torch.zeros(N_PLAYERS, N_ACT, H), torch.zeros(N_PLAYERS, N_ACT)
        nw[:, :k_old], nb[:, :k_old] = w, b
        for k in [k for k, p in PARENTS.items() if p is None]:   # a new action: zero weights, prior NEW_ACTION_P
            nb[:, k] = torch.logsumexp(b, 1) + math.log(NEW_ACTION_P)
        for parent in set(PARENTS.values()) - {None}:
            kids = [parent] + [k for k, p in PARENTS.items() if p == parent]
            for k in kids:
                nw[:, k] = w[:, parent]; nb[:, k] = b[:, parent] - math.log(len(kids))
        sd['intent.weight'], sd['intent.bias'] = nw.reshape(-1, H), nb.reshape(-1)
    m.load_state_dict(sd)
    return m, info


class Pool:
    """The queen cache's games: offsets, game ids, queen user ids, and the per-game context if built."""

    def __init__(self, cache, ctx_name='context'):
        d = load_split(SPLIT, ['game_offsets', 'game_ids', 'queen_blue', 'queen_gold'], out=cache)
        self.off = np.asarray(d['game_offsets'])
        self.gid = np.asarray(d['game_ids'])[self.off[:-1]]
        self.qb, self.qg = np.asarray(d['queen_blue']), np.asarray(d['queen_gold'])
        self.L = np.diff(self.off)
        p = os.path.join(cache, SPLIT, f'{ctx_name}.npy')
        self.ctx = np.load(p) if os.path.exists(p) else None                  # build_queen_context.py
        # blue block then gold block of equal width (8 = N_CTX for build_queen_context.py; wider files such as
        # context_pre_f<k> from build_pregame_context.py append per-team columns); the team swap exchanges the blocks
        self.n_ctx = self.ctx.shape[1] if self.ctx is not None else N_CTX
        assert self.n_ctx % 2 == 0, self.n_ctx
        self.ctx_swap = np.roll(np.arange(self.n_ctx), self.n_ctx // 2)
        self.scene = np.load(os.path.join(cache, SPLIT, 'scene.npy')) if self.ctx is not None else None
        self.n_scene = int(self.scene.max()) + 1 if self.scene is not None else 0
        p = os.path.join(cache, SPLIT, 'era.npy')
        self.era = np.load(p) if os.path.exists(p) else None              # build_queen_context.py
        self.vgroup = np.load(os.path.join(cache, SPLIT, 'version_group.npy')) if self.era is not None else None
        self.n_vg = int(self.vgroup.max()) + 1 if self.vgroup is not None else 0

    def batch_ctx(self, idx, n):
        """Per state of a batch (row indices; >= n: the team-swapped copy): blue-view context and scene index."""
        g = np.searchsorted(self.off, idx % n, side='right') - 1
        c = self.ctx[g].copy(); sw = idx >= n
        c[sw] = c[sw][:, self.ctx_swap]
        return torch.as_tensor(c), torch.as_tensor(self.scene[g])

    def batch_time(self, idx, n):
        """Per state: the era (years since build_queen_context.ERA0) and the game version group (the same under swap)."""
        g = np.searchsorted(self.off, idx % n, side='right') - 1
        return torch.as_tensor(self.era[g]), torch.as_tensor(self.vgroup[g])

    def fold(self, k):
        """(train, early-stopping, test) games; k = -1: every game trains (no test), for the final embedding map."""
        gid = self.gid.astype(np.int64)
        test = gid % FOLDS == k if k >= 0 else np.zeros(len(gid), bool)
        es = ~test & ((gid // FOLDS) % 10 == 0)
        return np.flatnonzero(~test & ~es), np.flatnonzero(es), np.flatnonzero(test)


def base_entropy(act):
    """Entropy (nats) of the empirical distribution of true next actions: the CE of always predicting the base
    rate, the denominator of the normalized CE."""
    p = np.bincount(np.asarray(act).ravel(), minlength=N_ACT) / act.size
    return float(-(p[p > 0] * np.log(p[p > 0])).sum())


def boot(pool, rows, known, delta, scale=1000, seed=0):
    """Paired game bootstrap 95% interval of a per-slot-state difference (x scale)."""
    gi = np.searchsorted(pool.off, rows, side='right') - 1
    gs = np.bincount(gi, weights=(delta * known).sum(1)); gn = np.bincount(gi, weights=known.sum(1))
    sel = gn > 0; gs, gn = gs[sel], gn[sel]
    bs = np.random.default_rng(seed).integers(0, len(gs), (1000, len(gs)))
    b = scale * gs[bs].sum(1) / gn[bs].sum(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]

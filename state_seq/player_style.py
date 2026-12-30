#!/usr/bin/env python3
"""Per-player style: fine-tune the CV win-probability GRU with a learned embedding per queen and per worker, so
that the embeddings capture how each player decides, and can be mapped.

Data: the queen cache (build_queen_cache.py) plus worker seats (build_worker_ids.py: workers.npy, HiveMind logins
on worker seats and single-seat corpus fills). Worker seats are fixed for a game and are the intent slots
1-4 (blue) and 6-9 (gold). Fold k holds out game_id % 5 == k and starts from runs/<--init-tag>/ne+in+end_f<k>.pt,
the cv_wp.py GRU that never saw fold k (GRU + WP head + next-event, per-player next-action and game-end heads);
10% of the training games ((game_id // 5) % 10 == 0) are the early-stopping set (style_common.Pool).

Identity, all zero-initialised so fine-tuning starts at the pretrained GRU:
  input   each step's GRU input gets + P [e_slot0, ..., e_slot9] (10 embeddings in slot order; P: 10d -> width)
  head    each player's next-action logits get + B_role e_player (B_queen on slots 0 and 5, B_worker on 1-4, 6-9)
Two tables: queens (users with >= --min-games queen side-games in the fold's training games) and workers
(>= --min-games worker seat-games). The same person has a queen and a worker embedding: roles are kept apart.
Index 0 of each table is "unknown"; during training each player is hidden for a whole game with probability
--emb-dropout. Under the team swap the slots roll by 5.
'+forms' (needs '+seat' or '+head'): three worker embeddings per player, one per form, chosen at each state from
the seat flags before the event: drone (with or without speed), warrior, speed warrior. Index 0 (unknown) has its
three forms too. '+wdN' sets the size of each.
'+ctx' adds the per-game skill and scene context (build_queen_context.py) to the input, the queen prior and a worker
prior (the team's own view of the context); '+time' (with '+ctx') also the era trend and the game version group.

Configs: '<who>[+ctx[+time]]', who = anon (nobody known), q (queens known), w (workers known), qw (both).
Loss: --w-queen * CE(queen slots) + --w-workers * CE(worker slots) + --w-players * CE(all slots) + --w-ne * next
event + --w-end * game end + --w-wp * win (BCE).
--objective picks the default weights and the early-stopping score (explicit --w-* flags and --hp-from override the
weights):
  intent  (default) player intent: queen 1, workers 1, players 0.3, ne 0.3, end 0.1, wp 0.1. Early stopping: the
          mean of the known-queen and the known-worker CE.
  wp      win probability: wp 1, players 1, ne 0.3, end 0.3, queen 0, workers 0 -- the loss the pretrained GRU
          (cv_wp.py ne+in+end) was trained with, so the identity and context inputs are fitted for game outcome
          log loss and the next-action terms stay auxiliaries. Early stopping: WP log loss of the early-stopping set.

Report: held-out normalized CE (CE / entropy of the base-rate action mix of that role), separately for queen
slots and worker slots with an embedding, and for all worker slots; identity gains with paired game bootstraps.
Held-out WP log loss (mn per state) of every config, against the pretrained GRU it started from ('base', the
model at step 0: every new input is zero-initialised) and between configs, paired game bootstraps.

usage: python state_seq/player_style.py --tag players_v1 --folds 0 --configs anon+ctx+time,qw+ctx+time
"""
import argparse
import json
import re
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import PackedSequence, pack_padded_sequence, pad_packed_sequence

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import style_common as SC  # noqa: E402
import train_mlp as M  # noqa: E402
import train_rnn as RN  # noqa: E402
from build_intents import N_PLAYERS, SLOT_SWAP  # noqa: E402
from train_mlp import RUNS, run_dir, device, epoch_order  # noqa: E402

QSLOT = [0, 5]
WSLOT = [1, 2, 3, 4, 6, 7, 8, 9]
ROLE = np.array([0, 1, 1, 1, 1, 0, 1, 1, 1, 1])   # 0 queen, 1 worker
TEAM = np.array([0] * 5 + [1] * 5)
WHO = ('anon', 'q', 'w', 'qw')
# Worker columns (slots 1-4, 6-9). Seat class: the cabinet seats mirror across teams (blue pid 4 plays like gold pid 9:
# outer seats are warriors least, inner seats most; build_seat_state.py), so class = widx for blue, 3 - widx for gold.
W_CLASS = np.array([0, 1, 2, 3, 3, 2, 1, 0])
WCOL_SWAP = np.r_[4:8, 0:4]          # worker column j of the swapped state = column WCOL_SWAP[j] of the original
W_TEAM = np.array([0] * 4 + [1] * 4)
N_FLAG = 4                           # build_seat_state.FLAGS: is_bot, has_food, has_speed, has_wings
N_FORM = 3                           # '+forms': 0 drone (incl. speed drone), 1 warrior, 2 speed warrior
FORMS = ('drone', 'warrior', 'speed warrior')
W_TERMS = ('queen', 'workers', 'players', 'ne', 'end', 'wp')
# Default loss weights per --objective. 'wp' is the pretrained GRU's own loss (cv_wp.py ne+in+end: WP + intent_next 1
# (= 'players', the CE over all 10 slots) + next_event 0.3 + game_end 0.3).
OBJECTIVES = {'intent': dict(queen=1.0, workers=1.0, players=0.3, ne=0.3, end=0.1, wp=0.1),
              'wp': dict(queen=0.0, workers=0.0, players=1.0, ne=0.3, end=0.3, wp=1.0)}


def worker_form(seat):
    """(..., N_FLAG) seat flags -> form index (0 drone, 1 warrior, 2 speed warrior)."""
    w = seat[..., 3] > 0
    return (w.long() * (1 + (seat[..., 2] > 0).long())) if torch.is_tensor(seat) else w * (1 + (seat[..., 2] > 0))


class PlayerGRU(nn.Module):
    def __init__(self, base, n_q, n_w, d, n_scene=0, scene_dim=8, n_vg=0, vg_dim=4, seat_in=False, head=False,
                 head_hidden=128, d_w=None, w_dims=None, forms=False, anon_scene=False, n_ctx=SC.N_CTX):
        super().__init__()
        A = SC.N_ACT
        self.base = base
        d_w = d_w or d                     # worker embedding size ('+wdN'); queens keep d (the queen checkpoint's)
        self.d, self.d_w = d, d_w
        self.forms = forms
        assert not (forms and w_dims is not None), "'+forms' with '+ladder' is not supported"
        assert not forms or seat_in or head, "'+forms' needs the seat flags ('+seat' or '+head')"
        self.emb_q, self.emb_w = nn.Embedding(n_q, d), nn.Embedding(n_w * (N_FORM if forms else 1), d_w)
        self.anon_scene = anon_scene
        if anon_scene:   # '+anonsc': unknown workers get the unknown row plus an offset per scene x seat class (x form)
            assert n_scene > 0 and (seat_in or head) and w_dims is None, "'+anonsc' needs '+ctx' and '+seat'/'+head'"
            self.emb_wa = nn.Embedding(n_scene * 4 * (N_FORM if forms else 1), d_w)
            nn.init.zeros_(self.emb_wa.weight)
        self.ladder = w_dims is not None
        if self.ladder:   # '+ladder': worker i only uses its first w_dims[i] embedding numbers, the rest held at 0
            self.register_buffer('w_mask', (torch.arange(d_w)[None, :] < torch.as_tensor(w_dims)[:, None]).float())
        nn.init.normal_(self.emb_q.weight, std=0.1); nn.init.normal_(self.emb_w.weight, std=0.1)
        d_in = base.encoder.out_dim + RN.N_STEP_EXTRA
        self.proj = nn.Linear(2 * d + 8 * d_w, d_in, bias=False)   # columns in slot order (queen slots d wide)
        self.prior_q, self.prior_w = nn.Linear(d, A, bias=False), nn.Linear(d_w, A, bias=False)
        for l in (self.proj, self.prior_q, self.prior_w):
            nn.init.zeros_(l.weight)
        self.use_ctx = n_scene > 0
        self.use_time = self.use_ctx and n_vg > 0
        if self.use_ctx:
            self.scene = nn.Embedding(n_scene, scene_dim)
            nn.init.normal_(self.scene.weight, std=0.1)
            w = n_ctx + scene_dim
            self.register_buffer('ctx_swap', torch.as_tensor(np.roll(np.arange(n_ctx), n_ctx // 2)))
            if self.use_time:
                self.vg = nn.Embedding(n_vg, vg_dim)
                nn.init.normal_(self.vg.weight, std=0.1)
                w += 1 + vg_dim
            self.ctx_proj = nn.Linear(w, d_in, bias=False)
            self.ctx_prior_q, self.ctx_prior_w = nn.Linear(w, A, bias=False), nn.Linear(w, A, bias=False)
            for l in (self.ctx_proj, self.ctx_prior_q, self.ctx_prior_w):
                nn.init.zeros_(l.weight)
        self.register_buffer('is_q', torch.as_tensor(ROLE == 0))
        self.seat_in, self.use_head = seat_in, head
        if seat_in:   # '+seat': each worker seat's flags and seat class into the GRU input
            self.seat_proj = nn.Linear(8 * (N_FLAG + 4), d_in, bias=False)
            nn.init.zeros_(self.seat_proj.weight)
        if head:      # '+head': one worker head shared by all 8 seats: GRU state x (seat flags, class, team, player)
            H = base.head.in_features
            self.head_h = nn.Linear(H, head_hidden)
            self.head_u = nn.Linear(N_FLAG + 4 + 2 + d_w, head_hidden, bias=False)
            self.head_out = nn.Linear(head_hidden, A)
            nn.init.zeros_(self.head_out.weight); nn.init.zeros_(self.head_out.bias)
            self.register_buffer('w_team', F.one_hot(torch.as_tensor(W_TEAM), 2).float())

    def new_params(self):
        return [p for n, p in self.named_parameters() if not n.startswith('base.')]

    def embed(self, P, seat=None, scene=None, wcls=None):
        """(n, 10) indices -> queen embeddings (n, 2, d) of slots 0, 5 and worker embeddings (n, 8, d_w). '+forms':
        each worker's embedding for its form in that state (seat: (n, 8, N_FLAG) flags). '+anonsc': unknown workers
        (index 0) also get the offset for the game's scene and their seat class (wcls, (n, 8)), per form with '+forms'."""
        Pw = P[:, WSLOT]
        form = worker_form(seat) if self.forms else None
        Ew = self.emb_w(Pw * N_FORM + form) if self.forms else self.emb_w(Pw)
        if self.ladder:
            Ew = Ew * self.w_mask[Pw]
        if self.anon_scene:
            ia = scene[:, None] * 4 + wcls
            if self.forms:
                ia = ia * N_FORM + form
            Ew = Ew + (Pw == 0).unsqueeze(-1).to(Ew.dtype) * self.emb_wa(ia)
        return self.emb_q(P[:, QSLOT]), Ew

    def flat(self, Eq, Ew):
        """(n, 2 d + 8 d_w) in slot order: queen 0, blue workers, queen 5, gold workers."""
        return torch.cat([Eq[:, 0], Ew[:, :4].flatten(1), Eq[:, 1], Ew[:, 4:].flatten(1)], 1)

    def seat_features(self, seat, wcls):
        """(n, 8, N_FLAG) flags and (n, 8) seat classes -> (n, 8, N_FLAG + 4)."""
        return torch.cat([seat, F.one_hot(wcls, 4).float()], -1)

    def forward(self, x, extra, lens, P, ctx=None, scene=None, era=None, vg=None, seat=None, wcls=None):
        m = self.base
        Eq, Ew = self.embed(P, seat, scene, wcls)
        z = torch.cat([m.encoder(x), extra], 1) + self.proj(self.flat(Eq, Ew))
        if self.seat_in or self.use_head:
            sf = self.seat_features(seat, wcls)
        if self.seat_in:
            z = z + self.seat_proj(sf.flatten(1))
        if self.use_ctx:
            s = self.scene(scene)
            if self.use_time:
                s = torch.cat([s, ((era - SC.ERA_MID) / SC.ERA_SCALE)[:, None], self.vg(vg)], 1)
            cb, cg = torch.cat([ctx, s], 1), torch.cat([ctx[:, self.ctx_swap], s], 1)
            z = z + self.ctx_proj(cb)
        packed = pack_padded_sequence(RN.to_padded(z, lens), torch.as_tensor(lens), batch_first=True,
                                      enforce_sorted=False)
        for i, g in enumerate(m.gru):
            if i:
                packed = PackedSequence(m.drop(packed.data), packed.batch_sizes, packed.sorted_indices,
                                        packed.unsorted_indices)
            packed, _ = g(packed)
        out, _ = pad_packed_sequence(packed, batch_first=True)
        h = RN.from_padded(out, lens)
        hd = m.drop(h)
        intent = m.intent(hd).view(-1, N_PLAYERS, SC.N_ACT)
        pq, pw = self.prior_q(Eq), self.prior_w(Ew)                                   # (n, 2, A), (n, 8, A)
        pri = torch.cat([pq[:, :1], pw[:, :4], pq[:, 1:], pw[:, 4:]], 1)
        if self.use_ctx:
            cq = torch.stack([self.ctx_prior_q(cb), self.ctx_prior_q(cg)], 1)     # (n, team, A)
            cw = torch.stack([self.ctx_prior_w(cb), self.ctx_prior_w(cg)], 1)
            t = torch.as_tensor(TEAM, device=h.device)
            pri = pri + torch.where(self.is_q[None, :, None], cq[:, t], cw[:, t])
        if self.use_head:
            u = torch.cat([sf, self.w_team.expand(len(sf), -1, -1), Ew], -1)
            hw = self.head_out(F.gelu(self.head_h(hd)[:, None, :] + self.head_u(u)))      # (n, 8, A)
            pri = pri + torch.zeros_like(pri).index_copy(1, torch.as_tensor(WSLOT, device=h.device), hw)
        return dict(wp=m.head(hd).squeeze(-1), intent=intent + pri, ev=m.ne[0](hd), dtb=m.ne[1](hd), end=m.end(hd))


class Players:
    """Per-game user ids in slot order (n_games, 10; -1 unknown) and per-fold vocabularies."""

    def __init__(self, pool, cache):
        W = np.load(os.path.join(cache, SC.SPLIT, 'workers.npy'))
        self.U = np.full((len(pool.L), N_PLAYERS), -1, np.int64)
        self.U[:, 0], self.U[:, 5], self.U[:, WSLOT] = pool.qb, pool.qg, W
        self.off = pool.off
        p = os.path.join(cache, SC.SPLIT, 'seat_state.npy')
        self.S = np.load(p, mmap_mode='r') if os.path.exists(p) else None     # build_seat_state.py

    def batch_seat(self, idx, n):
        """Per state: worker-seat flags (n, 8, N_FLAG) float and seat classes (n, 8), swapped like the slots."""
        base = idx % n
        order = np.argsort(base, kind='stable')
        S = np.empty((len(idx), 8, N_FLAG), np.int8); S[order] = self.S[base[order]]
        cls = np.tile(W_CLASS, (len(idx), 1))
        sw = idx >= n
        S[sw] = S[sw][:, WCOL_SWAP]; cls[sw] = W_CLASS[WCOL_SWAP]
        return torch.as_tensor(S, dtype=torch.float32), torch.as_tensor(cls)

    def vocab(self, games, role, min_games):
        cols = np.flatnonzero(ROLE == role)
        u, c = np.unique(self.U[np.ix_(games, cols)], return_counts=True)
        keep = (u >= 0) & (c >= min_games)
        return {int(x): i + 1 for i, x in enumerate(u[keep])}, dict(zip(u[keep].tolist(), c[keep].tolist()))

    def indices(self, vq, vw):
        """(n_games, 10) embedding indices (0 unknown)."""
        I = np.zeros(self.U.shape, np.int64)
        for j in range(N_PLAYERS):
            v = vq if ROLE[j] == 0 else vw
            I[:, j] = [v.get(int(u), 0) for u in self.U[:, j]]
        return I

    def batch(self, I, idx, n, mask_roles=(), emb_dropout=0.0, rng=None, lens=None):
        """Per state (row idx; >= n: team-swapped): the (n_states, 10) indices; roles in mask_roles hidden; with
        dropout, each player hidden for a whole game (needs lens)."""
        g = np.searchsorted(self.off, idx % n, side='right') - 1
        P = I[g]
        sw = idx >= n
        P[sw] = P[sw][:, SLOT_SWAP]
        for r in mask_roles:
            P[:, ROLE == r] = 0
        if emb_dropout:
            hide = rng.random((len(lens), N_PLAYERS)) < emb_dropout
            P[np.repeat(hide, lens, axis=0)] = 0
        return torch.as_tensor(P)


def masked_roles(who):
    return {'anon': (0, 1), 'q': (1,), 'w': (0,), 'qw': ()}[who]


def parse_cfg(cfg):
    """(who, ctx, time, seat, head). '+seat': worker seat states into the GRU input; '+head': the shared worker head (seat states on the output side); '+wdN': worker embedding size N
    (cfg_wd)."""
    parts = [p for p in cfg.split('+') if not re.fullmatch(r'wd\d+|mw\d+|ladder|forms|anonsc', p)]
    assert parts[0] in WHO and set(parts[1:]) <= {'ctx', 'time', 'seat', 'head'}, cfg
    assert 'time' not in parts or 'ctx' in parts, cfg
    return parts[0], 'ctx' in parts, 'time' in parts, 'seat' in parts, 'head' in parts


def cfg_mw(cfg, default):
    """Worker vocabulary threshold: N for a '+mwN' config (workers with >= N seat-games get an embedding), else
    default (--min-games)."""
    m = re.search(r'\+mw(\d+)', cfg)
    return int(m.group(1)) if m else default


def ladder_dims(games, d_w, base=20, first=2):
    """'+ladder': embedding numbers a worker with this many seat-games may use: first at base games, doubling with
    every doubling of games, up to d_w (d_w 16: 2 below 40, 4 below 80, 8 below 160, then 16)."""
    g = np.maximum(np.asarray(games, np.float64), base)
    return np.minimum(d_w, first * 2 ** np.floor(np.log2(g / base))).astype(np.int64)


def cfg_wd(cfg, default):
    """Worker embedding size: N for a '+wdN' config, else default (--emb-dim)."""
    m = re.search(r'\+wd(\d+)', cfg)
    return int(m.group(1)) if m else default


def model_inputs(model, pool, b, n, P, dev):
    args = [b['x'].to(dev), b['extra'].to(dev), b['lens'], P.to(dev)]
    if model.use_ctx:
        c, s = pool.batch_ctx(b['idx'], n)
        args += [c.to(dev), s.to(dev)]
        if model.use_time:
            e, v = pool.batch_time(b['idx'], n)
            args += [e.to(dev), v.to(dev)]
    kw = {}
    if model.seat_in or model.use_head:
        st, cl = pool.players.batch_seat(b['idx'], n)
        kw = dict(seat=st.to(dev), wcls=cl.to(dev))
    return args, kw


def losses(out, b, dev, a):
    nxt = b['int_next'].to(dev)
    ce = F.cross_entropy(out['intent'].reshape(-1, SC.N_ACT), nxt.reshape(-1).long(), reduction='none').view(-1, N_PLAYERS)
    terms = dict(queen=ce[:, QSLOT].mean(), workers=ce[:, WSLOT].mean(), players=ce.mean(),
                 ne=F.cross_entropy(out['ev'], b['ev'].to(dev)) + F.cross_entropy(out['dtb'], b['dtb'].to(dev)),
                 end=F.cross_entropy(out['end'], b['int_end'].to(dev)),
                 wp=F.binary_cross_entropy_with_logits(out['wp'], b['y'].to(dev)))
    total = (a.w_queen * terms['queen'] + a.w_workers * terms['workers'] + a.w_players * terms['players'] +
             a.w_ne * terms['ne'] + a.w_end * terms['end'] + a.w_wp * terms['wp'])
    return total, terms


def new_actions():
    """Indices of actions with no parent in the current set (intents_skdb/skdbr: bump_assist, snail_repel)."""
    return sorted(k for k, p in SC.PARENTS.items() if p is None)


@torch.no_grad()
def predict(model, games, pl, I, mask, pool, batch_games=128, p_new=None):
    """Per state of the view (games.rows order): next-action CE of all 10 slots (float16), the true actions, the WP
    logit (float32). p_new: a dict that gets 'p' (n, 10, len(new_actions())) float16, the predicted probability of
    each new action."""
    model.eval()
    dev = next(model.parameters()).device
    n = games.n
    vs = np.r_[0, np.cumsum(games.lengths)]                    # view position of each game's first state
    ce = np.zeros((vs[-1], N_PLAYERS), np.float16); act = np.zeros((vs[-1], N_PLAYERS), np.int8)
    wp = np.zeros(vs[-1], np.float32)
    new = new_actions() if p_new is not None else []
    if new:
        p_new['p'] = np.zeros((vs[-1], N_PLAYERS, len(new)), np.float16)
    order = np.argsort(games.lengths)
    for s in range(0, len(order), batch_games):
        gi = order[s:s + batch_games]
        b = games.batch(gi)
        pos = np.concatenate([vs[g] + np.arange(l) for g, l in zip(gi, b['lens'])])
        args, kw = model_inputs(model, pool, b, n, pl.batch(I, b['idx'], n, mask), dev)
        out = model(*args, **kw)
        nxt = b['int_next'].to(dev).long()
        c = F.cross_entropy(out['intent'].reshape(-1, SC.N_ACT), nxt.reshape(-1), reduction='none')
        ce[pos] = c.view(-1, N_PLAYERS).cpu().numpy(); act[pos] = nxt.cpu().numpy()
        wp[pos] = out['wp'].float().cpu().numpy()
        if new:
            p_new['p'][pos] = F.softmax(out['intent'].float(), -1)[..., new].cpu().numpy()
    return ce, act, wp


def bce(logit, y):
    return np.logaddexp(0, logit) - y * logit


def wp_score(logit, y):
    """WP log loss (nats x 1000, mean over states)."""
    return float(1000 * bce(logit.astype(np.float64), y).mean())


def es_score(ce, known):
    """Mean of the known-queen and the known-worker CE (nats x 1000)."""
    c = ce.astype(np.float32)
    return float(500 * (c[:, QSLOT][known[:, QSLOT]].mean() + c[:, WSLOT][known[:, WSLOT]].mean()))


def train(cfg, k, a, pool, pl, I, nq, nw, tr, es, w_dims=None, te=None):
    """te: also return the held-out WP logits of the model at step 0 (the pretrained GRU), as info['_wp0']."""
    seed = k if k >= 0 else SC.FOLDS
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    dev = device()
    base, info = SC.load_base(os.path.join(RUNS, a.init_tag, f'ne+in+end_f{max(k, 0)}.pt'), a, tr.states)
    who, use_ctx, use_time, seat, head = parse_cfg(cfg)
    if (seat or head) and pl.S is None:
        raise SystemExit('no seat_state.npy in the cache: run build_seat_state.py')
    model = PlayerGRU(base, nq, nw, a.emb_dim, pool.n_scene if use_ctx else 0, a.scene_dim,
                      pool.n_vg if use_time else 0, seat_in=seat, head=head, head_hidden=a.head_hidden,
                      d_w=cfg_wd(cfg, a.emb_dim), w_dims=w_dims, forms='+forms' in cfg,
                      anon_scene='+anonsc' in cfg, n_ctx=pool.n_ctx)
    model = model.to(dev)
    mask = masked_roles(who)
    groups = [{'params': list(model.base.parameters()), 'lr': a.lr},
              {'params': [p for nm, p in model.named_parameters() if not nm.startswith(('base.', 'head_'))],
               'lr': a.lr_emb, 'weight_decay': 0.0},
              {'params': [p for nm, p in model.named_parameters() if nm.startswith('head_')], 'lr': a.lr_head}]
    opt = torch.optim.AdamW([g for g in groups if g['params']], lr=a.lr, weight_decay=a.wd)
    print(f'  {cfg}: {sum(p.numel() for p in model.parameters()):,} trainable parameters', flush=True)
    steps_per_epoch = math.ceil(tr.size / a.batch_games)
    total = int(steps_per_epoch * a.epochs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    eval_steps = max(5, math.ceil(steps_per_epoch / a.evals_per_epoch))
    es_known = pl.batch(I, es.rows, es.n).numpy() > 0
    es_y = np.asarray(es.states.d['labels'], np.float64)[es.rows]
    t0, step, bad, hist = time.time(), 0, 0, []
    what = 'WP' if a.objective == 'wp' else 'CE'

    def score():
        ce, _, wp = predict(model, es, pl, I, mask, pool)
        return wp_score(wp, es_y) if a.objective == 'wp' else es_score(ce, es_known)

    wp0 = predict(model, te, pl, I, mask, pool)[2] if te is not None and te.G else None
    best = score(); best_state = {kk: t.detach().clone() for kk, t in model.state_dict().items()}
    hist.append((0, best))
    print(f'  {cfg} f{k} step 0 es {what} {best:.2f}', flush=True)
    for ep in range(math.ceil(a.epochs)):
        order = epoch_order(tr.size, seed, ep)
        for s in range(0, tr.size, a.batch_games):
            if step >= total:
                break
            b = tr.batch(order[s:s + a.batch_games])
            P = pl.batch(I, b['idx'], tr.n, mask, a.emb_dropout, rng, b['lens'])
            model.train()
            args, kw = model_inputs(model, pool, b, tr.n, P, dev)
            loss, terms = losses(model(*args, **kw), b, dev, a)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            if step % eval_steps == 0 or step == total:
                v = score(); hist.append((step, v))
                if v < best - 1e-3:
                    best, bad = v, 0
                    best_state = {kk: t.detach().clone() for kk, t in model.state_dict().items()}
                else:
                    bad += 1
                print(f'  {cfg} f{k} step {step}/{total} es {what} {v:.2f} (best {best:.2f}) '
                      + ' '.join(f'{kk} {float(t.detach()):.3f}' for kk, t in terms.items()) + f' {time.time() - t0:.0f}s',
                      flush=True)
                if bad >= a.patience:
                    break
        if bad >= a.patience or step >= total:
            break
    model.load_state_dict(best_state)
    return model, dict(cfg=cfg, fold=k, es_best=best, es_metric=what, steps=step, total=total, history=hist,
                       seconds=time.time() - t0, objective=a.objective,
                       weights={w: getattr(a, 'w_' + w) for w in W_TERMS}, lr=a.lr, lr_emb=a.lr_emb,
                       epochs=a.epochs, init_tag=a.init_tag, _wp0=wp0, intents=a.intents, actions=list(SC.ACTIONS), n_queens=nq - 1, n_workers=nw - 1,
                       emb_dim=a.emb_dim, emb_dim_w=cfg_wd(cfg, a.emb_dim),
                       min_games_w=cfg_mw(cfg, a.min_games), forms='+forms' in cfg, anon_scene='+anonsc' in cfg,
                       w_dims=None if w_dims is None else np.bincount(w_dims[1:], minlength=cfg_wd(cfg, a.emb_dim) + 1).tolist())


def form_states(pl, I, games, n_w, chunk=200_000):
    """'+forms': (n_w, N_FORM) training states each worker embedding row spent in each form (index 0: unknown)."""
    rows = np.concatenate([np.arange(pl.off[g], pl.off[g + 1]) for g in games])
    gi = np.repeat(np.arange(len(games)), np.diff(pl.off)[games])
    Iw = I[games][:, WSLOT]
    out = np.zeros(n_w * N_FORM, np.int64)
    for s in range(0, len(rows), chunk):
        r = rows[s:s + chunk]
        f = worker_form(np.asarray(pl.S[r[0]:r[-1] + 1])[r - r[0]])           # (n, 8)
        out += np.bincount((Iw[gi[s:s + chunk]] * N_FORM + f).ravel(), minlength=n_w * N_FORM)
    return out.reshape(n_w, N_FORM)


def run_fold(a, k, pool, pl):
    fk = a.context_file.rsplit('_f', 1)
    if len(fk) == 2 and fk[1].isdigit():     # fold-specific context (pregame logits fitted on that fold's training games)
        assert int(fk[1]) == k, f'--context-file {a.context_file} belongs to fold {fk[1]}, not fold {k}'
    tr_g, es_g, te_g = pool.fold(k)
    voc_g = pool.full_fold(k)[0] if hasattr(pool, 'full_fold') else tr_g   # smoke tests keep the full vocabulary
    vq, cq = pl.vocab(voc_g, 0, a.min_games)
    vw, cw = pl.vocab(voc_g, 1, a.min_games)
    I = pl.indices(vq, vw)
    d = run_dir(a.tag)
    todo = [c for c in a.configs.split(',') if not os.path.exists(os.path.join(d, f'{c}_f{k}.json'))]
    if not todo:
        return
    rows = np.concatenate([np.arange(pool.off[g], pool.off[g + 1]) for g in tr_g])
    states = M.TrainStates(a.cache, split=SC.SPLIT, rows=rows, features=a.features)
    tr = RN.Games(SC.SPLIT, None, swap=True, cache=a.cache, states=states, extras='lagged', games=tr_g, intents=a.intents)
    es = RN.Games(SC.SPLIT, None, cache=a.cache, extras='lagged', games=es_g, features=a.features, intents=a.intents)
    te = RN.Games(SC.SPLIT, None, cache=a.cache, extras='lagged', games=te_g, features=a.features, intents=a.intents)
    te_known = pl.batch(I, te.rows, te.n).numpy() > 0 if te.G else np.zeros((0, N_PLAYERS), bool)
    print(f'fold {k}: train {tr.G} games, es {es.G}, test {te.G}; {len(vq)} queens and {len(vw)} workers with '
          f'>= {a.min_games} games; test states known: queens {te_known[:, QSLOT].mean() if te.G else 0:.1%}, '
          f'workers {te_known[:, WSLOT].mean() if te.G else 0:.1%}', flush=True)
    vw0, cw0, I0, te_known0 = vw, cw, I, te_known
    for c in todo:
        print(f'== {c}_f{k}', flush=True)
        vw, cw, I, te_known = vw0, cw0, I0, te_known0
        if cfg_mw(c, a.min_games) != a.min_games:      # '+mwN': its own worker vocabulary
            vw, cw = pl.vocab(voc_g, 1, cfg_mw(c, a.min_games))
            I = pl.indices(vq, vw)
            te_known = pl.batch(I, te.rows, te.n).numpy() > 0 if te.G else te_known0
            print(f'  {c}: {len(vw)} workers with >= {cfg_mw(c, a.min_games)} games; test worker states known '
                  f'{te_known[:, WSLOT].mean() if te.G else 0:.1%}', flush=True)
        w_dims = None
        if '+ladder' in c:
            inv = {i: u for u, i in vw.items()}
            w_dims = np.r_[cfg_wd(c, a.emb_dim), ladder_dims([cw[inv[i]] for i in range(1, len(vw) + 1)], cfg_wd(c, a.emb_dim))]
            print(f'  {c}: ladder dims per worker ' + str(dict(zip(*np.unique(w_dims[1:], return_counts=True)))), flush=True)
        model, info = train(c, k, a, pool, pl, I, len(vq) + 1, len(vw) + 1, tr, es, w_dims=w_dims, te=te)
        wp0 = info.pop('_wp0')
        if te.G:
            pn = {}
            ce, act, wp = predict(model, te, pl, I, masked_roles(parse_cfg(c)[0]), pool, p_new=pn)
            y = np.asarray(te.states.d['labels'], np.float32)[te.rows]
            info.update(test_wp=wp_score(wp, y), test_wp_base=wp_score(wp0, y))
            print(f'  {c}_f{k} held-out WP {info["test_wp"]:.2f} mn (base GRU {info["test_wp_base"]:.2f})', flush=True)
            np.savez(os.path.join(d, f'{c}_f{k}.npz'), rows=te.rows, act=act, known=te_known, games=te_g, ce=ce,
                     wp=wp, wp0=wp0, y=y,
                     **({'p_new': pn['p'], 'new_actions': np.array([SC.ACTIONS[j] for j in new_actions()])} if pn else {}))
        json.dump(info, open(os.path.join(d, f'{c}_f{k}.json'), 'w'), indent=1)
        torch.save(RN.checkpoint(model, info), os.path.join(d, f'{c}_f{k}.pt'))
        if parse_cfg(c)[0] != 'anon':
            out = {}
            for nm, v, cnt, tab, pri in (('q', vq, cq, model.emb_q, model.prior_q), ('w', vw, cw, model.emb_w, model.prior_w)):
                inv = {i: u for u, i in v.items()}
                E = tab.weight.detach().cpu().numpy()
                if nm == 'w' and getattr(model, 'ladder', False):
                    E = E * model.w_mask.cpu().numpy()
                if nm == 'w' and getattr(model, 'forms', False):   # (n_w, forms * d_w): drone | warrior | speed warrior
                    out['w_emb_forms'] = E.reshape(-1, N_FORM, E.shape[1])
                    out['w_form_states'] = form_states(pl, I, tr_g, len(out['w_emb_forms']))
                    E = E.reshape(-1, N_FORM * E.shape[1])
                out.update({f'{nm}_emb': E, f'{nm}_user_id': np.array([inv.get(i, -1) for i in range(len(E))]),
                            f'{nm}_games': np.array([cnt.get(inv.get(i, -1), 0) for i in range(len(E))]),
                            f'{nm}_prior': pri.weight.detach().cpu().numpy()})
            if getattr(model, 'anon_scene', False):   # (n_scene, 4 seat classes[, forms], d_w) unknown-worker offsets
                Wa = model.emb_wa.weight.detach().cpu().numpy()
                out['w_anon'] = Wa.reshape(pool.n_scene, 4, *((N_FORM,) if model.forms else ()), Wa.shape[1])
            np.savez(os.path.join(d, f"emb_{c.replace('+', '_')}_f{k}.npz"), **out)


def report(a, pool):
    """Normalized CE by role on held-out games; identity gains between configs with the same context."""
    d = os.path.join(RUNS, a.tag)
    lines = [f'{a.tag}: held-out next-action normalized CE (CE / entropy of the role\'s base-rate action mix). '
             'Queens / workers known: slots whose player has an embedding. Differences: points of NCE (x 100), '
             'paired game bootstrap 95%.', '']
    out = {}
    cfgs = sorted({f.rsplit('_f', 1)[0] for f in os.listdir(d) if f.endswith('.npz') and not f.startswith('emb')},
                  key=lambda c: (c.count('+'), WHO.index(c.split('+')[0]), c)) if os.path.isdir(d) else []
    for k in range(SC.FOLDS):
        Z = {c: dict(np.load(os.path.join(d, f'{c}_f{k}.npz'))) for c in cfgs if os.path.exists(os.path.join(d, f'{c}_f{k}.npz'))}
        if not Z:
            continue
        z0 = next(iter(Z.values()))
        known, act, rows = z0['known'], z0['act'], z0['rows']
        groups = {'queens known': (QSLOT, known[:, QSLOT]), 'workers known': (WSLOT, known[:, WSLOT]),
                  'workers all': (WSLOT, np.ones_like(known[:, WSLOT]))}
        H = {g: SC.base_entropy(act[:, s][m]) for g, (s, m) in groups.items()}
        CE = {c: {g: float(z['ce'][:, s].astype(np.float32)[m].mean()) for g, (s, m) in groups.items()} for c, z in Z.items()}
        o = out[k] = dict(entropy=H, nce={c: {g: v / H[g] for g, v in r.items()} for c, r in CE.items()}, gain={})
        lines.append(f'fold {k}: base-rate entropy ' + ', '.join(f'{g} {h:.4f}' for g, h in H.items()) +
                     f'; known share: queen slots {known[:, QSLOT].mean():.1%}, worker slots {known[:, WSLOT].mean():.1%}')
        lines.append('  ' + ' ' * 24 + ''.join(f'{g:>16s}' for g in groups))
        for c in Z:
            lines.append(f'  {c:24s}' + ''.join(f'{o["nce"][c][g]:16.4f}' for g in groups))
        ctx = lambda c: c[len(c.split('+')[0]):]
        pairs = [(f'{x}{s}', f'{y}{s}') for s in {ctx(c) for c in Z} for x, y in
                 (('q', 'anon'), ('w', 'anon'), ('qw', 'anon'), ('qw', 'q'), ('qw', 'w'))]
        pairs += [(c, c[:-len(x)]) for c in Z for x in ('+head', '+seat') if c.endswith(x) and c[:-len(x)] in Z]
        pairs += [(c, re.sub(r'\+(wd|mw)\d+|\+ladder|\+forms|\+anonsc', '', c)) for c in Z if re.search(r'\+(wd|mw)\d+|\+ladder|\+forms|\+anonsc', c)]
        pairs += [(c, c.replace('+anonsc', '')) for c in Z if '+anonsc' in c]
        pairs += [(c, c.replace('+forms', '')) for c in Z if '+forms' in c and re.search(r'\+(wd|mw)\d+', c)]
        pairs += [(c, c.replace('+ladder', '')) for c in Z if '+ladder' in c and re.search(r'\+(wd|mw)\d+', c)]
        for c1, c0 in dict.fromkeys(pairs):
            if c1 not in Z or c0 not in Z:
                continue
            row = {}
            for g, (s, m) in groups.items():
                if not (np.isfinite(CE[c1][g]) and np.isfinite(CE[c0][g])):
                    continue
                dl = Z[c1]['ce'][:, s].astype(np.float32) - Z[c0]['ce'][:, s].astype(np.float32)
                ci = SC.boot(pool, rows, m, dl, 100 / H[g])
                row[g] = dict(d=100 * (CE[c1][g] - CE[c0][g]) / H[g], ci=ci)
            o['gain'][f'{c1} - {c0}'] = row
            lines.append(f'  {c1 + " - " + c0:42s}' + '  '.join(
                f'{g} {r["d"]:+.3f} [{r["ci"][0]:+.3f}, {r["ci"][1]:+.3f}]' for g, r in row.items()))
        lines.append('')
    wp_lines, out['wp'] = wp_report(a, pool, d, cfgs)
    lines += wp_lines
    txt = '\n'.join(lines)
    print(txt)
    open(os.path.join(HERE, f'results_{a.tag}.txt'), 'w').write(txt + '\n')
    json.dump(out, open(os.path.join(HERE, f'results_{a.tag}.json'), 'w'), indent=1)


def wp_report(a, pool, d, cfgs):
    """Held-out WP log loss (mn per state) of each config with saved WP logits, pooled over the folds every such
    config has: vs 'base' (the pretrained GRU at step 0) and between configs, paired game bootstrap 95%, with the
    delta per fold and per data source."""
    folds = [k for k in range(SC.FOLDS) if all(os.path.exists(os.path.join(d, f'{c}_f{k}.npz')) for c in cfgs)]
    Z = {k: {c: np.load(os.path.join(d, f'{c}_f{k}.npz')) for c in cfgs} for k in folds}
    cw = [c for c in cfgs if folds and all('wp' in Z[k][c].files for k in folds)]
    if not cw:
        return [], {}
    rows = np.concatenate([Z[k][cw[0]]['rows'] for k in folds])
    y = np.concatenate([Z[k][cw[0]]['y'] for k in folds]).astype(np.float64)
    fk = np.concatenate([np.full(len(Z[k][cw[0]]['rows']), k) for k in folds])
    loss = {'base': bce(np.concatenate([Z[k][cw[0]]['wp0'] for k in folds]).astype(np.float64), y)}
    for c in cw:
        loss[c] = bce(np.concatenate([Z[k][c]['wp'] for k in folds]).astype(np.float64), y)
    sp = os.path.join(a.cache, SC.SPLIT, 'source.npy')                     # per game
    src = (np.load(sp)[np.searchsorted(pool.off, rows, side='right') - 1] if os.path.exists(sp)
           else np.zeros(len(rows), np.int64))
    names = json.load(open(os.path.join(a.cache, 'meta.json'))).get('sources_order', [])
    one = np.ones((len(rows), 1), bool)
    lines = [f'Held-out WP log loss, mn per state (folds {folds}, {len(rows):,} states). base = the pretrained GRU '
             f'({a.init_tag}) the configs start from. Deltas: paired game bootstrap 95%; per fold; per source.']
    out = {'folds': folds, 'states': int(len(rows)), 'mn': {}, 'delta': {}}
    for c, L in loss.items():
        out['mn'][c] = float(1000 * L.mean())
        lines.append(f'  {c:44s}{out["mn"][c]:9.2f}')

    def delta(c1, c0):
        dl = loss[c1] - loss[c0]
        r = dict(d=float(1000 * dl.mean()), ci=SC.boot(pool, rows, one, dl[:, None], 1000),
                 fold={int(k): float(1000 * dl[fk == k].mean()) for k in folds},
                 source={(names[s] if s < len(names) else str(s)): float(1000 * dl[src == s].mean()) for s in np.unique(src)})
        out['delta'][f'{c1} - {c0}'] = r
        lines.append(f'  {c1 + " - " + c0:56s}{r["d"]:+7.2f} [{r["ci"][0]:+.2f}, {r["ci"][1]:+.2f}]   per fold '
                     + ' '.join(f'{k}:{v:+.2f}' for k, v in r['fold'].items()) + '   by source '
                     + ' '.join(f'{k}:{v:+.2f}' for k, v in r['source'].items()))

    for c in cw:
        delta(c, 'base')
    ctx = lambda c: c[len(c.split('+')[0]):]
    for c1 in cw:
        for c0 in cw:
            if c1 != c0 and ctx(c1) == ctx(c0) and (c0.split('+')[0], c1.split('+')[0]) in (
                    ('anon', 'q'), ('anon', 'w'), ('anon', 'qw'), ('q', 'qw'), ('w', 'qw')):
                delta(c1, c0)
            elif c0 == 'anon' and c1.startswith('anon+'):
                delta(c1, c0)   # what the context adds with nobody known
    lines.append('')
    return lines, out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', default=os.path.join(HERE, 'cache_scale', 'queens'))
    ap.add_argument('--tag', required=True)
    ap.add_argument('--init-tag', default='cv_n200000_cont')
    ap.add_argument('--folds', default='0')
    ap.add_argument('--configs', default='anon+ctx+time,q+ctx+time,w+ctx+time,qw+ctx+time')
    ap.add_argument('--features', default='features60_lag')
    ap.add_argument('--min-games', type=int, default=50)
    ap.add_argument('--emb-dim', type=int, default=16)
    ap.add_argument('--emb-dropout', type=float, default=0.15)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--lr-emb', type=float, default=3e-3)
    ap.add_argument('--wd', type=float, default=1e-6)
    ap.add_argument('--warmup', type=int, default=100)
    ap.add_argument('--epochs', type=float, default=2.0)
    ap.add_argument('--batch-games', type=int, default=256)
    ap.add_argument('--evals-per-epoch', type=int, default=4)
    ap.add_argument('--patience', type=int, default=3)
    ap.add_argument('--objective', default='intent', choices=tuple(OBJECTIVES),
                    help='default loss weights and early-stopping score (see the docstring)')
    for w in W_TERMS:
        ap.add_argument(f'--w-{w}', type=float, default=None,
                        help='loss weight; default: ' + ', '.join(f'{o} {v[w]}' for o, v in OBJECTIVES.items()))
    ap.add_argument('--scene-dim', type=int, default=8)
    ap.add_argument('--head-hidden', type=int, default=128)
    ap.add_argument('--lr-head', type=float, default=1e-3, help="'+head': the shared worker head")
    ap.add_argument('--intents', default='intents_skd', choices=tuple(SC.BI.ACTION_SETS))
    ap.add_argument('--context-file', default='context_t3')
    ap.add_argument('--limit-games', type=int, default=0, help='smoke test: use only the first N games of each split')
    ap.add_argument('--report-only', action='store_true')
    ap.add_argument('--hp-from', help='a search.json (best.hp: hyperparameters by argument name), e.g. state_seq/runs/'
                         'queens_search_ctx/search.json: take its best trial\'s hyperparameters')
    a = ap.parse_args(argv)
    SC.set_actions(a.intents)
    if a.hp_from:
        hp = json.load(open(a.hp_from))['best']['hp']
        for k, v in hp.items():
            if not (k.startswith('w_') and getattr(a, k, None) is not None):   # explicit --w-* flags win
                setattr(a, k, v)
        print(f'hyperparameters from {a.hp_from}:', hp, flush=True)
    for w in W_TERMS:
        if getattr(a, 'w_' + w) is None:
            setattr(a, 'w_' + w, OBJECTIVES[a.objective][w])
    print(f'objective {a.objective}; loss weights ' + ', '.join(f'{w} {getattr(a, "w_" + w)}' for w in W_TERMS), flush=True)
    return a


def main(argv=None):
    a = parse_args(argv)
    pool = SC.Pool(a.cache, a.context_file)
    if a.limit_games:
        f = pool.full_fold = pool.fold
        pool.fold = lambda k: tuple(x[:a.limit_games] for x in f(k))
    pl = Players(pool, a.cache)
    pool.players = pl
    if not a.report_only:
        for k in (int(x) for x in a.folds.split(',')):
            run_fold(a, k, pool, pl)
    report(a, pool)


if __name__ == '__main__':
    main()

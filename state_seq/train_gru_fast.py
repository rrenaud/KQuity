#!/usr/bin/env python3
"""Fast single-GPU (NVIDIA) trainer for the win-probability GRU: train_rnn arm 2a, 12x faster on an RTX 4090
(a 200K-game fold in 53 s instead of 650-680 s).

Same model, inputs and objective as cv_wp.py / train_rnn.py (2a, --extras lagged). What makes it fast, in order:

  padded, not packed    A left-to-right GRU's output at a valid step cannot depend on padding to its right, so
                        pack_padded_sequence is not needed. cuDNN's backward pass on packed batches is ~8x its forward.
  length buckets        Random batches of 256 games are only 26% real states once padded. Games are shuffled, cut into
                        pools of --pool batches, sorted by length within a pool, and cut into batches (~95% real).
  fixed-state batches   Batches hold a fixed number of padded cells, not of games, so the per-batch mean loss still
                        weights every state (nearly) equally even though a batch's games have similar lengths.
  two buckets a step    A step on games of a single length trains worse, so each step mixes --micro 2 length buckets.
  one cuDNN call        One 3-layer nn.GRU instead of three 1-layer ones (dropout must be 0, as in the tuned config).
  fp16 autocast         with a GradScaler. bf16 is slower than fp32 here: PyTorch 2.10's cuDNN path is not fast for it.
  data on the GPU       Features and targets live in GPU memory (~9 GB for 212K games); the team swap is done there.

Test log loss of fold 0 (game_id % 5) of cv_n200000, WP only, mean of 3 seeds (mn = milli-nats per state):
  train_rnn 568.23   --micro 1 569.10   --micro 1 --no-amp 569.08   --micro 2 568.48   --micro 4 568.50   --micro 8 568.33
So fp16 costs nothing and the default is about 0.25 mn worse than train_rnn; --micro 8 (139 s) closes most of that.

Checkpoints convert to and from train_rnn.SeqModel (to_seqmodel_state / from_seqmodel_state).

Holdout (always on): fold k's games (game_id % 5 == k) are only predicted. Every input indexed by a player, a team or
a cabinet session is online: it comes only from visible games that ended before this game, so no held-out game and no
later game enters any other game's input. The model weights, input standardizers and the inputs' few
hyperparameters are still fitted on all of the fold's training games. Run names end in @online.
--folds full trains one model on every game (inputs built with nothing held out: the *_f5.npz files of
scripts/prep_online.sh 5, as game_id % 5 is never 5). There is no test set: the run keeps the usual 10% early-stopping
games, saves the weights and info, and its npz holds no predictions. Run names end in _full_s<seed>.

Memory across games (--memory, see SESSION_MEMORY.md) adds a slow per-cabinet state built from the previous games
(session_memory.STRICT_FOLD = k: fold-k games are left out of every history chain).
History attention (--hist-attn map, session_memory.HistoryAttention): each seat attends over its own earlier games in
the session, keyed by same map as this game, same-match log-odds and age; blue - gold read-out (8) as per-step input.
Pregame inputs (--pregame, comma list of arms, each a '+' list of columns of <cache>/all/pregame_online_f<k>.npz from
online_ridge.py: oridge = stats + per-player strengths + tournament team terms, oridge_noteam = without the team terms)
append those per-game logits (blue view, negated for the team swap) to every step's input.
Player stats (--rates, comma list of arms; <cache>/all/player_rates_online_f<k>.npz from build_player_rates.py: each
known player's shrunk rates from their earlier visible games, with running population rates; standardized on the
fold's training seats, unknown seats 0):
  team    the blue - gold team sums (queen rates + summed worker rates, 101 numbers) as per-step inputs
  attn, attn-team  one token per seat (the role's rates network, or a learned unknown-queen / unknown-worker token
          without a login), 2 pre-norm attention blocks (width 32, 4 heads, a learned bias per head for same-team and
          opposing-team pairs; attn-team: same-team pairs only), then blue - gold sums of an 8-wide read-out as per-step
          inputs. Symmetric in the teams, so the team swap negates it exactly.
  attn-or  attn with three more columns per seat from online_ridge.py (online_ridge_online_f<k>.npz): the player's
          online ridge strength mean and sd before the game and log1p(updates seen).
Late fusion (--late, comma list of arms, each a '+' list of pregame_online_f<k>.npz columns, or none): those per-game
logits are added to the output, each times a gate softplus(w . h_t + c) (w = 0 and c = log(e - 1) at the start, so the
model begins at the pregame logit and learns how fast to fade it): logit_t = head(h_t) + sum_j gate_j(h_t) * z_j.

Time to the end (aux terms time_end, time_end_win): the time from the last event the model has seen (ts_{t-1}, the
lagged clock it is given) to the game's victory event, in N_TB log-spaced bins (TB_EDGES, seconds), cross-entropy.
  time_end      one distribution over the bins.
  time_end_win  two, one for each winner (a 2 x N_TB head); only the actual winner's is scored in training. Its
                prediction of the time is the mixture of the two weighted by the model's own win probability. The team
                swap needs no extra handling: the winner index is the (swapped) label.
time_eval scores both on the held-out games: the mixture's (or the single head's) cross-entropy, the winner-conditional
cross-entropy, and the absolute error of the predicted mean time, per game.

Seat order: the ten player slots of the intent targets and of the session memory are seat roles (seat_roles.py), so a slot
means the same seat habits for both teams and the team swap maps each role to itself. The target files are in pid slots;
batch() reorders them with the session table's gold_on_left. Run names end in @role (runs without it used pid slots).

usage: python state_seq/train_gru_fast.py --cache state_seq/cache_scale/cv_n200000 --tag fast_n200000 --folds 0
           [--configs control=,ne+in+end=next_event:0.3+intent_next:1+game_end:0.3]
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO); sys.path.insert(0, HERE)
import build_events as BE  # noqa: E402
TB_EDGES = np.geomspace(1.0, 512.0, 19)        # seconds; bin 0 is < 1 s, bin 19 is > 512 s
N_TB = len(TB_EDGES) + 1
TB_MID = np.r_[0.5, np.sqrt(TB_EDGES[:-1] * TB_EDGES[1:]), 700.0]   # bin centres for the predicted mean, seconds
import seat_roles  # noqa: E402
import session_memory as SM  # noqa: E402
from build_data import load_split  # noqa: E402
from build_intents import END_SWAP, K as N_ACT, N_END, N_PLAYERS  # noqa: E402
from train_mlp import run_dir, swap_of  # noqa: E402

HP = dict(hidden=512, layers=3, lr=0.0014272279614843807, wd=1e-6)  # best 2a of the 25K search (cv_wp.py's default)
SPLIT = 'all'


class GpuGames:
    """The whole pool on the GPU. Game g in [G, 2G) is the team swap of game g - G."""

    def __init__(self, cache, dev='cuda', aux=True, features='features'):
        from fast_materialize import SCREEN_WIDTH, SPEED_SNAIL_PPS
        from next_event import lagged_extras
        t = time.time()
        d = load_split(SPLIT, ['game_offsets', 'game_ids', 'labels', features], out=cache)
        evd, ind = (os.path.join(cache, SPLIT, x) for x in ('events', 'intents'))
        ev = {k: np.load(os.path.join(evd, k + '.npy')) for k in
              ('ev_dt', 'ev_dt_lag', 'ev_ts_prev') + (('ev_op', 'ev_team', 'ev_sub') if aux else ())}
        self.off_np = np.asarray(d['game_offsets'])
        self.len_np = np.diff(self.off_np)
        self.G, self.n = len(self.len_np), int(self.off_np[-1])
        self.gid = np.asarray(d['game_ids'][self.off_np[:-1]]).astype(np.int64)
        self.y_np = np.asarray(d['labels'])
        self.dev = dev
        X = np.array(d[features], np.float32)
        # lagged inputs only: the snail is moved back to the previous event's time, as train_rnn.Games.batch
        X[:, 49] -= ev['ev_dt'].astype(np.float32) * X[:, 50] * (SPEED_SNAIL_PPS / SCREEN_WIDTH)
        to = lambda a: torch.as_tensor(a).to(dev)  # noqa: E731
        self.x, self.e = to(X), to(lagged_extras(ev['ev_dt_lag'], ev['ev_ts_prev']))
        del X
        self.y, self.off, self.len = to(self.y_np.copy()), to(self.off_np.copy()), to(self.len_np.copy())
        perm, sign = swap_of(self.x.shape[1])
        self.perm, self.sign = to(perm), to(sign)
        self.aux = aux
        if aux:
            tab = BE.load_class_table()
            self.cls = to(BE.classes_of(ev['ev_op'], ev['ev_team'], ev['ev_sub'], tab).astype(np.uint8))
            self.dtb = to(BE.dt_bucket(ev['ev_dt']).astype(np.uint8))
            self.cperm, self.C = to(BE.swap_class_perm(tab)), len(tab['classes'])
            self.act = to(np.load(os.path.join(ind, 'int_next.npy')))
            self.end = to(np.load(os.path.join(ind, 'int_end.npy')))
            self.end_swap = to(END_SWAP)
            ts = np.load(os.path.join(cache, SPLIT, 'timestamps.npy'))       # seconds since the game start
            rem = np.repeat(ts[self.off_np[1:] - 1], self.len_np) - np.asarray(ev['ev_ts_prev'], np.float64)
            self.rem_np = np.maximum(rem, 0.0).astype(np.float32)
            self.tbin = to(np.searchsorted(TB_EDGES, self.rem_np, side='right').astype(np.uint8))
            self.rem = to(self.rem_np)
            # slots[gold_on_left, swapped, j]: the pid slot whose player is in role slot j of the (swapped) game
            P = seat_roles.ROLE_FROM_PID_SLOT
            self.slots = to(np.stack([P, P[:, seat_roles.SLOT_SWAP]], 1))
            self.gol = to(SM.gold_on_left(self.gid).astype(np.int64))
        self.pre = None
        self.rates = None
        self.late = None
        print(f'{self.G} games, {self.n} states on {dev} in {time.time() - t:.0f}s', flush=True)

    def set_rates(self, cache, k, tr, oridge=False):
        """Per-seat player rates (build_player_rates.py: player_rates_online_f<k>.npz), standardized on training games
        tr's known seats. oridge: append online_ridge_online_f<k>.npz's per-seat strength mean, sd and log1p(updates
        seen)."""
        z = dict(np.load(os.path.join(cache, SPLIT, f'player_rates_online_f{k}.npz')))
        assert (z['gid'] == self.gid).all()
        if oridge:
            o = np.load(os.path.join(cache, SPLIT, f'online_ridge_online_f{k}.npz'))
            assert (o['gid'] == self.gid).all() and int(o['fold']) == k
            extra = np.stack([o['u'], o['sd'], np.log1p(o['n_seen'])], -1).astype(np.float32)   # (G, 10, 3)
            z['q'] = np.concatenate([z['q'], extra[:, [0, 5]]], -1)
            z['w'] = np.concatenate([z['w'], extra[:, [1, 2, 3, 4, 6, 7, 8, 9]]], -1)
        out = {}
        for r in ('q', 'w'):
            x, kn = z[r].astype(np.float32), z['known_' + r]
            kt = kn[tr]
            m, sd = x[tr][kt].mean(0), x[tr][kt].std(0) + 1e-6
            x = np.where(kn[..., None], (x - m) / sd, 0.0).astype(np.float32)
            out[r] = torch.as_tensor(x).to(self.dev); out['k' + r] = torch.as_tensor(kn.astype(np.float32)).to(self.dev)
        self.rates = out
        return z['q'].shape[2], z['w'].shape[2]

    def pregame_logits(self, cache, k, cols):
        """(G, len(cols)) columns of pregame_online_f<k>.npz (online_ridge.py), or None for no columns."""
        if not cols:
            return None
        f = os.path.join(cache, SPLIT, f'pregame_online_f{k}.npz')
        z = np.load(f)
        assert int(z['fold']) == k and (z['gid'] == self.gid).all()
        names = list(z['names'])
        miss = [c for c in cols if c not in names]
        assert not miss, f'{miss} not in {f} (columns {names})'
        return torch.as_tensor(z['logit'][:, [names.index(c) for c in cols]].astype(np.float32)).to(self.dev)

    def batch(self, games, targets=True):
        """games: 1-D int64 array in [0, 2G). Time-major (T, B, ...) padded tensors; mask marks real states."""
        g = torch.as_tensor(games, device=self.dev)
        sw, g = g >= self.G, g % self.G
        ln = self.len[g]
        T = int(self.len_np[np.asarray(games) % self.G].max())
        t = torch.arange(T, device=self.dev)[:, None]
        mask = t < ln
        idx = self.off[g] + torch.minimum(t, ln - 1)
        x = self.x[idx]
        x = torch.where(sw[None, :, None], x[..., self.perm] * self.sign, x)
        y = self.y[idx].float()
        b = dict(g=g, sw=sw, idx=idx, mask=mask, x=x, e=self.e[idx], y=torch.where(sw, 1 - y, y))
        if self.pre is not None:
            p = self.pre[g]
            b['pre'] = torch.where(sw[:, None], -p, p)
        if self.late is not None:
            p = self.late[g]
            b['late'] = torch.where(sw[:, None], -p, p)
        if self.rates is not None:
            b.update({'r' + k: v[g] for k, v in self.rates.items()})
        if self.aux and targets:
            c, a, n = self.cls[idx].long(), self.act[idx].long(), self.end[idx].long()
            slot = self.slots[self.gol[g], sw.long()]
            b.update(cls=torch.where(sw, self.cperm[c], c), dtb=self.dtb[idx].long(),
                     act=a.gather(2, slot[None].expand(len(a), -1, -1)), end=torch.where(sw, self.end_swap[n], n),
                     tbin=self.tbin[idx].long(), rem=self.rem[idx])
        return b

    def standardizer(self, games, k=1_000_000, seed=0):
        """Mean / SD of the inputs over a sample of the games' states, original + swapped (train_mlp.build_encoder).
        train_mlp fits it before the snail correction; the difference is a sub-pixel shift of one column."""
        keep = np.zeros(self.G, bool); keep[games] = True
        rows = np.flatnonzero(np.repeat(keep, self.len_np))
        r = torch.as_tensor(np.random.default_rng(seed).choice(rows, min(k, len(rows)), replace=False), device=self.dev)
        X = self.x[r].double()
        X = torch.cat([X, X[:, self.perm] * self.sign])
        sd = X.std(0, unbiased=False)
        return X.mean(0).float(), torch.where(sd < 1e-6, torch.ones_like(sd), sd).float()


def batches(lengths, games, cells, pool, rng):
    """Length-bucketed batches: shuffle, sort within pools of `pool` batches, cut at `cells` padded cells, shuffle."""
    games = rng.permutation(games)
    per_pool = max(1, int(pool * cells / lengths[games % len(lengths)].mean()))
    out = []
    for s in range(0, len(games), per_pool):
        g = games[s:s + per_pool]
        g = g[np.argsort(lengths[g % len(lengths)], kind='stable')]
        out += cut(lengths[g % len(lengths)], g, cells)
    return [out[i] for i in rng.permutation(len(out))]


def cut(L, g, cells):
    """Cut length-sorted games g (lengths L, ascending) into runs whose padded size stays within cells."""
    out, s = [], 0
    for i in range(len(g)):
        if i > s and (i + 1 - s) * L[i] > cells:
            out.append(g[s:i]); s = i
    out.append(g[s:])
    return out


class SeatAttention(nn.Module):
    """Tokens per seat -> attention between seats (team-relative bias) -> blue - gold sum of a read-out."""

    def __init__(self, fq, fw, d=32, heads=4, blocks=2, d_out=8, within_team=False):
        super().__init__()
        self.enc_q, self.enc_w = (nn.Sequential(nn.Linear(f, d), nn.GELU(), nn.Linear(d, d)) for f in (fq, fw))
        self.unk = nn.Parameter(torch.zeros(2, d))           # unknown queen, unknown worker
        self.role = nn.Parameter(torch.randn(2, d) * 0.1)    # queen, worker
        self.h, self.within = heads, within_team
        self.blocks = nn.ModuleList(nn.ModuleDict(dict(n1=nn.LayerNorm(d), qkv=nn.Linear(d, 3 * d), o=nn.Linear(d, d),
                                                       n2=nn.LayerNorm(d), ff=nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(),
                                                                                            nn.Linear(2 * d, d))))
                                    for _ in range(blocks))
        self.bias = nn.Parameter(torch.zeros(blocks, heads, 2))   # [same team, other team]
        self.out = nn.Linear(d, d_out)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        team = torch.tensor([0, 1, 0, 0, 0, 0, 1, 1, 1, 1])  # token order: queen b, queen g, workers b x4, workers g x4
        self.register_buffer('team', team)
        self.register_buffer('same', (team[:, None] == team[None]).long())
        self.register_buffer('is_w', torch.tensor([0, 0, 1, 1, 1, 1, 1, 1, 1, 1]))

    def forward(self, b):
        kq, kw = b['rkq'][..., None], b['rkw'][..., None]
        tq = kq * self.enc_q(b['rq']) + (1 - kq) * self.unk[0]
        tw = kw * self.enc_w(b['rw']) + (1 - kw) * self.unk[1]
        x = torch.cat([tq, tw], 1) + self.role[self.is_w]      # (B, 10, d)
        B, T, d = x.shape; hd = d // self.h
        for i, blk in enumerate(self.blocks):
            q, k, v = blk['qkv'](blk['n1'](x)).view(B, T, 3, self.h, hd).permute(2, 0, 3, 1, 4)
            a = (q @ k.transpose(-1, -2)) / hd ** 0.5 + self.bias[i][:, self.same][None]   # (B, h, T, T)
            if self.within:
                a = a.masked_fill(self.same[None, None] == 0, float('-inf'))
            x = x + blk['o']((a.softmax(-1) @ v).transpose(1, 2).reshape(B, T, d))
            x = x + blk['ff'](blk['n2'](x))
        r = self.out(x)                                       # (B, 10, d_out)
        sign = 1 - 2 * self.team.to(r.dtype)                  # blue +1, gold -1
        return (r * sign[None, :, None]).sum(1)


class FastGRU(nn.Module):
    def __init__(self, mu, sd, hidden=512, layers=3, terms=None, n_cls=0, memory=None, n_pre=0, rates=None,
                 hist_attn=None, n_late=0):
        super().__init__()
        self.register_buffer('mu', mu); self.register_buffer('sd', sd)
        self.memory = memory
        self.n_pre = n_pre
        d_mem = memory.d_step if memory is not None else 0
        self.rates_mode, d_rt = None, 0
        if rates is not None:                      # (mode, n_q, n_w)
            self.rates_mode, fq, fw = rates
            if self.rates_mode == 'team':
                d_rt = fq + fw
            else:
                assert self.rates_mode.startswith('attn'), self.rates_mode
                self.seat_attn = SeatAttention(fq, fw, within_team=self.rates_mode == 'attn-team')
                d_rt = 8
        self.hist_attn = hist_attn
        d_ha = 8 if hist_attn is not None else 0
        self.gru = nn.GRU(len(mu) + 2 + d_mem + n_pre + d_rt + d_ha, hidden, layers)
        self.head = nn.Linear(hidden, 1)
        self.n_late = n_late
        if n_late:
            self.gate = nn.Linear(hidden, n_late)
            nn.init.zeros_(self.gate.weight); nn.init.constant_(self.gate.bias, float(np.log(np.e - 1)))
        terms = terms or {}
        self.ne = nn.ModuleList([nn.Linear(hidden, n_cls), nn.Linear(hidden, BE.N_DT)]) if 'next_event' in terms else None
        self.intent = nn.Linear(hidden, N_PLAYERS * N_ACT) if 'intent_next' in terms else None
        self.end = nn.Linear(hidden, N_END) if 'game_end' in terms else None
        self.tend = nn.Linear(hidden, N_TB) if 'time_end' in terms else None
        self.tendw = nn.Linear(hidden, 2 * N_TB) if 'time_end_win' in terms else None

    def forward(self, b):
        z = torch.cat([(b['x'] - self.mu) / self.sd, b['e']], -1)
        h0 = None
        if self.memory is not None:
            h0, step = self.memory(b)
            z = torch.cat([z, step.expand(len(z), -1, -1)], -1)
        if self.n_pre:
            z = torch.cat([z, b['pre'][None].expand(len(z), -1, -1).to(z.dtype)], -1)
        if self.hist_attn is not None:
            with torch.autocast('cuda', enabled=False):
                t = self.hist_attn(b['g'], b['sw'])
            z = torch.cat([z, t[None].expand(len(z), -1, -1).to(z.dtype)], -1)
        if self.rates_mode is not None and self.rates_mode.startswith('attn'):
            with torch.autocast('cuda', enabled=False):
                t = self.seat_attn({k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v
                                    for k, v in b.items() if k in ('rq', 'rw', 'rkq', 'rkw')})
            t = torch.where(b['sw'][:, None], -t, t)
            z = torch.cat([z, t[None].expand(len(z), -1, -1).to(z.dtype)], -1)
        if self.rates_mode == 'team':
            t = torch.cat([b['rq'][:, 0] - b['rq'][:, 1], b['rw'][:, :4].sum(1) - b['rw'][:, 4:].sum(1)], -1)
            t = torch.where(b['sw'][:, None], -t, t)
            z = torch.cat([z, t[None].expand(len(z), -1, -1).to(z.dtype)], -1)
        h, _ = self.gru(z, h0)
        out = self.head(h).squeeze(-1)
        if self.n_late:
            g = nn.functional.softplus(self.gate(h).float())
            out = out + (g * b['late'][None].float()).sum(-1)
        return out, h


def loss_fn(model, b, logit, h, terms):
    m = b['mask']
    loss = F.binary_cross_entropy_with_logits(logit[m].float(), b['y'][m])
    if terms:
        h = h[m]
        ce = lambda z, t: F.cross_entropy(z.float(), t)  # noqa: E731
        if 'next_event' in terms:
            loss = loss + terms['next_event'] * (ce(model.ne[0](h), b['cls'][m]) + ce(model.ne[1](h), b['dtb'][m]))
        if 'intent_next' in terms:
            loss = loss + terms['intent_next'] * ce(model.intent(h).view(-1, N_ACT), b['act'][m].reshape(-1))
        if 'game_end' in terms:
            loss = loss + terms['game_end'] * ce(model.end(h), b['end'][m])
        if 'time_end' in terms:
            loss = loss + terms['time_end'] * ce(model.tend(h), b['tbin'][m])
        if 'time_end_win' in terms:
            z = model.tendw(h).view(-1, 2, N_TB)
            zw = z.gather(1, b['y'][m].long()[:, None, None].expand(-1, 1, N_TB))[:, 0]   # the winner's head only
            loss = loss + terms['time_end_win'] * ce(zw, b['tbin'][m])
    return loss


@torch.no_grad()
def predict(model, data, games, amp=True, cells=400_000):
    """(state rows, logits) of the games, original orientation, in game order."""
    model.eval()
    games = np.asarray(games)
    order = games[np.argsort(data.len_np[games], kind='stable')]
    out = torch.full((data.n,), float('nan'), device=data.dev)
    for g in cut(data.len_np[order], order, cells):
        b = data.batch(g, targets=False)
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
            logit, _ = model(b)
        out[b['idx'][b['mask']]] = logit[b['mask']].float()
    rows = np.concatenate([np.arange(data.off_np[g], data.off_np[g + 1]) for g in games])
    return rows, out[torch.as_tensor(rows, device=data.dev)].cpu().numpy()


@torch.no_grad()
def intent_loss(model, data, games, amp=True, cells=400_000):
    """Next-action cross-entropy (nats) summed over each game's states, (games, 10 slots in the model's slot order)."""
    model.eval()
    games = np.asarray(games); order = games[np.argsort(data.len_np[games], kind='stable')]
    out = torch.zeros((data.G, N_PLAYERS), device=data.dev)
    for g in cut(data.len_np[order], order, cells):
        b = data.batch(g)
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
            _, h = model(b)
            z = model.intent(h)
        ce = F.cross_entropy(z.float().view(-1, N_ACT), b['act'].reshape(-1), reduction='none').view(b['act'].shape)
        out[b['g']] = (ce * b['mask'][..., None]).sum(0)
    return out[torch.as_tensor(games, device=data.dev)].cpu().numpy()


@torch.no_grad()
def time_eval(model, data, games, amp=True, cells=400_000):
    """Per game sums over its states (games, 3): cross-entropy (nats) of the predicted time-to-end distribution (for
    time_end_win the mixture of the two winners' by the model's win probability), the winner-conditional cross-entropy
    (= the first for time_end), and |predicted mean - actual| seconds."""
    model.eval()
    games = np.asarray(games); order = games[np.argsort(data.len_np[games], kind='stable')]
    out = torch.zeros((data.G, 3), device=data.dev, dtype=torch.float64)
    mid = torch.as_tensor(TB_MID, device=data.dev, dtype=torch.float32)
    for g in cut(data.len_np[order], order, cells):
        b = data.batch(g)
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
            logit, h = model(b)
            z = (model.tend if model.tend is not None else model.tendw)(h)
        t = b['tbin'][..., None]
        if model.tend is not None:
            lq = F.log_softmax(z.float(), -1)
            ce = -lq.gather(-1, t)[..., 0]; cc = ce
        else:
            l2 = F.log_softmax(z.float().view(*z.shape[:2], 2, N_TB), -1)               # (T, B, winner, bins)
            lw = torch.stack([F.logsigmoid(-logit.float()), F.logsigmoid(logit.float())], -1)   # log P(label 0 / 1)
            lq = torch.logsumexp(l2 + lw[..., None], -2)
            ce = -lq.gather(-1, t)[..., 0]
            lwin = l2.gather(2, b['y'].long()[..., None, None].expand(-1, -1, 1, N_TB))[:, :, 0]
            cc = -lwin.gather(-1, t)[..., 0]
        err = ((lq.exp() * mid).sum(-1) - b['rem']).abs()
        mk = b['mask'].double()
        out[b['g']] = torch.stack([(ce * mk).sum(0), (cc * mk).sum(0), (err * mk).sum(0)], -1)
    return out[torch.as_tensor(games, device=data.dev)].cpu().numpy()


def bce(z, y):
    z = np.asarray(z, np.float64)
    return np.logaddexp(0, z) - y * z


def train(model, data, tr, es, terms, a, seed, log=print):
    """Train on games tr (original + swapped), keep the snapshot with the best WP loss on es."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    both = np.r_[tr, tr + data.G]
    cells = int(a.batch_games * data.len_np[tr].mean() / 0.95)  # ~ the states of a random batch of batch_games games
    # a step = --micro length buckets drawn at random, so its gradient mixes game lengths like a random batch does
    plan = []
    for _ in range(a.epochs):
        bs = batches(data.len_np, both, cells // a.micro, a.pool * a.micro, rng)
        plan.append([bs[i:i + a.micro] for i in range(0, len(bs), a.micro)])
    total = sum(map(len, plan))
    decay = [p for n, p in model.named_parameters() if not n.startswith('memory.gate')]
    gate = [p for n, p in model.named_parameters() if n.startswith('memory.gate')]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=a.wd)] + ([dict(params=gate, weight_decay=0.0)] if gate else []),
                            lr=a.lr, fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler('cuda', enabled=a.amp)
    every = max(1, math.ceil(len(plan[0]) / a.evals_per_epoch))
    best, best_state, hist, step, t0, t_eval = float('inf'), None, [], 0, time.time(), 0.0
    run = torch.zeros((), device=data.dev); nrun = 0
    for ep, bs in enumerate(plan):
        for micro in bs:
            model.train()
            n_states = [int(data.len_np[g % data.G].sum()) for g in micro]
            for g, ns in zip(micro, n_states):
                b = data.batch(g, targets=bool(terms))
                with torch.autocast('cuda', dtype=torch.float16, enabled=a.amp):
                    logit, h = model(b)
                    loss = loss_fn(model, b, logit, h, terms) * (ns / sum(n_states))
                scaler.scale(loss).backward()
                run += loss.detach()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
            nrun += 1; step += 1
            if step % every == 0 or step == total:
                torch.cuda.synchronize(); te = time.time()
                rows, z = predict(model, data, es, a.amp, a.predict_cells)
                v = float(1000 * bce(z, data.y_np[rows]).mean())
                hist.append((step, v, float(run) / nrun)); run.zero_(); nrun = 0
                if v < best:
                    best = v; best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
                t_eval += time.time() - te
                log(f'  step {step}/{total} ep {ep} train {hist[-1][2]:.4f} es {v:.2f} (best {best:.2f}) '
                    f'{time.time() - t0:.0f}s (eval {t_eval:.0f}s)')
    model.load_state_dict(best_state)
    return dict(es_logloss=best, steps=step, seconds=time.time() - t0, eval_seconds=t_eval, history=hist,
                ms_per_step=1000 * (time.time() - t0 - t_eval) / step, scale=float(scaler.get_scale()))


def from_seqmodel_state(sd):
    """train_rnn.SeqModel (2a) state dict -> FastGRU state dict."""
    out = {}
    for k, v in sd.items():
        p = k.split('.')
        if p[0] == 'gru':
            k = f'gru.{p[2][:-1]}{p[1]}'  # gru.<layer>.weight_ih_l0 -> gru.weight_ih_l<layer>
        elif p[0] == 'encoder':
            k = p[1]
        out[k] = v
    return out


def to_seqmodel_state(sd):
    """Inverse of from_seqmodel_state (models without --memory)."""
    out = {}
    for k, v in sd.items():
        if k.startswith('gru.'):
            name, layer = k[4:].rsplit('_l', 1)
            k = f'gru.{layer}.{name}_l0'
        elif k in ('mu', 'sd'):
            k = 'encoder.' + k
        out[k] = v
    return out


def parse_terms(spec):
    out = {k: float(v) for k, v in (p.split(':') for p in spec.split('+') if p)}
    bad = set(out) - {'next_event', 'intent_next', 'game_end', 'time_end', 'time_end_win'}
    if bad:
        raise ValueError(f'unsupported auxiliaries {bad}')
    return out


def folds_of(data):
    """Fold of every game: game_id % 5 (as cv_wp.py), and the early-stopping share of the training games."""
    return data.gid % 5, (data.gid // 5) % 10 == 0


FULL = 5   # --folds full: game_id % 5 is never 5, so every input builder hides nothing


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--folds', default='0', help="comma list of held-out folds 0-4, or 'full' (no holdout)")
    ap.add_argument('--seeds', default='0')
    ap.add_argument('--configs', default='control=', help='name=aux spec, comma separated; empty spec = WP only')
    ap.add_argument('--memory', default='none', help='none, or a comma list of session_memory.py kinds: one arm each')
    ap.add_argument('--hist-attn', default='none', help='none, or a comma list of arms: map (HistoryAttention)')
    ap.add_argument('--rates', default='none', help='none, or a comma list of arms: team, attn, attn-team, attn-or '
                    '(see the docstring)')
    ap.add_argument('--pregame', default='none', help="none, or a comma list of arms, each a '+' list of "
                    'pregame_online_f<k>.npz columns (oridge, oridge_noteam)')
    ap.add_argument('--late', default='none', help="none, or a comma list of arms, each a '+' list of "
                    "pregame_online_f<k>.npz columns added to the output through a learned gate (late fusion)")
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--evals-per-epoch', type=int, default=4)
    ap.add_argument('--batch-games', type=int, default=256, help='average games per batch')
    ap.add_argument('--pool', type=int, default=48, help='batches per length-sorting pool')
    ap.add_argument('--micro', type=int, default=2, help='length buckets per optimizer step (same states per step)')
    ap.add_argument('--limit-games', type=int, default=0, help='smoke test: random subset of training games')
    ap.add_argument('--no-amp', dest='amp', action='store_false')
    ap.add_argument('--predict-cells', type=int, default=400_000,
                    help='padded cells per prediction batch; MIOpen (W7900) rejects GRU calls above ~200K: use 100000')
    for k, v in HP.items():
        ap.add_argument('--' + k, type=type(v), default=v)
    a = ap.parse_args(argv)
    if a.limit_games:
        a.tag += f'_limit{a.limit_games}'
    configs = dict(p.split('=', 1) for p in a.configs.split(','))
    data = GpuGames(a.cache, aux=any(configs.values()))
    fold, is_es = folds_of(data)
    d = run_dir(a.tag)
    now = lambda: subprocess.check_output(['date'], env={**os.environ, 'TZ': 'America/Los_Angeles'}, text=True).strip()  # noqa: E731
    git = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True, text=True).stdout.strip()
    for fk in a.folds.split(','):
        k = FULL if fk == 'full' else int(fk); lab = 'full' if k == FULL else f'f{k}'
        tr, es, te = (np.flatnonzero(m) for m in ((fold != k) & ~is_es, (fold != k) & is_es, fold == k))
        if a.limit_games:
            tr = np.random.default_rng(0).choice(tr, a.limit_games, replace=False)
        mu, sd = data.standardizer(tr)
        SM.STRICT_FOLD = k          # memory / history attention: fold-k games are never an earlier game of anything
        for mem, pre, rt, ha, lt in ((m, p, r, h, l) for l in a.late.split(',') for h in a.hist_attn.split(',')
                                     for r in a.rates.split(',') for p in a.pregame.split(',') for m in a.memory.split(',')):
            cols = [] if pre == 'none' else pre.split('+')
            data.pre = data.pregame_logits(a.cache, k, cols)
            lcols = [] if lt == 'none' else lt.split('+')
            data.late = data.pregame_logits(a.cache, k, lcols)
            rates = None if rt == 'none' else (rt, *data.set_rates(a.cache, k, tr, rt.endswith('-or')))
            for c, spec in configs.items():
                for seed in map(int, a.seeds.split(',')):
                    name = (f'{c}{"" if mem == "none" else "@" + mem}{"" if pre == "none" else "@pre-" + pre}'
                            f'{"" if rt == "none" else "@rates-" + rt}{"" if ha == "none" else "@hist-" + ha}'
                            f'{"" if lt == "none" else "@late-" + lt}@online@role_{lab}_s{seed}')
                    if os.path.exists(os.path.join(d, name + '.npz')):
                        continue
                    start = now()
                    print(f'== {name}: train {len(tr)}, early-stop {len(es)}, test {len(te)} games', flush=True)
                    torch.manual_seed(seed)
                    memory = None
                    if mem != 'none':
                        memory = SM.make(mem, a.cache, data, a.hidden, a.layers)
                    terms = parse_terms(spec)
                    model = FastGRU(mu, sd, a.hidden, a.layers, terms, getattr(data, 'C', 0), memory,
                                    n_pre=len(cols), rates=rates,
                                    hist_attn=None if ha == 'none' else SM.HistoryAttention(a.cache, data),
                                    n_late=len(lcols)).to(data.dev)
                    info = train(model, data, tr, es, terms, a, seed, lambda s: print(s, flush=True))
                    if len(te):
                        rows, z = predict(model, data, te, a.amp, a.predict_cells)
                        test_ll = float(1000 * bce(z, data.y_np[rows]).mean())
                    else:   # --folds full: nothing held out
                        rows, z, test_ll = np.zeros(0, np.int64), np.zeros(0, np.float32), None
                    info.update(test_logloss=test_ll, config=c, aux=spec, memory=mem, pregame=pre, rates=rt, hist_attn=ha, late=lt, holdout='online',
                                fold=k, seed=seed, args=vars(a), git=git, start=start, end=now(),
                                peak_gb=torch.cuda.max_memory_allocated() / 1e9)
                    print(f'   {name}: test {"none" if test_ll is None else f"{test_ll:.2f}"} mn, {info["seconds"]:.0f}s, '
                          f'{info["ms_per_step"]:.1f} ms/step, peak {info["peak_gb"]:.1f} GB', flush=True)
                    extra = {}
                    if model.intent is not None and len(te):
                        ce = intent_loss(model, data, te, a.amp, a.predict_cells)
                        extra = dict(intent_games=te, intent_ce=ce.astype(np.float32))
                        info['test_intent_ce'] = float(ce.sum() / (N_PLAYERS * data.len_np[te].sum()))
                    if (model.tend is not None or model.tendw is not None) and len(te):
                        tv = time_eval(model, data, te, a.amp, a.predict_cells)
                        extra.update(time_games=te, time_eval=tv.astype(np.float32))
                        ns = data.len_np[te].sum()
                        info.update(test_time_ce=float(tv[:, 0].sum() / ns), test_time_ce_cond=float(tv[:, 1].sum() / ns),
                                    test_time_mae_s=float(tv[:, 2].sum() / ns))
                        print(f'   time to end: ce {info["test_time_ce"]:.4f} (winner-conditional '
                              f'{info["test_time_ce_cond"]:.4f}) nats, mean abs error {info["test_time_mae_s"]:.1f} s', flush=True)
                    np.savez(os.path.join(d, name + '.npz'), rows=rows, logit=z, **extra)
                    json.dump(info, open(os.path.join(d, name + '.json'), 'w'), indent=1)
                    torch.save(dict(state_dict=model.state_dict(), info=info), os.path.join(d, name + '.pt'))


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    os._exit(0)

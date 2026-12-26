#!/usr/bin/env python3
"""Phase 2: recurrent models over each game's state sequence.

Step input: the phase-1 input encoding of the 52 features, plus log(dt since the previous state + 0.01)
and time since game start / 60 (dt of a game's first state is its time since start); --extras lagged uses the
previous event's times instead (step_extras). Batches are 256
whole games (original or swapped: game index g >= G is the swap of game g - G), run through a cuDNN GRU
with pack_padded_sequence. The loss is at every state, matching the per-state eval.

Arms:
  2a  GRU (2 layers, hidden 256) + linear head; BCE + the phase-1 auxiliary target (--aux, --aux-lambda)
      predicted from the GRU state.
  2b  residual on the teacher: logit = teacher_logit + g(h_t), g = Linear(H, H), SiLU, Linear(H, 1) with
      the last layer zero-initialized, so the model starts exactly at the teacher. BCE only.
  2c  the phase-1 MLP trunk (loaded from --trunk, fine-tuned) as the per-step encoder feeding the GRU,
      with the phase-1 auxiliary loss kept on the trunk.
  2d  2b with the out-of-fold teacher logit as the base (build_data.py --oof). On val and the eval
      splits the base is the mean of the 5 fold models.
  2e  2b on the CatBoost-60 (Nl90) base: nl90_logit_oof from build_nl90_base.py (each game from the
      models/catboost_nl90_cv fold that held it out; tournaments get the fold mean).

Training games longer than --max-len states are truncated to their first --max-len states (0 = never);
the number truncated is logged. Eval always runs full games.

usage:
  python state_seq/train_rnn.py --arms 2a,2b --input std --seeds 0,1,2 --aux 1c --aux-lambda 0.3
  python state_seq/train_rnn.py --arms 2c --trunk state_seq/runs/phase1_ple-t/1c_lam0.3_s{seed}.pt
"""
import argparse
import copy
import json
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
from build_data import CACHE, EVAL_SPLITS, load_split  # noqa: E402
import gru_fast as GF  # noqa: E402
from train_mlp import (MLP, AuxTarget, TrainStates, base_arm, build_encoder, device, train_loss,  # noqa: E402
                       epoch_order, run_dir)

N_STEP_EXTRA = 2


def step_extras(ts, off, mode='wp', events_dir=None):
    """(n, 2) per-state clock inputs.
    wp:      log(dt + 0.01) and t / 60 with t = ts_t, the time of the event the state precedes; dt of a game's first
             state = its time since start. Contains the next event's time: fine for win probability, a leak for
             next-event targets.
    lagged:  log(ts_{t-1} - ts_{t-2} + 0.01) and ts_{t-1} / 60 over the full event stream, from the build_events.py
             sidecar in events_dir (next_event.lagged_extras)."""
    if mode == 'lagged':
        return lagged_inputs(ts, off, events_dir)[0]
    if mode != 'wp':
        raise ValueError(mode)
    ts = np.asarray(ts, np.float32)
    prev = np.r_[np.float32(0), ts[:-1]]
    prev[off[:-1]] = 0
    dt = np.maximum(ts - prev, 0)
    return np.stack([np.log(dt + 0.01), ts / 60], 1).astype(np.float32)


def lagged_inputs(ts, off, events_dir):
    """(lagged extras (n, 2), dt = ts_t - ts_{t-1} (n,)) from the build_events.py sidecar in events_dir. A split
    without an aligned sidecar (tourn2026) falls back to the cache timestamps: exact except at each game's first
    kept row, whose previous event (at <= 5 s, not kept) is taken to be at min(ts, 5 s) with dt_lag 0."""
    from next_event import lagged_extras
    if events_dir is not None and os.path.isdir(events_dir):
        return (lagged_extras(np.load(os.path.join(events_dir, 'ev_dt_lag.npy')),
                              np.load(os.path.join(events_dir, 'ev_ts_prev.npy'))),
                np.load(os.path.join(events_dir, 'ev_dt.npy')).astype(np.float32))
    print(f'WARNING: {events_dir} missing; lagged inputs from cache timestamps (approximate at first rows)', flush=True)
    ts = np.asarray(ts, np.float64)
    prev = np.r_[0.0, ts[:-1]]
    first = off[:-1]
    prev[first] = np.minimum(ts[first], 5.0)
    dt = ts - prev
    lag = np.r_[0.0, dt[:-1]]
    lag[first] = 0.0
    return lagged_extras(lag, prev), dt.astype(np.float32)


class Games:
    """Game-level view of a split. With swap=True, game g in [G, 2G) is the swap of game g - G.
    games: optional subset of the split's game indices (a CV fold); game g of the view is split game games[g]."""

    def __init__(self, split, base_name='teacher_logit', swap=False, cache=CACHE, states=None, extras='wp', games=None,
                 features='features', intents='intents'):
        self.off = np.asarray(load_split(split, ['game_offsets'], out=cache)['game_offsets'])
        self.sel = np.arange(len(self.off) - 1) if games is None else np.asarray(games)
        self.G = len(self.sel)
        self.swap = swap
        self.size = 2 * self.G if swap else self.G
        self.lengths = np.diff(self.off)[self.sel]
        self.rows = np.concatenate([np.arange(self.off[b], self.off[b + 1]) for b in self.sel] or [np.zeros(0, np.int64)])  # states of the view
        if states is not None:  # train: virtual swaps through TrainStates
            self.states = states
        else:
            self.states = _PlainStates(load_split(split, out=cache), features)
        self.n = len(self.states.d['labels'])
        self.base_name = base_name
        evd = os.path.join(cache, split, 'events')
        self.lagged = extras == 'lagged'
        self.ev = None
        if self.lagged:
            # no input may carry ts_t: lagged clock, and the snail extrapolated to ts_{t-1} (next_event.py docstring)
            self.extras, self.dt = lagged_inputs(self.states.d['timestamps'], self.off, evd)
            if os.path.isdir(evd):
                import build_events as BE
                tab = BE.load_class_table()
                ev = {k: np.load(os.path.join(evd, k + '.npy')) for k in ('ev_op', 'ev_team', 'ev_sub', 'ev_dt')}
                self.ev = dict(cls=BE.classes_of(ev['ev_op'], ev['ev_team'], ev['ev_sub'], tab),
                               dtb=BE.dt_bucket(ev['ev_dt']), perm=BE.swap_class_perm(tab), C=len(tab['classes']))
            ind = os.path.join(cache, split, intents)  # 'intents_sk': build_speed_kills.py's 23 actions
            self.intents = None
            if os.path.isdir(ind):  # build_intents.py per-player targets
                self.intents = {k: np.load(os.path.join(ind, k + '.npy'), mmap_mode='r') for k in ('int_next', 'int_win', 'int_end')}
            # build_rates.py (next-minute per-player counts) and build_heat.py (next-10 s screen-cell counts)
            self.rates = self.heat = None
            rd, hd = os.path.join(cache, split, 'rates'), os.path.join(cache, split, 'heat')
            if os.path.isdir(rd):
                self.rates = {k: np.load(os.path.join(rd, k + '.npy'), mmap_mode='r') for k in ('rate_cnt', 'rate_expo', 'snail_d')}
            if os.path.isdir(hd):
                self.heat = {k: np.load(os.path.join(hd, k + '.npy'), mmap_mode='r') for k in ('heat_cnt', 'heat_expo')}
        else:
            self.extras = step_extras(self.states.d['timestamps'], self.off, extras, evd)

    def state_index(self, games, max_len=0):
        """Concatenated (virtual) state indices of the games, and each game's length after truncation."""
        idx, lens = [], []
        for g in games:
            b = self.sel[g % self.G]
            s, e = self.off[b], self.off[b + 1]
            if max_len:
                e = min(e, s + max_len)
            r = np.arange(s, e)
            idx.append(r + (self.n if g >= self.G else 0)); lens.append(e - s)
        return np.concatenate(idx), np.array(lens)

    def batch(self, games, max_len=0):
        idx, lens = self.state_index(games, max_len)
        x = self.states.features(idx)
        out = {}
        if self.lagged:
            from fast_materialize import SCREEN_WIDTH, SPEED_SNAIL_PPS
            x[:, 49] -= self.dt[idx % self.n] * x[:, 50] * (SPEED_SNAIL_PPS / SCREEN_WIDTH)  # sign-consistent under swap
            if self.ev is not None:
                c = self.ev['cls'][idx % self.n].copy()
                sw = idx >= self.n
                c[sw] = self.ev['perm'][c[sw]]
                out = dict(ev=torch.as_tensor(c), dtb=torch.as_tensor(self.ev['dtb'][idx % self.n]))
            if getattr(self, 'intents', None) is not None:
                from build_intents import END_SWAP, SLOT_SWAP
                for k, v in self.intents.items():
                    t = v[idx % self.n]
                    sw = idx >= self.n
                    t[sw] = END_SWAP[t[sw]] if k == 'int_end' else t[sw][:, SLOT_SWAP]
                    out[k] = torch.as_tensor(t.astype(np.int64))
            sw = idx >= self.n
            if getattr(self, 'rates', None) is not None:
                from build_intents import SLOT_SWAP
                c = np.asarray(self.rates['rate_cnt'][idx % self.n]); c[sw] = c[sw][:, SLOT_SWAP]
                sd = np.asarray(self.rates['snail_d'][idx % self.n]).copy(); sd[sw] = -sd[sw]
                out.update(rate_cnt=torch.as_tensor(c.astype(np.float32)), snail_d=torch.as_tensor(sd),
                           rate_expo=torch.as_tensor(np.asarray(self.rates['rate_expo'][idx % self.n])))
            if getattr(self, 'heat', None) is not None:
                c = np.asarray(self.heat['heat_cnt'][idx % self.n]); c[sw] = c[sw][..., ::-1]  # swap mirrors the screen
                out.update(heat_cnt=torch.as_tensor(np.ascontiguousarray(c).astype(np.float32)),
                           heat_expo=torch.as_tensor(np.asarray(self.heat['heat_expo'][idx % self.n])))
        return dict(idx=idx, lens=lens, x=torch.as_tensor(x), **out,
                    extra=torch.as_tensor(self.extras[idx % self.n]),
                    y=torch.as_tensor(self.states.labels(idx)),
                    base=torch.as_tensor(np.asarray(self.states.array(self.base_name, idx), np.float32))
                    if self.base_name else None)


class _PlainStates:
    def __init__(self, d, features='features'):
        self.d = d
        self.fkey = features

    def features(self, idx):
        return np.asarray(self.d[self.fkey][idx], np.float32)

    def labels(self, idx):
        return np.asarray(self.d['labels'][idx]).astype(np.float32)

    def array(self, name, idx):
        return np.asarray(self.d[name][idx])


def to_padded(flat, lens):
    """(N, d) states of B concatenated games -> (B, Lmax, d) zero-padded."""
    return nn.utils.rnn.pad_sequence(torch.split(flat, lens.tolist()), batch_first=True)


def from_padded(pad, lens):
    """Inverse of to_padded: valid positions in game-major order."""
    mask = torch.arange(pad.shape[1], device=pad.device)[None, :] < torch.as_tensor(lens, device=pad.device)[:, None]
    return pad[mask]


class SeqModel(nn.Module):
    def __init__(self, arm, encoder, hidden=256, layers=2, aux_dim=0, trunk=None, dropout=0.0):
        super().__init__()
        self.arm = arm
        self.drop = nn.Dropout(dropout)
        self.encoder = encoder
        self.trunk = trunk  # 2c: phase-1 MLP (encoder inside), its hidden layer feeds the GRU
        d_in = (trunk.hidden if trunk is not None else encoder.out_dim) + N_STEP_EXTRA
        # One single-layer GRU per layer, with our own dropout between them: nn.GRU's built-in inter-layer
        # dropout makes MIOpen JIT-compile a rocrand kernel, which fails on Beast (headers missing). Same math.
        self.gru = nn.ModuleList(nn.GRU(d_in if i == 0 else hidden, hidden, batch_first=True) for i in range(layers))
        if arm in ('2b', '2d', '2e'):
            self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))
            nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
        else:
            self.head = nn.Linear(hidden, 1)
        self.aux = nn.Linear(hidden, aux_dim) if (aux_dim and arm == '2a') else None
        self.ne = None  # next-event heads (event class, dt bucket), set by train_one for --aux next_event
        self.intent = None  # per-player intent head, set by train_one for --aux intent_next / intent_win / intent_end
        self.end = None  # game-end head (winner x condition), --aux intent_end
        self.rates = None  # next-minute per-player rate head, --aux rates
        self.snail = None  # next-minute snail displacement head, --aux snail
        self.heat = None  # next-10 s screen-cell heat head, --aux heat

    def forward(self, x, extra, lens, base=None):
        trunk_aux = None
        if self.trunk is not None:
            _, trunk_aux, h0 = self.trunk(x)
        else:
            h0 = self.encoder(x)
        z = to_padded(torch.cat([h0, extra], 1), lens)
        packed = pack_padded_sequence(z, torch.as_tensor(lens), batch_first=True, enforce_sorted=False)
        for i, g in enumerate(self.gru):
            if i:
                packed = PackedSequence(self.drop(packed.data), packed.batch_sizes, packed.sorted_indices,
                                        packed.unsorted_indices)
            packed, _ = g(packed)
        out = packed
        out, _ = pad_packed_sequence(out, batch_first=True)
        h = from_padded(out, lens)
        logit = self.head(self.drop(h)).squeeze(-1)
        if base is not None:
            logit = logit + base
        aux = self.aux(h) if self.aux is not None else trunk_aux
        return logit, aux, h


@torch.no_grad()
def predict_games(model, games, batch_games=256):
    """Per-state logits of every game, in cache (state) order. Full games, no truncation."""
    model.eval()
    dev = next(model.parameters()).device
    fast = getattr(model, 'fast', None) or fast_cfg(None)
    src = on_gpu(games, dev) if fast['data'] else games
    out = np.full(games.n, np.nan, np.float32)  # states outside the view (games subset) stay NaN
    order = np.argsort(games.lengths)  # similar lengths per batch -> less padding
    for s in range(0, len(order), batch_games):
        b = src.batch(order[s:s + batch_games])
        with GF.amp_ctx(fast['amp']):
            logit, _, _ = run_model(model, b, dev, fast)
        out[b['idx']] = logit.float().cpu().numpy()
    return out


def fast_cfg(a):
    """Speed options (gru_fast.py, bench_gru.py), all off by default = the original path:
    data    1: keep the split's arrays on the GPU (gru_fast.GpuGames; not with intent/rates/heat sidecars)
    mode    orig: SeqModel.forward; packed / padded: gru_fast.seq_forward (padded runs the GRU without packing)
    amp     none | fp16 | bf16 autocast, train and predict (fp16 with a GradScaler)
    bucket  k > 0: batches cut from length-sorted chunks of k batches, batch order shuffled
    Vendor-neutral (CUDA and ROCm)."""
    return dict(data=getattr(a, 'fast_data', 0), mode=getattr(a, 'rnn_mode', 'orig'),
                amp=getattr(a, 'amp', 'none'), bucket=getattr(a, 'bucket', 0))


def on_gpu(games, dev):
    """GpuGames view of a Games, built once and cached on it."""
    if getattr(games, '_gpu', None) is None:
        games._gpu = GF.GpuGames(games, dev)
    return games._gpu


def run_model(model, b, dev, fast):
    """Forward on a Games or GpuGames batch b; returns (logit, aux, h) like SeqModel.forward."""
    base = b['base'].to(dev) if needs_base(model.arm) else None
    if fast['mode'] == 'orig':
        return model(b['x'].to(dev), b['extra'].to(dev), b['lens'], base)
    if 'gi' not in b:
        b = GF.to_device_batch(b, dev)
    return GF.seq_forward(model, b, fast['mode'], base)


def needs_base(arm):
    return arm in ('2b', '2d', '2e')


def base_name_of(arm):
    return {'2b': 'teacher_logit', '2d': 'teacher_logit_oof', '2e': 'nl90_logit_oof'}.get(arm)


def load_trunk(path, data, a):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    info = ck['info']
    enc = build_encoder(info['input'], data, a.ple_bins)
    aux = AuxTarget(info['arm'], data, None, a.cache) if base_arm(info['arm']) != '1a' else None
    m = MLP(enc, aux.dim if aux else 0)
    m.load_state_dict(ck['state_dict'])
    return m, aux, info


def train_one(arm, seed, data_games, val_games, encoder, a, aux=None, trunk_path=None, init_state=None, init_opt=None):
    """init_state: a saved state_dict (same arm, heads and size) to continue from; the loaded model is evaluated
    first, as the best so far. init_opt: the checkpoint's 'optimizer' (AdamW moments at that model, see checkpoint());
    with it the new schedule (lr a.lr, cosine over a.max_epochs) starts from warm moments and skips --warmup,
    without it the optimiser starts fresh with --warmup steps of linear warmup.
    The returned model carries .opt_state: the AdamW state at the returned (best) weights."""
    torch.manual_seed(seed); np.random.seed(seed)
    dev = device()
    trunk, lam = None, a.aux_lambda
    if arm == '2c':
        trunk, aux, info = load_trunk(trunk_path.format(seed=seed), data_games.states, a)
        lam = info['lam']
    terms = aux_terms(getattr(a, 'aux', None), a.aux_lambda)
    ne_lam = terms.get('next_event', 0.0)
    in_kinds = [k for k in INTENT_KINDS if k in terms]
    end_lam = terms.get('game_end', 0.0)
    if end_lam and 'intent_end' in terms:
        raise ValueError('game_end duplicates the end term of intent_end; use intent_next + game_end')
    if len(in_kinds) > 1:
        raise ValueError(f'at most one intent kind per run (they share the intent head): {in_kinds}')
    in_kind = in_kinds[0] if in_kinds else None
    in_lam = terms.get(in_kind, 0.0)
    rate_lam, heat_lam, snail_lam = terms.get('rates', 0.0), terms.get('heat', 0.0), terms.get('snail', 0.0)
    if (in_lam or end_lam) and getattr(data_games, 'intents', None) is None:
        raise ValueError('--aux intent_* needs --extras lagged and build_intents.py sidecars')
    if (rate_lam or snail_lam) and getattr(data_games, 'rates', None) is None:
        raise ValueError('--aux rates / snail needs --extras lagged and build_rates.py sidecars')
    if heat_lam and getattr(data_games, 'heat', None) is None:
        raise ValueError('--aux heat needs --extras lagged and build_heat.py sidecars')
    if arm in ('2b', '2d', '2e') or terms:
        aux = None
    if ne_lam and (data_games.ev is None or not data_games.lagged):
        raise ValueError('--aux next_event needs --extras lagged and build_events.py sidecars')
    if trunk is not None:
        encoder = trunk.encoder
    model = SeqModel(arm, encoder, a.hidden, a.layers, aux.dim if (aux and arm == '2a') else 0, trunk,
                     getattr(a, 'dropout', 0.0)).to(dev)
    if ne_lam:
        from build_events import N_DT
        model.ne = nn.ModuleList([nn.Linear(a.hidden, data_games.ev['C']), nn.Linear(a.hidden, N_DT)]).to(dev)
    if in_lam:
        from build_intents import K as N_ACT, N_PLAYERS
        model.intent = nn.Linear(a.hidden, N_PLAYERS * N_ACT).to(dev)
        if in_kind == 'intent_end':
            from build_intents import N_END
            model.end = nn.Linear(a.hidden, N_END).to(dev)
    if end_lam:
        from build_intents import N_END
        model.end = nn.Linear(a.hidden, N_END).to(dev)
    if rate_lam:
        from build_rates import S as N_STAT
        model.rates = nn.Linear(a.hidden, N_PLAYERS_ALL * N_STAT).to(dev)
    if snail_lam:
        model.snail = nn.Linear(a.hidden, 1).to(dev)
    if heat_lam:
        from build_heat import CH, COLS, ROWS
        model.heat = nn.Linear(a.hidden, CH * ROWS * COLS).to(dev)
    if init_state is not None:
        model.load_state_dict(init_state)
    fast = fast_cfg(a)
    model.fast = fast
    src = on_gpu(data_games, dev) if fast['data'] else data_games
    scaler = torch.amp.GradScaler('cuda', enabled=(fast['amp'] == 'fp16'))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    if init_opt is not None:
        opt.load_state_dict(init_opt)
        for g in opt.param_groups:  # the new run's lr and wd, not the saved run's (decayed) ones
            g.update(lr=a.lr, initial_lr=a.lr, weight_decay=a.wd)
    steps_per_epoch = math.ceil(data_games.size / a.batch_games)
    total = steps_per_epoch * a.max_epochs
    # small N overfits within a few epochs: evaluate several times per epoch (as train_mlp)
    eval_steps = min(a.eval_steps, max(5, math.ceil(steps_per_epoch / getattr(a, 'evals_per_epoch', 4))))
    warm = 0 if init_opt is not None else getattr(a, 'warmup', 0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm if warm else 1.0) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    yv = np.asarray(val_games.states.d['labels'], np.float32)[val_games.rows]
    best, best_state, bad, step, t0, history, truncated = float('inf'), None, 0, 0, time.time(), [], 0
    best_opt = None
    if init_state is not None:
        pv = predict_games(model, val_games)[val_games.rows]
        best = float(F.binary_cross_entropy_with_logits(torch.as_tensor(pv, dtype=torch.float64),
                                                        torch.as_tensor(yv, dtype=torch.float64)) * 1000)
        best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        best_opt = copy.deepcopy(init_opt)
        history.append((0, best))
        print(f'  {arm} seed={seed} continuing from a snapshot: val {best:.2f}', flush=True)
    done = False
    for epoch in range(a.max_epochs):
        order = epoch_order(data_games.size, seed, epoch)
        for games in GF.bucketed_order(order, lambda g: data_games.lengths[g % data_games.G], a.batch_games,
                                       fast['bucket'], seed * 1_000_003 + epoch):
            if a.max_len:
                truncated += int((data_games.lengths[games % data_games.G] > a.max_len).sum())
            b = src.batch(games, a.max_len)
            model.train()
            with GF.amp_ctx(fast['amp']):  # loss terms in autocast; backward outside
                logit, pa, h = run_model(model, b, dev, fast)
                logit = logit.float()
                loss = train_loss(logit, b['y'].to(dev), aux, pa, b['idx'], lam, dev, a.kd_temp)
                if ne_lam:  # next-event auxiliary: lam * (CE(event class) + CE(dt bucket)) from the GRU state
                    hd = model.drop(h)
                    loss = loss + ne_lam * (F.cross_entropy(model.ne[0](hd), b['ev'].to(dev)) +
                                            F.cross_entropy(model.ne[1](hd), b['dtb'].to(dev)))
                if in_lam:
                    loss = loss + in_lam * intent_loss(model, h, b, in_kind)
                if end_lam:  # how the game ends (winner x condition), its own lambda
                    loss = loss + end_lam * F.cross_entropy(model.end(model.drop(h)), b['int_end'].to(dev))
                if rate_lam:
                    loss = loss + rate_lam * rates_loss(model, h, b).mean()
                if snail_lam:
                    loss = loss + snail_lam * snail_loss(model, h, b).mean()
                if heat_lam:
                    loss = loss + heat_lam * heat_loss(model, h, b).mean()
            opt.zero_grad(); scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step(); step += 1
            if step % eval_steps == 0 or step == total:
                pv = predict_games(model, val_games)[val_games.rows]
                v = float(F.binary_cross_entropy_with_logits(torch.as_tensor(pv, dtype=torch.float64),
                                                             torch.as_tensor(yv, dtype=torch.float64)) * 1000)
                history.append((step, v))
                if v < best - 1e-4:
                    best, bad = v, 0
                    best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
                    best_opt = copy.deepcopy(opt.state_dict())
                else:
                    bad += 1
                print(f'  {arm} seed={seed} step {step}/{total} ep {epoch} val {v:.2f} (best {best:.2f}) '
                      f'{time.time() - t0:.0f}s', flush=True)
                if bad >= a.patience:
                    done = True; break
        if done:
            break
    model.load_state_dict(best_state)
    model.opt_state = best_opt
    return model, dict(arm=arm, seed=seed, input=a.input, hidden=a.hidden, layers=a.layers, aux=a.aux,
                       lr=a.lr, wd=a.wd, dropout=getattr(a, 'dropout', 0.0), total_steps=total, eval_steps=eval_steps,
                       aux_lambda=lam, val_logloss=best, steps=step, seconds=time.time() - t0,
                       truncated_games=truncated, max_len=a.max_len, fast=fast, history=history)


def checkpoint(model, info):
    """The .pt payload of a trained run: weights, info, and the AdamW state at those weights (None if unknown),
    so train_one(init_state=..., init_opt=...) can continue it."""
    return {'state_dict': model.state_dict(), 'info': info, 'optimizer': getattr(model, 'opt_state', None)}


INTENT_KINDS = ('intent_next', 'intent_win', 'intent_end')
SEQ_AUX_KINDS = ('next_event',) + INTENT_KINDS + ('game_end', 'rates', 'snail', 'heat')
N_PLAYERS_ALL = 10
SNAIL_SD = 0.15  # sd of snail_d over a minute (build_rates.py meta, n25000 val), scales the snail term


def aux_terms(aux, lam):
    """{kind: lambda} of the sequence auxiliaries. aux is one kind (weight lam) or a composition
    'kind:lam+kind:lam' (e.g. next_event:0.1+intent_end:1); phase-1 teacher kinds (1a..1g) give {}."""
    if not aux:
        return {}
    if ':' in aux or '+' in aux:
        out = {}
        for part in aux.split('+'):
            k, v = part.split(':')
            assert k in SEQ_AUX_KINDS, k
            if float(v) > 0:
                out[k] = float(v)
        return out
    return {aux: lam} if aux in SEQ_AUX_KINDS and lam > 0 else {}


def poisson_dev(logmu, y):
    """Poisson deviance per element (0 when mu = y), the NLL up to a term free of mu."""
    mu = logmu.exp()
    return 2 * (torch.xlogy(y, y) - y * logmu - y + mu)


def rates_loss(model, h, b, z=None):
    """Per-row loss of the next-minute rate head (build_rates.py): mean Poisson deviance over the 10 x S
    counts (log rate per minute, mean = rate * exposure)."""
    if z is None:
        z = model.rates(model.drop(h))
    dev = z.device
    expo = b['rate_expo'].to(dev).clamp_min(1e-3) / 60.0
    cnt = b['rate_cnt'].to(dev)
    logmu = z.view(cnt.shape) + expo.log()[:, None, None]
    return poisson_dev(logmu, cnt).flatten(1).mean(1)


def snail_loss(model, h, b, z=None):
    """Per-row loss of the next-minute snail head (build_rates.py snail_d): squared error in SDs of the
    displacement, predicted as a rate per minute times the exposure. A constant guess scores about 1."""
    if z is None:
        z = model.snail(model.drop(h))
    dev = z.device
    expo = b['rate_expo'].to(dev).clamp_min(1e-3) / 60.0
    return ((z[:, 0] * expo - b['snail_d'].to(dev)) / SNAIL_SD) ** 2


def heat_loss(model, h, b, z=None):
    """Per-row loss of the next-10 s heat head (build_heat.py): mean Poisson deviance over channels x cells,
    rows without raw events (exposure 0) count 0."""
    if z is None:
        z = model.heat(model.drop(h))
    dev = z.device
    e = b['heat_expo'].to(dev)
    cnt = b['heat_cnt'].to(dev).flatten(1)
    logmu = z + (e.clamp_min(1e-3) / 10.0).log()[:, None]
    return poisson_dev(logmu, cnt).mean(1) * (e > 0)


def intent_loss(model, h, b, kind):
    """Per-player intent auxiliary (build_intents.py), averaged over the 10 players.
    intent_next: CE of each player's next action. intent_win: BCE summed over the actions (bit 'none' excluded)
    of the player's action set in the short window. intent_end: intent_next + CE of how the game ends (winner x
    condition, from a separate head)."""
    from build_intents import K as N_ACT, N_PLAYERS
    z = model.intent(model.drop(h)).view(-1, N_PLAYERS, N_ACT)
    dev = z.device
    if kind in ('intent_next', 'intent_end'):
        loss = F.cross_entropy(z.reshape(-1, N_ACT), b['int_next'].to(dev).reshape(-1))
        if kind == 'intent_end':
            loss = loss + F.cross_entropy(model.end(model.drop(h)), b['int_end'].to(dev))
        return loss
    bits = ((b['int_win'].to(dev).unsqueeze(-1) >> torch.arange(N_ACT, device=dev)) & 1).float()
    return F.binary_cross_entropy_with_logits(z[..., 1:], bits[..., 1:], reduction='sum') / (z.shape[0] * N_PLAYERS)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arms', default='2a,2b')
    ap.add_argument('--input', default='std', choices=['std', 'ple-q', 'ple-t'])
    ap.add_argument('--aux', default='1a', help='phase-1 teacher term for 2a (1a = none, 1b..1f, 1s = soft-label KD with alpha = --aux-lambda, '
                         '1g:1b, 1g:1c, 1g:1s), or next_event (2a, 2b): lambda * (CE(event) + CE(dt bucket)) on '
                         'next-event heads, needs --extras lagged')
    ap.add_argument('--aux-lambda', type=float, default=0.3)
    ap.add_argument('--kd-temp', type=float, default=1.0, help='temperature T of the 1s soft-label loss')
    ap.add_argument('--trunk', help='2c: phase-1 checkpoint path; {seed} is replaced by the seed')
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--hidden', type=int, default=256)
    ap.add_argument('--layers', type=int, default=2)
    ap.add_argument('--batch-games', type=int, default=256)
    ap.add_argument('--max-len', type=int, default=0)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--dropout', type=float, default=0.0, help='GRU inter-layer and output dropout')
    ap.add_argument('--evals-per-epoch', type=int, default=4)
    ap.add_argument('--ple-bins', type=int, default=32)
    ap.add_argument('--extras', default='wp', choices=['wp', 'lagged'],
                    help='per-step clock inputs (step_extras); lagged never uses the next event\'s time')
    ap.add_argument('--max-epochs', type=int, default=10)
    ap.add_argument('--eval-steps', type=int, default=500)
    ap.add_argument('--patience', type=int, default=5)
    ap.add_argument('--fast-data', type=int, default=0, help='1: keep the splits on the GPU (fast_cfg)')
    ap.add_argument('--rnn-mode', default='orig', choices=['orig', 'packed', 'padded'], help='GRU forward (fast_cfg)')
    ap.add_argument('--amp', default='none', choices=['none', 'fp16', 'bf16'], help='autocast, train and predict')
    ap.add_argument('--bucket', type=int, default=0, help='length bucketing, chunks of k batches (fast_cfg)')
    ap.add_argument('--tag', help='default phase2_<input>_h<hidden>')
    ap.add_argument('--cache', default=CACHE)
    ap.add_argument('--threads', type=int, default=min(os.cpu_count() or 1, 16))
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    torch.set_num_threads(a.threads)
    tag = a.tag or f'phase2_{a.input}_h{a.hidden}'
    seeds = [int(s) for s in a.seeds.split(',')]
    states = TrainStates(a.cache)
    encoder = build_encoder(a.input, states, a.ple_bins)
    p99 = float(np.percentile(np.diff(np.asarray(states.d['game_offsets'])), 99))
    print(f'train {states.n} states; p99 game length {p99:.0f} states; device {device()}', flush=True)
    summary = {}
    for arm in a.arms.split(','):
        bn = base_name_of(arm)
        tr = Games('train', bn, swap=True, cache=a.cache, states=states, extras=a.extras)
        va = Games('val', bn, cache=a.cache, extras=a.extras)
        evs = {s: Games(s, bn, cache=a.cache, extras=a.extras) for s in EVAL_SPLITS}
        aux = AuxTarget(a.aux, states, va.states.d, a.cache) if arm == '2a' and a.aux != '1a' and not aux_terms(a.aux, 1.0) else None
        runs = []
        for seed in seeds:
            model, info = train_one(arm, seed, tr, va, encoder, a, aux, a.trunk)
            name = f'{arm}_s{seed}'
            d = run_dir(tag)
            np.savez(os.path.join(d, name + '.npz'), val=predict_games(model, va),
                     **{s: predict_games(model, g) for s, g in evs.items()})
            torch.save(checkpoint(model, info), os.path.join(d, name + '.pt'))
            json.dump(info, open(os.path.join(d, name + '.json'), 'w'), indent=1)
            runs.append(name)
        summary[arm] = dict(runs=runs, lam=a.aux_lambda)
    sfile = os.path.join(run_dir(tag), 'summary.json')
    if os.path.exists(sfile):
        summary = {**json.load(open(sfile)), **summary}
    json.dump(summary, open(sfile, 'w'), indent=1)
    report(tag, summary, a.cache)


def report(tag, summary, cache=CACHE):
    from evaluate import evaluate, write_report
    from train_mlp import load_preds
    results = []
    for split in EVAL_SPLITS + ('val',):
        arms = {arm: [load_preds(tag, r, split) for r in s['runs']] for arm, s in summary.items()}
        results.append(evaluate(arms, split, refs=('teacher',), cache=cache))
    gate = [arm for arm in summary
            if results[0]['arms'][arm]['deltas']['teacher']['ci'][1] < 0]
    hdr = (f'{tag}\nPhase 2 gate (tourn2026 CI vs teacher entirely below 0): ' +
           (', '.join(gate) + ' PASS' if gate else 'no arm passes -> history adds nothing measurable; stop before Phase 3'))
    write_report(results, tag, refs=('teacher',), header=hdr)


if __name__ == '__main__':
    main()

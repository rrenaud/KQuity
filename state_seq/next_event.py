#!/usr/bin/env python3
"""Next-event prediction (NEXT_EVENT_PLAN.md): a Markov test of the 52 features, and its Step 0 baselines.

Every model predicts, at each state s_t, the class of event t (state_seq/event_classes.json: op x team x subtype,
37 classes) and its wait bucket (build_events.DT_EDGES plus dt = 0: 9 buckets), with two independent softmax heads.
Loss = CE(event) + CE(dt bucket); the search objective is the same sum on val ("joint", milli-nats per state).
Targets come from build_events.py sidecars (<cache>/<split>/events/).

Inputs never contain the time of event t:
  * feature 49 (snail position, extrapolated by the codec to ts_t) is replaced by snail_lag (extrapolated to ts_{t-1});
  * clock extras are lagged: log(ts_{t-1} - ts_{t-2} + 0.01) and ts_{t-1} / 60 (train_rnn's WP extras use ts_t);
  * lagged states s_{t-j}, j >= 1, are the cache rows as stored (their snail is at ts_{t-j} <= ts_{t-1}).

Arms (all with the same heads, std encoder, batching and seeds):
  E0       MLP on s_t
  E1       MLP on s_t + lagged clock: the control
  E2:k     MLP on s_t, s_{t-1} ... s_{t-k} (+ lagged clock), zero-padded before the game's first kept row with a
           validity flag per lag
  E3       GRU over s_1 ... s_t (+ lagged clock), the train_rnn.SeqModel trunk layout (std encoder, raw extras)
  E4       E3 with its GRU initialised from a WP GRU checkpoint (--init, a train_rnn/seq_search .pt)
Step 0 arms (subcommand step0):
  marginal          train class / bucket frequencies (swap-symmetrised)
  lgbm, lgbm+clock  LightGBM multiclass on the 52 features (+ lagged clock), one model per head
  probe:<name>      linear heads on the frozen last hidden layer of a WP MLP checkpoint
  ft:<name>         the same, trunk fine-tuned at lr x 0.1 (= E0 initialised from the WP trunk)

Symmetry: train is augmented virtually as elsewhere (index i >= n is swap_teams of row i - n, its event class mapped
by build_events.swap_class_perm). Each run records swap_kl: mean KL(p(swap x) || perm p(x)) on 300 val games.

Splits: val and tourn_old. tourn2026 has no sidecar (its CSV-derived cache disagrees with the codec on 28 games;
see build_events.py) and is skipped.

usage:
  python state_seq/next_event.py step0  --cache state_seq/cache_scale/n25000 --tag ne_n25000_step0 \\
      --probe wp25k=state_seq/runs/scale_n25000_std_bo/1b_lam3.01_s0.pt
  python state_seq/next_event.py train  --cache ... --tag ... --arms E1,E3 --seeds 0,1,2 [--hidden 512 ...]
  python state_seq/next_event.py search --cache ... --tag ... --arms E1,E3 --trials 12 --seeds 0,1,2
  python state_seq/next_event.py report --cache ... --tag ... [--ref E1]
  python state_seq/next_event.py step2  --cache state_seq/cache_scale/n25000 --tag ne_n25000_step2 [--arms 2b,2a]
      Step 2: next-event auxiliary on the WP GRUs (see step2())
"""
import argparse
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
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO); sys.path.insert(0, HERE)
import build_events as BE  # noqa: E402
from build_data import load_split  # noqa: E402
from symmetry import SWAP_PERM, SWAP_SIGN  # noqa: E402
from train_mlp import MLP, Standardize, device, epoch_order, run_dir, RUNS  # noqa: E402
from train_rnn import from_padded, to_padded  # noqa: E402

NE_SPLITS = ('val', 'tourn_old')
AUX_SUFFIX = {'next_event': 'ne', 'intent_next': 'in', 'intent_win': 'iw', 'intent_end': 'ie', 'rates': 'rt', 'snail': 'sn', 'heat': 'ht'}


def compose_spec(kind, arm, ref_summary):
    """'next_event+intent_end' -> ('next_event:0.1+intent_end:1', 'ne+ie'): each part at the lambda the reference
    step2 summary picked for this arm ('<arm>-<suffix>'), or at an explicit 'kind:lam'."""
    parts, sfx = [], []
    for p in kind.split('+'):
        k, _, v = p.partition(':')
        lam = float(v) if v else ref_summary[f'{arm}-{AUX_SUFFIX[k]}']['lam']
        parts.append(f'{k}:{lam:g}'); sfx.append(f'{AUX_SUFFIX[k]}{lam:g}' if v else AUX_SUFFIX[k])
    return '+'.join(parts), '+'.join(sfx)
SNAIL_COL = 49
N_EXTRA = 2


# ---------------------------------------------------------------- data

def lagged_extras(ev_dt_lag, ev_ts_prev):
    """(n, 2): log(ts_{t-1} - ts_{t-2} + 0.01) and ts_{t-1} / 60. Never uses ts_t."""
    return np.stack([np.log(np.asarray(ev_dt_lag, np.float32) + 0.01),
                     np.asarray(ev_ts_prev, np.float32) / 60], 1).astype(np.float32)


class NEData:
    """One split with next-event targets. Virtual index i in [n, 2n) is the team swap of row i - n."""

    def __init__(self, cache, split, table=None):
        d = load_split(split, ['features', 'game_offsets', 'timestamps'], out=cache)
        evd = os.path.join(cache, split, 'events')
        if not os.path.isdir(evd):
            raise FileNotFoundError(f'{evd}: run build_events.py (or the split is unaligned, see events_meta.json)')
        ev = {k: np.load(os.path.join(evd, k + '.npy')) for k in BE.EV_ARRAYS}
        self.split, self.cache = split, cache
        self.table = table or BE.load_class_table()
        self.C = len(self.table['classes'])
        self.perm_cls = BE.swap_class_perm(self.table)
        self.X = np.asarray(d['features'], np.float32)          # as stored (lagged states use these)
        self.X0 = self.X.copy(); self.X0[:, SNAIL_COL] = ev['snail_lag']  # s_t with the snail fix
        self.off = np.asarray(d['game_offsets']); self.G = len(self.off) - 1
        self.lengths = np.diff(self.off)
        self.n = len(self.X)
        self.gstart = np.repeat(self.off[:-1], self.lengths)
        self.cls = BE.classes_of(ev['ev_op'], ev['ev_team'], ev['ev_sub'], self.table)
        self.dtb = BE.dt_bucket(ev['ev_dt'])
        self.extras = lagged_extras(ev['ev_dt_lag'], ev['ev_ts_prev'])
        self.ts = np.asarray(d['timestamps'])
        self.perm = np.asarray(SWAP_PERM); self.sign = np.asarray(SWAP_SIGN, np.float32)
        fam = BE.class_family(self.table)
        self.victory_cls = np.array([f == 'victory' for f in fam])

    def _split(self, vidx):
        vidx = np.asarray(vidx)
        return vidx % self.n, vidx >= self.n

    def _swap_rows(self, X, s):
        if s.any():
            X[s] = X[s][:, self.perm] * self.sign
        return X

    def features(self, vidx):
        base, s = self._split(vidx)
        return self._swap_rows(self.X0[base], s)

    def lag(self, vidx, j):
        """Stored features of row t - j of the same game (zeros if before the first kept row), and validity."""
        base, s = self._split(vidx)
        src = base - j
        ok = src >= self.gstart[base]
        X = self.X[np.where(ok, src, base)]
        X[~ok] = 0
        return self._swap_rows(X, s), ok.astype(np.float32)

    def classes(self, vidx):
        base, s = self._split(vidx)
        c = self.cls[base].copy()
        c[s] = self.perm_cls[c[s]]
        return c

    def buckets(self, vidx):
        return self.dtb[np.asarray(vidx) % self.n]

    def extra(self, vidx):
        return self.extras[np.asarray(vidx) % self.n]

    def game_rows(self, games, swapped=False):
        """Virtual row indices of the given (base) games, concatenated, and their lengths."""
        idx = [np.arange(self.off[g], self.off[g + 1]) for g in games]
        lens = np.array([len(i) for i in idx])
        idx = np.concatenate(idx) if idx else np.zeros(0, np.int64)
        return idx + (self.n if swapped else 0), lens


def arm_spec(arm):
    """(kind, extras, k) of an arm name."""
    if arm == 'E0':
        return 'mlp', False, 0
    if arm == 'E1':
        return 'mlp', True, 0
    if arm.startswith('E2:'):
        return 'mlp', True, int(arm.split(':')[1])
    if arm in ('E3', 'E4'):
        return 'gru', True, 0
    raise ValueError(arm)


def mlp_inputs(data, vidx, extras, k):
    parts = [data.features(vidx)]
    if extras:
        parts.append(data.extra(vidx))
    for j in range(1, k + 1):
        f, ok = data.lag(vidx, j)
        parts += [f, ok[:, None]]
    return np.concatenate(parts, 1).astype(np.float32)


def fit_standardize(data, fn, k=500_000, seed=0):
    idx = np.sort(np.random.default_rng(seed).choice(2 * data.n, size=min(k, 2 * data.n), replace=False))
    Xs = fn(data, idx).astype(np.float64)
    mu, sd = Xs.mean(0), Xs.std(0)
    sd[sd < 1e-6] = 1.0
    return Standardize(mu.astype(np.float32), sd.astype(np.float32))


# ---------------------------------------------------------------- models

class NEMLP(nn.Module):
    def __init__(self, encoder, n_cls, hidden=512, layers=3, dropout=0.1):
        super().__init__()
        self.encoder = encoder
        mods, d = [], encoder.out_dim
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.SiLU(), nn.Dropout(dropout)]
            d = hidden
        self.trunk = nn.Sequential(*mods)
        self.head_ev = nn.Linear(hidden, n_cls)
        self.head_dt = nn.Linear(hidden, BE.N_DT)

    def forward(self, x):
        h = self.trunk(self.encoder(x))
        return self.head_ev(h), self.head_dt(h)


class Probe(nn.Module):
    """Linear heads on a WP MLP's last hidden layer (train_mlp.MLP). frozen: the trunk never trains."""

    def __init__(self, wp, n_cls, frozen=True):
        super().__init__()
        self.wp, self.frozen = wp, frozen
        if frozen:
            for p in wp.parameters():
                p.requires_grad_(False)
        self.head_ev = nn.Linear(wp.hidden, n_cls)
        self.head_dt = nn.Linear(wp.hidden, BE.N_DT)

    def forward(self, x):
        if self.frozen:
            self.wp.eval()
            with torch.no_grad():
                h = self.wp.trunk(self.wp.encoder(x))
        else:
            h = self.wp.trunk(self.wp.encoder(x))
        return self.head_ev(h), self.head_dt(h)


def load_wp_mlp(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    info, sd = ck['info'], ck['state_dict']
    enc = Standardize(sd['encoder.mu'].numpy(), sd['encoder.sd'].numpy())
    m = MLP(enc, sd['aux.weight'].shape[0] if 'aux.weight' in sd else 0, info['hidden'], info['layers'], info['dropout'])
    m.load_state_dict(sd)
    return m, info


class NEGRU(nn.Module):
    """train_rnn.SeqModel's trunk (std encoder, raw extras appended, stacked single-layer GRUs with dropout
    between) with next-event heads. Same parameter names (encoder.*, gru.*), so a WP GRU loads into it."""

    def __init__(self, encoder, n_cls, hidden=256, layers=2, dropout=0.0):
        super().__init__()
        self.encoder = encoder
        self.drop = nn.Dropout(dropout)
        d_in = encoder.out_dim + N_EXTRA
        self.gru = nn.ModuleList(nn.GRU(d_in if i == 0 else hidden, hidden, batch_first=True) for i in range(layers))
        self.head_ev = nn.Linear(hidden, n_cls)
        self.head_dt = nn.Linear(hidden, BE.N_DT)

    def forward(self, x, extra, lens):
        z = to_padded(torch.cat([self.encoder(x), extra], 1), lens)
        packed = pack_padded_sequence(z, torch.as_tensor(lens), batch_first=True, enforce_sorted=False)
        for i, g in enumerate(self.gru):
            if i:
                packed = PackedSequence(self.drop(packed.data), packed.batch_sizes, packed.sorted_indices,
                                        packed.unsorted_indices)
            packed, _ = g(packed)
        out, _ = pad_packed_sequence(packed, batch_first=True)
        h = self.drop(from_padded(out, lens))
        return self.head_ev(h), self.head_dt(h)


def init_from_wp_gru(model, path):
    sd = torch.load(path, map_location='cpu', weights_only=False)['state_dict']
    own = model.state_dict()
    take = {k: v for k, v in sd.items() if (k.startswith('gru.') or k.startswith('encoder.'))
            and k in own and own[k].shape == v.shape}
    missing = [k for k in own if k.startswith('gru.') and k not in take]
    if missing:
        raise ValueError(f'{path}: GRU shapes do not match ({missing[:3]}...); use the WP run\'s hidden/layers')
    model.load_state_dict(take, strict=False)
    return sorted(take)


# ---------------------------------------------------------------- uniform prediction interface

class Runner:
    """Wraps a model with its input path: batch(data, vidx) for row models, games for the GRU."""

    def __init__(self, model, kind, extras=False, k=0):
        self.model, self.kind, self.extras, self.k = model, kind, extras, k

    def row_input(self, data, vidx):
        if self.kind == 'probe':
            return data.features(vidx)
        return mlp_inputs(data, vidx, self.extras, self.k)

    @torch.no_grad()
    def logprobs(self, data, games=None, swapped=False, batch_rows=65_536, batch_games=256):
        """Yields (virtual row idx, log p(event) (rows, C), log p(dt) (rows, N_DT)) over the games' rows."""
        m = self.model; m.eval()
        dev = next(m.parameters()).device
        games = np.arange(data.G) if games is None else np.asarray(games)
        if self.kind == 'gru':
            order = games[np.argsort(data.lengths[games], kind='stable')]
            for s in range(0, len(order), batch_games):
                vidx, lens = data.game_rows(order[s:s + batch_games], swapped)
                le, ld = m(torch.as_tensor(data.features(vidx)).to(dev), torch.as_tensor(data.extra(vidx)).to(dev), lens)
                yield vidx, F.log_softmax(le, 1).cpu().numpy(), F.log_softmax(ld, 1).cpu().numpy()
        else:
            vidx_all, _ = data.game_rows(games, swapped)
            for s in range(0, len(vidx_all), batch_rows):
                vidx = vidx_all[s:s + batch_rows]
                le, ld = m(torch.as_tensor(self.row_input(data, vidx)).to(dev))
                yield vidx, F.log_softmax(le, 1).cpu().numpy(), F.log_softmax(ld, 1).cpu().numpy()


class Scorer:
    """Per-state NLL (nats), top-1 hits, and the Step 0 sanity table on one (unswapped) split."""

    def __init__(self, data):
        self.d = data
        n = data.n
        self.nll_ev = np.full(n, np.nan, np.float32); self.nll_dt = np.full(n, np.nan, np.float32)
        self.top_ev = np.zeros(n, np.int8); self.top_dt = np.zeros(n, np.int8)
        cls = data.table['classes']
        fam_of = lambda pred: np.array([pred(c) for c in cls])  # noqa: E731
        X = data.X0
        moving = np.abs(X[:, 50]) > 1e-6
        last = np.zeros(n, bool); last[data.off[1:] - 1] = True
        blue_food = X[:, [5, 9, 13, 17]].sum(1) > 0
        self.groups = {  # name: (row condition, class mask)
            'P(snail off/eat/escape) | snail moving': (moving, fam_of(lambda c: c.split(':')[0] in ('snail_off', 'snail_eat', 'snail_escape'))),
            'P(snail_on) | snail moving': (moving, fam_of(lambda c: c.startswith('snail_on'))),
            'P(blue deposit/use_maiden) | blue carries a berry': (blue_food, fam_of(lambda c: c.split(':')[0] in ('deposit', 'use_maiden') and ':blue:' in c)),
            'P(victory) | last row of game': (last, data.victory_cls),
        }
        self.gsum = {k: np.zeros((2, 2)) for k in self.groups}  # [cond false/true][pred sum, count]

    def add(self, vidx, lp_ev, lp_dt):
        base = np.asarray(vidx) % self.d.n
        c, b = self.d.cls[base], self.d.dtb[base]
        r = np.arange(len(base))
        self.nll_ev[base] = -lp_ev[r, c]; self.nll_dt[base] = -lp_dt[r, b]
        self.top_ev[base] = lp_ev.argmax(1) == c; self.top_dt[base] = lp_dt.argmax(1) == b
        p = np.exp(lp_ev)
        for k, (cond, cm) in self.groups.items():
            q = p[:, cm].sum(1); cd = cond[base]
            for v in (0, 1):
                m = cd == v
                self.gsum[k][v] += (q[m].sum(), m.sum())

    def sanity(self):
        out = {}
        for k, (cond, cm) in self.groups.items():
            emp = [float(np.isin(self.d.cls[cond == v], np.flatnonzero(cm)).mean()) if (cond == v).any() else None
                   for v in (0, 1)]
            pred = [float(s / n) if n else None for s, n in self.gsum[k]]
            out[k] = dict(pred_when_false=pred[0], pred_when_true=pred[1], freq_when_false=emp[0], freq_when_true=emp[1])
        return out

    def arrays(self):
        assert not np.isnan(self.nll_ev).any(), 'some rows were not scored'
        return dict(nll_ev=self.nll_ev, nll_dt=self.nll_dt, top_ev=self.top_ev, top_dt=self.top_dt)


def score(runner, data):
    sc = Scorer(data)
    for vidx, le, ld in runner.logprobs(data):
        sc.add(vidx, le, ld)
    return sc


def swap_kl(runner, data, n_games=300):
    """Mean over rows of KL(p(swap x) || perm p(x)) for the event head (nats): 0 for an equivariant model."""
    games = np.arange(min(n_games, data.G))
    orig = {}
    for vidx, le, _ in runner.logprobs(data, games, swapped=False):
        for i, v in enumerate(vidx):
            orig[int(v)] = le[i]
    kls = []
    inv = np.argsort(data.perm_cls)
    for vidx, le, _ in runner.logprobs(data, games, swapped=True):
        base = np.asarray(vidx) - data.n
        lo = np.stack([orig[int(b)] for b in base])[:, inv]  # perm p(x): class perm[c] gets p(c)
        kls.append((np.exp(le) * (le - lo)).sum(1))
    return float(np.concatenate(kls).mean())


# ---------------------------------------------------------------- training

def ce_loss(le, ld, c, b):
    return F.cross_entropy(le, c) + F.cross_entropy(ld, b)


def val_objective(runner, va):
    sc = score(runner, va)
    return float(sc.nll_ev.mean() * 1000), float(sc.nll_dt.mean() * 1000)


def train_rows(runner, tr, va, a, seed, param_groups=None):
    """Row-batched training (MLP arms, probes). Early stopping on val joint loss."""
    model = runner.model
    dev = next(p for p in model.parameters()).device
    opt = torch.optim.AdamW(param_groups or [p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=a.wd)
    size = 2 * tr.n
    spe = math.ceil(size / a.batch)
    total = spe * a.max_epochs
    eval_steps = min(a.eval_steps, max(10, math.ceil(spe / a.evals_per_epoch)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    return _loop(runner, opt, sched, total, eval_steps, va, a, seed,
                 lambda epoch: (np.sort(o) for o in np.array_split(epoch_order(size, seed, epoch), spe)),
                 lambda idx: (torch.as_tensor(runner.row_input(tr, idx)).to(dev),),
                 lambda idx: (torch.as_tensor(tr.classes(idx)).to(dev), torch.as_tensor(tr.buckets(idx)).to(dev)))


def train_games(runner, tr, va, a, seed):
    model = runner.model
    dev = next(model.parameters()).device
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    size = 2 * tr.G
    spe = math.ceil(size / a.batch_games)
    total = spe * a.max_epochs
    eval_steps = min(a.eval_steps, max(5, math.ceil(spe / a.evals_per_epoch)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))

    def rows(games):
        b = games % tr.G
        vidx = [np.arange(tr.off[x], tr.off[x + 1]) + (tr.n if g >= tr.G else 0) for g, x in zip(games, b)]
        return np.concatenate(vidx), np.array([len(v) for v in vidx])

    cache = {}

    def inputs(games):
        vidx, lens = rows(games)
        cache['vidx'] = vidx
        return (torch.as_tensor(tr.features(vidx)).to(dev), torch.as_tensor(tr.extra(vidx)).to(dev), lens)

    def targets(_games):
        v = cache['vidx']
        return torch.as_tensor(tr.classes(v)).to(dev), torch.as_tensor(tr.buckets(v)).to(dev)

    return _loop(runner, opt, sched, total, eval_steps, va, a, seed,
                 lambda epoch: np.array_split(epoch_order(size, seed, epoch), spe), inputs, targets)


def _loop(runner, opt, sched, total, eval_steps, va, a, seed, batches, inputs, targets):
    model = runner.model
    best, best_state, bad, step, t0, history = float('inf'), None, 0, 0, time.time(), []
    done = False
    for epoch in range(a.max_epochs):
        for idx in batches(epoch):
            model.train()
            le, ld = model(*inputs(idx))
            c, b = targets(idx)
            loss = ce_loss(le, ld, c, b)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            if step % eval_steps == 0 or step == total:
                ve, vd = val_objective(runner, va)
                v = ve + vd
                history.append((step, ve, vd))
                if v < best - 1e-4:
                    best, bad = v, 0
                    best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
                else:
                    bad += 1
                print(f'  step {step}/{total} ep {epoch} val ev {ve:.2f} dt {vd:.2f} joint {v:.2f} (best {best:.2f}) '
                      f'{time.time() - t0:.0f}s', flush=True)
                if bad >= a.patience or not math.isfinite(v):
                    done = True; break
        if done:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return dict(val_joint=best, steps=step, total_steps=total, eval_steps=eval_steps, seconds=time.time() - t0,
                history=history, seed=seed)


def build_runner(arm, tr, a, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = device()
    kind, extras, k = arm_spec(arm)
    if kind == 'mlp':
        enc = fit_standardize(tr, lambda d, i: mlp_inputs(d, i, extras, k))
        return Runner(NEMLP(enc, tr.C, a.hidden, a.layers, a.dropout).to(dev), 'mlp', extras, k)
    enc = fit_standardize(tr, lambda d, i: d.features(i))
    m = NEGRU(enc, tr.C, a.hidden, a.layers, a.dropout)
    if arm == 'E4':
        if not a.init:
            raise ValueError('E4 needs --init <WP GRU .pt>')
        print('E4: loaded', len(init_from_wp_gru(m, a.init.format(seed=seed))), 'tensors from', a.init, flush=True)
    return Runner(m.to(dev), 'gru', True, 0)


def fit_arm(arm, tr, va, a, seed):
    runner = build_runner(arm, tr, a, seed)
    t = train_games if runner.kind == 'gru' else train_rows
    info = t(runner, tr, va, a, seed)
    info.update(arm=arm, hidden=a.hidden, layers=a.layers, dropout=a.dropout, lr=a.lr, wd=a.wd,
                max_epochs=a.max_epochs, init=getattr(a, 'init', None))
    return runner, info


def save_run(tag, name, runner, info, evals):
    d = run_dir(tag)
    out = {}
    for split, data in evals.items():
        sc = score(runner, data)
        for k, v in sc.arrays().items():
            out[f'{split}__{k}'] = v
        if split == 'val':
            info['sanity'] = sc.sanity()
            info['swap_kl'] = swap_kl(runner, data)
    np.savez(os.path.join(d, name + '.npz'), **out)
    if not isinstance(runner.model, (_LGBM, _FixedLogp)):
        torch.save({'state_dict': runner.model.state_dict(), 'info': info}, os.path.join(d, name + '.pt'))
    json.dump(info, open(os.path.join(d, name + '.json'), 'w'), indent=1)
    print(f'{name}: val joint {info.get("val_joint", float("nan")):.2f}, swap_kl {info.get("swap_kl", float("nan")):.2e}', flush=True)


def update_summary(tag, arm, runs, **kw):
    """Add an arm to runs/<tag>/summary.json under a lock (CPU and GPU jobs may share a tag)."""
    import fcntl
    d = run_dir(tag)
    f = os.path.join(d, 'summary.json')
    with open(os.path.join(d, '.summary.lock'), 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        s = json.load(open(f)) if os.path.exists(f) else {}
        s[arm] = dict(runs=runs, **kw)
        json.dump(s, open(f + '.tmp', 'w'), indent=1)
        os.replace(f + '.tmp', f)


def load_evals(cache, table):
    out = {}
    for s in NE_SPLITS:
        try:
            out[s] = NEData(cache, s, table)
        except FileNotFoundError as e:
            print('skipping split:', e, flush=True)
    return out


def default_epochs(kind, tr):
    if kind == 'gru':
        from seq_search import seq_epochs_for
        return seq_epochs_for(tr.G)
    from scaling import epochs_for
    return epochs_for(tr.n)


# ---------------------------------------------------------------- Step 0

class _FixedLogp(nn.Module):
    def __init__(self, lp_ev, lp_dt):
        super().__init__()
        self.register_buffer('lp_ev', torch.as_tensor(lp_ev, dtype=torch.float32))
        self.register_buffer('lp_dt', torch.as_tensor(lp_dt, dtype=torch.float32))
        self.dummy = nn.Parameter(torch.zeros(1), requires_grad=False)  # device lookup

    def forward(self, x):
        n = len(x)
        return self.lp_ev.expand(n, -1), self.lp_dt.expand(n, -1)


def marginal_runner(tr):
    c = np.bincount(tr.cls, minlength=tr.C).astype(np.float64)
    c = c + c[tr.perm_cls]  # swap-symmetrised
    b = np.bincount(tr.dtb, minlength=BE.N_DT).astype(np.float64)
    return Runner(_FixedLogp(np.log((c + 1) / (c + 1).sum()), np.log((b + 1) / (b + 1).sum())), 'mlp', False, 0)


class _LGBM(nn.Module):
    def __init__(self, b_ev, b_dt, n_cls):
        super().__init__()
        self.b_ev, self.b_dt, self.C = b_ev, b_dt, n_cls
        self.dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, x):
        X = x.cpu().numpy()
        pe = self.b_ev.predict(X); pd = self.b_dt.predict(X)
        return torch.log(torch.as_tensor(np.clip(pe, 1e-12, 1))), torch.log(torch.as_tensor(np.clip(pd, 1e-12, 1)))


def lgbm_runner(tr, va, extras, a):
    import lightgbm as lgb
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(tr.n, size=min(a.lgbm_rows, tr.n), replace=False))
    idx = np.r_[idx, idx + tr.n]
    vi = np.sort(rng.choice(va.n, size=min(200_000, va.n), replace=False))
    X = mlp_inputs(tr, idx, extras, 0); Xv = mlp_inputs(va, vi, extras, 0)
    boosters = []
    for y, yv, nc in ((tr.classes(idx), va.classes(vi), tr.C), (tr.buckets(idx), va.buckets(vi), BE.N_DT)):
        # regularised: with 63 leaves / 200 rows per leaf / lr 0.1 the 37-way model overfit the rare classes and
        # early-stopped after 10-23 rounds (first n25000 run)
        p = dict(objective='multiclass', num_class=nc, learning_rate=a.lgbm_lr, num_leaves=a.lgbm_leaves,
                 min_data_in_leaf=1000, lambda_l2=10.0, max_bin=63, feature_fraction=0.9, bagging_fraction=0.8,
                 bagging_freq=1, verbose=-1, num_threads=a.threads, seed=0)
        t0 = time.time()
        b = lgb.train(p, lgb.Dataset(X, y), num_boost_round=a.lgbm_rounds, valid_sets=[lgb.Dataset(Xv, yv)],
                      callbacks=[lgb.early_stopping(30, verbose=False)])
        print(f'  lgbm {nc}-way: {b.best_iteration} rounds, val {b.best_score["valid_0"]["multi_logloss"] * 1000:.2f} mn, '
              f'{time.time() - t0:.0f}s', flush=True)
        boosters.append(b)
    return Runner(_LGBM(boosters[0], boosters[1], tr.C), 'mlp', extras, 0)


def step0(a):
    table = BE.load_class_table()
    tr = NEData(a.cache, 'train', table)
    evals = load_evals(a.cache, table)
    va = evals['val']
    print(f'train {tr.n} states, {tr.C} classes; device {device()}', flush=True)
    todo = a.arms.split(',')
    for arm in todo:
        if arm == 'marginal':
            r = marginal_runner(tr)
            save_run(a.tag, 'marginal_s0', r, dict(arm=arm), evals)
            update_summary(a.tag, arm, ['marginal_s0'])
        elif arm in ('lgbm', 'lgbm+clock'):
            r = lgbm_runner(tr, va, arm == 'lgbm+clock', a)
            name = arm.replace('+', '-') + '_s0'
            info = dict(arm=arm, rounds=[r.model.b_ev.best_iteration, r.model.b_dt.best_iteration])
            save_run(a.tag, name, r, info, evals)
            update_summary(a.tag, arm, [name])
    for spec in (a.probe or []):
        pname, path = spec.split('=', 1)
        for mode in a.probe_modes.split(','):
            runs = []
            for seed in [int(s) for s in a.seeds.split(',')]:
                torch.manual_seed(seed)
                wp, winfo = load_wp_mlp(path)
                frozen = mode == 'probe'
                model = Probe(wp, tr.C, frozen).to(device())
                runner = Runner(model, 'probe')
                b = argparse.Namespace(**vars(a))
                b.max_epochs = a.probe_epochs or default_epochs('mlp', tr)
                groups = None
                if not frozen:
                    groups = [dict(params=list(model.head_ev.parameters()) + list(model.head_dt.parameters()), lr=a.lr),
                              dict(params=list(wp.parameters()), lr=a.lr * 0.1)]
                print(f'{mode}:{pname} seed {seed} ({path}, hidden {winfo["hidden"]} x {winfo["layers"]})', flush=True)
                info = train_rows(runner, tr, va, b, seed, groups)
                info.update(arm=f'{mode}:{pname}', wp=path, lr=a.lr, wd=a.wd, max_epochs=b.max_epochs)
                name = f'{mode}-{pname}_s{seed}'
                save_run(a.tag, name, runner, info, evals)
                runs.append(name)
            update_summary(a.tag, f'{mode}:{pname}', runs)
    report(a.tag, a.cache, a.ref)


# ---------------------------------------------------------------- train / search

def train_cmd(a):
    table = BE.load_class_table()
    tr = NEData(a.cache, 'train', table)
    evals = load_evals(a.cache, table)
    seeds = [int(s) for s in a.seeds.split(',')]
    for arm in a.arms.split(','):
        b = argparse.Namespace(**vars(a))
        b.max_epochs = a.max_epochs or default_epochs(arm_spec(arm)[0], tr)
        runs = []
        for seed in seeds:
            runner, info = fit_arm(arm, tr, evals['val'], b, seed)
            name = f'{arm.replace(":", "-")}_s{seed}'
            save_run(a.tag, name, runner, info, evals)
            runs.append(name)
        update_summary(a.tag, arm, runs, hp=dict(hidden=b.hidden, layers=b.layers, dropout=b.dropout, lr=b.lr, wd=b.wd,
                                                 max_epochs=b.max_epochs))
    report(a.tag, a.cache, a.ref)


MLP_HIDDEN = (256, 512, 1024)


def suggest(trial, kind):
    from seq_search import EPOCH_MULT, HIDDEN, LR, WD
    if kind == 'gru':
        hidden, layers = (64, 512), (1, 3)
        h = int(trial.suggest_categorical('hidden', list(HIDDEN)))
    else:
        layers = (2, 5)
        h = int(trial.suggest_categorical('hidden', list(MLP_HIDDEN)))
    return dict(lr=trial.suggest_float('lr', *LR, log=True), wd=trial.suggest_float('wd', *WD, log=True),
                dropout=trial.suggest_float('dropout', 0.0, 0.4), hidden=h,
                layers=trial.suggest_int('layers', *layers),
                epoch_mult=float(trial.suggest_categorical('epoch_mult', list(EPOCH_MULT))))


def search_cmd(a):
    """seq_search.py's Bayesian loop (Sobol init, then GP) with the next-event val joint loss as objective."""
    import optuna
    from seq_search import make_sampler
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    table = BE.load_class_table()
    tr = NEData(a.cache, 'train', table)
    evals = load_evals(a.cache, table)
    seeds = [int(s) for s in a.seeds.split(',')]
    d = run_dir(a.tag)
    out_path = os.path.join(d, 'study.json')
    log = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for arm in a.arms.split(','):
        if log.get(arm, {}).get('done'):
            continue
        kind = arm_spec(arm)[0]
        base_epochs = a.max_epochs or default_epochs(kind, tr)

        def config(hp):
            b = argparse.Namespace(**vars(a))
            for k, v in hp.items():
                if k == 'epoch_mult':
                    b.max_epochs = max(1, int(round(base_epochs * v)))
                else:
                    setattr(b, k, v)
            return b

        trials, t0 = [], time.time()

        def objective(trial):
            hp = suggest(trial, kind)
            _, info = fit_arm(arm, tr, evals['val'], config(hp), seeds[0])
            v = info['val_joint'] if math.isfinite(info['val_joint']) else 5000.0
            trials.append(dict(n=trial.number, hp=hp, val=v, steps=info['steps'], seconds=round(info['seconds'], 1)))
            print(f'{arm} trial {trial.number + 1}/{a.trials} {hp} -> val joint {v:.2f} '
                  f'(best {min(r["val"] for r in trials):.2f})', flush=True)
            return v

        study = optuna.create_study(direction='minimize', sampler=make_sampler(a.sampler_seed, a.n_init, a.trials))
        study.optimize(objective, n_trials=a.trials)
        best = min(trials, key=lambda r: r['val'])
        log[arm] = dict(trials=trials, best=best, search_seconds=round(time.time() - t0, 1), base_epochs=base_epochs)
        json.dump(log, open(out_path, 'w'), indent=1)
        runs = []
        for seed in seeds:
            runner, info = fit_arm(arm, tr, evals['val'], config(best['hp']), seed)
            info['hp'] = best['hp']
            name = f'{arm.replace(":", "-")}_s{seed}'
            save_run(a.tag, name, runner, info, evals)
            runs.append(name)
        log[arm].update(runs=runs, done=True)
        json.dump(log, open(out_path, 'w'), indent=1)
        update_summary(a.tag, arm, runs, hp=best['hp'], tune_val=best['val'])
    report(a.tag, a.cache, a.ref)


# ---------------------------------------------------------------- report

def _per_game(v, off):
    return np.add.reduceat(v, off[:-1])


def split_report(tag, summary, split, data, ref):
    from evaluate import bootstrap_delta
    off = data.off
    vic = data.victory_cls[data.cls]
    fam = np.array(BE.class_family(data.table))[data.cls]
    arms = {}
    for arm, s in summary.items():
        try:
            zs = [np.load(os.path.join(RUNS, tag, r + '.npz')) for r in s['runs']]
        except FileNotFoundError:
            continue
        if f'{split}__nll_ev' not in zs[0]:
            continue
        m = {k: np.mean([z[f'{split}__{k}'].astype(np.float64) for z in zs], 0)
             for k in ('nll_ev', 'nll_dt', 'top_ev', 'top_dt')}
        m['joint'] = m['nll_ev'] + m['nll_dt']
        m['ev_novic'] = np.where(vic, 0, m['nll_ev'])
        m['n_seeds'] = len(zs)
        m['seed_joint'] = [float((z[f'{split}__nll_ev'].astype(np.float64) + z[f'{split}__nll_dt']).mean() * 1000) for z in zs]
        arms[arm] = m
    counts = np.diff(off).astype(np.float64)
    counts_nv = _per_game((~vic).astype(np.float64), off)
    res = {}
    for arm, m in arms.items():
        r = dict(n_seeds=m['n_seeds'], ev=m['nll_ev'].mean() * 1000, dt=m['nll_dt'].mean() * 1000,
                 joint=m['joint'].mean() * 1000, ev_novic=m['ev_novic'].sum() / (~vic).sum() * 1000,
                 acc_ev=m['top_ev'].mean(), acc_dt=m['top_dt'].mean(),
                 joint_seed_sd=float(np.std(m['seed_joint'], ddof=1)) if m['n_seeds'] > 1 else 0.0,
                 family={f: float(m['nll_ev'][fam == f].mean() * 1000) for f in BE.FAMILIES if (fam == f).any()},
                 deltas={})
        if ref in arms and arm != ref:
            for key, cnt in (('joint', counts), ('ev', counts), ('dt', counts), ('ev_novic', counts_nv)):
                col = {'ev': 'nll_ev', 'dt': 'nll_dt'}.get(key, key)
                dlt, lo, hi = bootstrap_delta(_per_game(m[col], off), _per_game(arms[ref][col], off), cnt)
                r['deltas'][key] = dict(delta=dlt, ci=[lo, hi], sig=bool(lo > 0 or hi < 0))
        res[arm] = r
    return dict(split=split, games=int(data.G), states=int(data.n), ref=ref, arms=res)


def format_split(r):
    lines = [f"\n== {r['split']}: {r['games']} games, {r['states']} states (mn per state; d = arm - {r['ref']}, "
             f"negative = arm better; 95% paired game-bootstrap CI)"]
    fams = list(BE.FAMILIES)
    lines.append(f"{'arm':<18} {'seeds':>5} {'joint':>8} {'event':>8} {'dt':>8} {'ev-novic':>8} {'acc_ev':>7} {'acc_dt':>7} "
                 + ' '.join(f'{f[:7]:>7}' for f in fams)
                 + f"   {'d joint':>8} {'95% CI':>17}  {'d event':>8} {'95% CI':>17}  {'d dt':>8} {'95% CI':>17}  {'d ev-nv':>8} {'95% CI':>17}")
    for arm, m in sorted(r['arms'].items(), key=lambda kv: -kv[1]['joint']):
        row = (f"{arm:<18} {m['n_seeds']:>5} {m['joint']:>8.2f} {m['ev']:>8.2f} {m['dt']:>8.2f} {m['ev_novic']:>8.2f} "
               f"{m['acc_ev'] * 100:>6.2f}% {m['acc_dt'] * 100:>6.2f}% "
               + ' '.join(f"{m['family'].get(f, float('nan')):>7.0f}" for f in fams))
        for key in ('joint', 'ev', 'dt', 'ev_novic'):
            dd = m['deltas'].get(key)
            row += (f"   {dd['delta']:>+8.2f} [{dd['ci'][0]:+7.2f}, {dd['ci'][1]:+7.2f}]{'*' if dd['sig'] else ' '}"
                    if dd else f"   {'':>8} {'':>17} ")
        lines.append(row)
    return '\n'.join(lines)


def report(tag, cache, ref='E1'):
    sfile = os.path.join(RUNS, tag, 'summary.json')
    summary = json.load(open(sfile))
    table = BE.load_class_table()
    results = []
    for split in NE_SPLITS:
        try:
            data = NEData(cache, split, table)
        except FileNotFoundError:
            continue
        r = ref if ref in summary else next(iter(summary))
        results.append(split_report(tag, summary, split, data, r))
    hdr = [f'{tag} ({cache}): next-event log loss. joint = event + dt bucket; ev-novic = event loss on rows whose event '
           f'is not victory. tourn2026 has no aligned sidecar and is not reported.']
    for arm, s in summary.items():
        info = json.load(open(os.path.join(RUNS, tag, s['runs'][0] + '.json')))
        extra = f" swap_kl {info['swap_kl']:.1e}" if 'swap_kl' in info else ''
        hp = s.get('hp')
        hdr.append(f"  {arm}: {len(s['runs'])} run(s){extra}" + (f' hp {hp}' if hp else ''))
    sanity = []
    for arm, s in summary.items():
        info = json.load(open(os.path.join(RUNS, tag, s['runs'][0] + '.json')))
        if 'sanity' in info:
            sanity.append(f'  {arm}:')
            for k, v in info['sanity'].items():
                f = lambda x: '-' if x is None else f'{x:.3f}'  # noqa: E731
                sanity.append(f"    {k:<50} pred {f(v['pred_when_true'])} (freq {f(v['freq_when_true'])}) when true, "
                              f"pred {f(v['pred_when_false'])} (freq {f(v['freq_when_false'])}) when false")
    txt = '\n'.join(hdr) + '\n' + '\n'.join(format_split(r) for r in results) + '\n\nSanity (val, seed 0):\n' + '\n'.join(sanity)
    open(os.path.join(HERE, f'results_{tag}.txt'), 'w').write(txt + '\n')
    json.dump({r['split']: r for r in results}, open(os.path.join(HERE, f'results_{tag}.json'), 'w'), indent=1, default=float)
    print(txt)
    return results


# ---------------------------------------------------------------- Step 2: next-event as an auxiliary WP loss

def step2(a):
    """Win-probability GRUs (train_rnn 2a, 2b) with and without the next-event auxiliary loss
    lambda * (CE(event) + CE(dt bucket)). Every run uses the leak-free inputs (--extras lagged: lagged clock and
    snail_lag), so the lambda = 0 arms '<arm>-lag' are the controls. Architecture and optimiser come from the WP GRU
    search (--wp-study, seq_search.py study.json); lambda is picked on val WP log loss with seed 0 from --lambdas,
    then the best lambda and lambda = 0 run with every seed. Report: WP log loss vs the teacher and vs the control."""
    import train_mlp as M
    import train_rnn as RN
    from build_data import EVAL_SPLITS
    from evaluate import evaluate, write_report
    from seq_search import seq_epochs_for
    study = json.load(open(a.wp_study))
    seeds = [int(s) for s in a.seeds.split(',')]
    states = M.TrainStates(a.cache)
    encoder = M.build_encoder('std', states, 32)
    d = run_dir(a.tag)
    summary = {}
    sfile = os.path.join(d, 'summary.json')
    if os.path.exists(sfile):
        summary = json.load(open(sfile))
    for arm in a.arms.split(','):
        hp = study[arm if arm in study else '2b']['best']['hp']  # 2e: the 2b search
        bn = RN.base_name_of(arm)
        tr = RN.Games('train', bn, swap=True, cache=a.cache, states=states, extras='lagged')
        va = RN.Games('val', bn, cache=a.cache, extras='lagged')
        evs = {s: RN.Games(s, bn, cache=a.cache, extras='lagged') for s in EVAL_SPLITS}
        base_epochs = seq_epochs_for(tr.G)

        ref_summary = json.load(open(os.path.join(RUNS, a.compose_from, 'summary.json'))) if a.compose_from else {}

        def fit(lam, seed, kind='next_event'):
            b = RN.parse_args(['--cache', a.cache, '--extras', 'lagged'])
            for k, v in hp.items():
                if k == 'epoch_mult':
                    b.max_epochs = max(1, int(round(base_epochs * v)))
                else:
                    setattr(b, k, v)
            b.aux, b.aux_lambda = (kind, lam) if lam > 0 else ('1a', 0.0)
            if '+' in kind:  # composition at fixed per-part lambdas
                b.aux, sfx = compose_spec(kind, arm, ref_summary)
                b.aux_lambda = 1.0
                name = f'{arm}-{sfx}_s{seed}'
            else:
                name = f'{arm}-lag_s{seed}' if lam == 0 else f'{arm}-{AUX_SUFFIX[kind]}_lam{lam:g}_s{seed}'
            p = os.path.join(d, name + '.json')
            if os.path.exists(p) and os.path.exists(os.path.join(d, name + '.npz')):
                return name, json.load(open(p))  # resume
            print(f'== {name} hp {hp}', flush=True)
            model, info = RN.train_one(arm, seed, tr, va, encoder, b, None)
            info['hp'] = hp
            np.savez(os.path.join(d, name + '.npz'), val=RN.predict_games(model, va),
                     **{sp: RN.predict_games(model, g) for sp, g in evs.items()})
            json.dump(info, open(p, 'w'), indent=1)
            torch.save(RN.checkpoint(model, info), os.path.join(d, name + '.pt'))
            return name, info

        lams = [float(x) for x in a.lambdas.split(',')]
        fit(0.0, seeds[0])
        summary[f'{arm}-lag'] = dict(runs=[fit(0.0, s)[0] for s in seeds], lam=0.0, hp=hp)
        json.dump(summary, open(sfile, 'w'), indent=1)
        for kind in a.aux_kinds.split(','):
            if '+' in kind:
                spec, sfx = compose_spec(kind, arm, ref_summary)
                summary[f'{arm}-{sfx}'] = dict(runs=[fit(1.0, s, kind)[0] for s in seeds], lam=1.0, hp=hp,
                                               kind=spec)
                json.dump(summary, open(sfile, 'w'), indent=1)
                continue
            grid = (lams if kind == 'next_event' else
                    [float(x) for x in (a.rate_lambdas if kind in ('rates', 'snail', 'heat') else a.intent_lambdas).split(',')])
            sweep = {lam: fit(lam, seeds[0], kind)[1]['val_logloss'] for lam in grid}
            best = min(sweep, key=sweep.get)
            print(f'{arm} {kind}: val WP log loss by lambda {sweep} -> {best}', flush=True)
            summary[f'{arm}-{AUX_SUFFIX[kind]}'] = dict(runs=[fit(best, s, kind)[0] for s in seeds], lam=best, hp=hp,
                                                       sweep=sweep, kind=kind)
            json.dump(summary, open(sfile, 'w'), indent=1)
    results = []
    from train_mlp import load_preds
    for split in EVAL_SPLITS + ('val',):
        arms = {k: [load_preds(a.tag, r, split) for r in s['runs']] for k, s in summary.items()}
        base_refs = ('teacher',)
        p = os.path.join(a.cache, split, 'nl90_logit_oof.npy')
        if os.path.exists(p):
            arms['nl90'] = [np.load(p)]; base_refs += ('nl90',)
        refs = base_refs + tuple(k for k in arms if k.endswith('-lag'))
        results.append(evaluate(arms, split, refs=refs, cache=a.cache))
    refs = base_refs + tuple(k for k in summary if k.endswith('-lag'))
    hdr = (f'{a.tag}: Step 2, auxiliary losses ({a.aux_kinds}) on WP GRUs (inputs without ts_t in every arm). '
           + '; '.join(f"{k} lambda={s['lam']:g}" for k, s in summary.items())
           + '\ntourn2026 lagged inputs come from cache timestamps (approximate at each game\'s first row).')
    write_report(results, a.tag, refs=refs, header=hdr)


# ---------------------------------------------------------------- CLI

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['step0', 'train', 'search', 'report', 'step2'])
    ap.add_argument('--cache', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--arms', default=None)
    ap.add_argument('--ref', default='E1', help='reference arm of the deltas')
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--hidden', type=int, default=512)
    ap.add_argument('--layers', type=int, default=3)
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--batch', type=int, default=8192, help='rows per step (row models)')
    ap.add_argument('--batch-games', type=int, default=256, help='games per step (GRU)')
    ap.add_argument('--max-epochs', type=int, default=0, help='0 = scaling.epochs_for / seq_search.seq_epochs_for')
    ap.add_argument('--eval-steps', type=int, default=2000)
    ap.add_argument('--evals-per-epoch', type=int, default=4)
    ap.add_argument('--patience', type=int, default=5)
    ap.add_argument('--init', help='E4: WP GRU checkpoint ({seed} is replaced)')
    ap.add_argument('--probe', action='append', help='step0: name=path of a WP MLP checkpoint (repeatable)')
    ap.add_argument('--probe-modes', default='probe,ft')
    ap.add_argument('--probe-epochs', type=int, default=0)
    ap.add_argument('--lgbm-rows', type=int, default=1_000_000, help='train rows for LightGBM (plus their swaps)')
    ap.add_argument('--lgbm-lr', type=float, default=0.05)
    ap.add_argument('--lgbm-leaves', type=int, default=31)
    ap.add_argument('--lgbm-rounds', type=int, default=2000)
    ap.add_argument('--wp-study', default=os.path.join(RUNS, 'scale_n25000_std_gru', 'study.json'),
                    help='step2: seq_search.py study.json with the WP GRU configs')
    ap.add_argument('--lambdas', default='0.03,0.1,0.3', help='step2: next-event auxiliary weights to sweep')
    ap.add_argument('--aux-kinds', default='next_event',
                    help='step2: comma list of next_event, intent_next, intent_win, intent_end (build_intents.py)')
    ap.add_argument('--intent-lambdas', default='0.1,0.3,1.0', help='step2: weights to sweep for the intent kinds')
    ap.add_argument('--rate-lambdas', default='0.3,1,3', help='step2: weights to sweep for rates, snail and heat')
    ap.add_argument('--compose-from', default='',
                    help="step2: tag whose summary gives each part's lambda for compositions like next_event+intent_end")
    ap.add_argument('--trials', type=int, default=12)
    ap.add_argument('--n-init', type=int, default=6)
    ap.add_argument('--sampler-seed', type=int, default=0)
    ap.add_argument('--threads', type=int, default=min(os.cpu_count() or 1, 16))
    a = ap.parse_args(argv)
    if a.arms is None:
        a.arms = {'step0': 'marginal,lgbm,lgbm+clock', 'train': 'E1,E3', 'search': 'E1,E3', 'step2': '2b,2a'}.get(a.cmd, '')
    return a


def main(argv=None):
    a = parse_args(argv)
    torch.set_num_threads(a.threads)
    {'step0': step0, 'train': train_cmd, 'search': search_cmd, 'step2': step2,
     'report': lambda a: report(a.tag, a.cache, a.ref)}[a.cmd](a)


if __name__ == '__main__':
    main()

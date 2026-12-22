#!/usr/bin/env python3
"""Phase 2: recurrent models over each game's state sequence.

Step input: the phase-1 input encoding of the 52 features, plus log(dt since the previous state + 0.01)
and time since game start / 60 (dt of a game's first state is its time since start). Batches are 256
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
from train_mlp import (MLP, AuxTarget, TrainStates, base_arm, build_encoder, device, train_loss,  # noqa: E402
                       epoch_order, run_dir)

N_STEP_EXTRA = 2


def step_extras(ts, off):
    """(n, 2): log(dt + 0.01) and t / 60, per state; dt of a game's first state = its time since start."""
    ts = np.asarray(ts, np.float32)
    prev = np.r_[np.float32(0), ts[:-1]]
    prev[off[:-1]] = 0
    dt = np.maximum(ts - prev, 0)
    return np.stack([np.log(dt + 0.01), ts / 60], 1).astype(np.float32)


class Games:
    """Game-level view of a split. With swap=True, game g in [G, 2G) is the swap of game g - G."""

    def __init__(self, split, base_name='teacher_logit', swap=False, cache=CACHE, states=None):
        self.off = np.asarray(load_split(split, ['game_offsets'], out=cache)['game_offsets'])
        self.G = len(self.off) - 1
        self.swap = swap
        self.size = 2 * self.G if swap else self.G
        self.lengths = np.diff(self.off)
        if states is not None:  # train: virtual swaps through TrainStates
            self.states = states
        else:
            self.states = _PlainStates(load_split(split, out=cache))
        self.n = len(self.states.d['labels'])
        self.base_name = base_name
        self.extras = step_extras(self.states.d['timestamps'], self.off)

    def state_index(self, games, max_len=0):
        """Concatenated (virtual) state indices of the games, and each game's length after truncation."""
        idx, lens = [], []
        for g in games:
            b = g % self.G
            s, e = self.off[b], self.off[b + 1]
            if max_len:
                e = min(e, s + max_len)
            r = np.arange(s, e)
            idx.append(r + (self.n if g >= self.G else 0)); lens.append(e - s)
        return np.concatenate(idx), np.array(lens)

    def batch(self, games, max_len=0):
        idx, lens = self.state_index(games, max_len)
        return dict(idx=idx, lens=lens, x=torch.as_tensor(self.states.features(idx)),
                    extra=torch.as_tensor(self.extras[idx % self.n]),
                    y=torch.as_tensor(self.states.labels(idx)),
                    base=torch.as_tensor(np.asarray(self.states.array(self.base_name, idx), np.float32))
                    if self.base_name else None)


class _PlainStates:
    def __init__(self, d):
        self.d = d

    def features(self, idx):
        return np.asarray(self.d['features'][idx], np.float32)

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
        if arm in ('2b', '2d'):
            self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))
            nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
        else:
            self.head = nn.Linear(hidden, 1)
        self.aux = nn.Linear(hidden, aux_dim) if (aux_dim and arm == '2a') else None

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
    out = np.empty(games.n, np.float32)
    order = np.argsort(games.lengths)  # similar lengths per batch -> less padding
    for s in range(0, len(order), batch_games):
        b = games.batch(order[s:s + batch_games])
        logit, _, _ = model(b['x'].to(dev), b['extra'].to(dev), b['lens'],
                            b['base'].to(dev) if needs_base(model.arm) else None)
        out[b['idx']] = logit.cpu().numpy()
    return out


def needs_base(arm):
    return arm in ('2b', '2d')


def base_name_of(arm):
    return 'teacher_logit_oof' if arm == '2d' else ('teacher_logit' if arm == '2b' else None)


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
    with it the new schedule (lr a.lr, cosine over a.max_epochs) starts from warm moments and skips a.warmup,
    without it the optimiser starts fresh with a.warmup steps of linear warmup (0 if unset).
    The returned model carries .opt_state: the AdamW state at the returned (best) weights."""
    torch.manual_seed(seed); np.random.seed(seed)
    dev = device()
    trunk, lam = None, a.aux_lambda
    if arm == '2c':
        trunk, aux, info = load_trunk(trunk_path.format(seed=seed), data_games.states, a)
        lam = info['lam']
    if arm in ('2b', '2d'):
        aux = None
    if trunk is not None:
        encoder = trunk.encoder
    model = SeqModel(arm, encoder, a.hidden, a.layers, aux.dim if (aux and arm == '2a') else 0, trunk,
                     getattr(a, 'dropout', 0.0)).to(dev)
    if init_state is not None:
        model.load_state_dict(init_state)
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
    yv = np.asarray(val_games.states.d['labels'], np.float32)
    best, best_state, bad, step, t0, history, truncated = float('inf'), None, 0, 0, time.time(), [], 0
    best_opt = None
    if init_state is not None:
        pv = predict_games(model, val_games)
        best = float(F.binary_cross_entropy_with_logits(torch.as_tensor(pv, dtype=torch.float64),
                                                        torch.as_tensor(yv, dtype=torch.float64)) * 1000)
        best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        best_opt = copy.deepcopy(init_opt)
        history.append((0, best))
        print(f'  {arm} seed={seed} continuing from a snapshot: val {best:.2f}', flush=True)
    done = False
    for epoch in range(a.max_epochs):
        order = epoch_order(data_games.size, seed, epoch)
        for s in range(0, data_games.size, a.batch_games):
            games = order[s:s + a.batch_games]
            if a.max_len:
                truncated += int((data_games.lengths[games % data_games.G] > a.max_len).sum())
            b = data_games.batch(games, a.max_len)
            model.train()
            logit, pa, _ = model(b['x'].to(dev), b['extra'].to(dev), b['lens'],
                                 b['base'].to(dev) if needs_base(arm) else None)
            loss = train_loss(logit, b['y'].to(dev), aux, pa, b['idx'], lam, dev, a.kd_temp)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            if step % eval_steps == 0 or step == total:
                pv = predict_games(model, val_games)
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
                       truncated_games=truncated, max_len=a.max_len, history=history)


def checkpoint(model, info):
    """The .pt payload of a trained run: weights, info, and the AdamW state at those weights (None if unknown),
    so train_one(init_state=..., init_opt=...) can continue it."""
    return {'state_dict': model.state_dict(), 'info': info, 'optimizer': getattr(model, 'opt_state', None)}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arms', default='2a,2b')
    ap.add_argument('--input', default='std', choices=['std', 'ple-q', 'ple-t'])
    ap.add_argument('--aux', default='1a', help='phase-1 teacher term for 2a (1a = none, 1b..1f, 1s = soft-label KD with alpha = --aux-lambda, '
                         '1g:1b, 1g:1c, 1g:1s)')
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
    ap.add_argument('--max-epochs', type=int, default=10)
    ap.add_argument('--eval-steps', type=int, default=500)
    ap.add_argument('--patience', type=int, default=5)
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
        tr = Games('train', bn, swap=True, cache=a.cache, states=states)
        va = Games('val', bn, cache=a.cache)
        evs = {s: Games(s, bn, cache=a.cache) for s in EVAL_SPLITS}
        aux = AuxTarget(a.aux, states, va.states.d, a.cache) if arm == '2a' and a.aux != '1a' else None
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

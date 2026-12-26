#!/usr/bin/env python3
"""Throughput benchmark for the phase-2 GRU (train_rnn.py) on ROCm.

Loads one cache once, then for each config times K training steps (after W warmup steps), split into batch
build, forward, backward + optimizer step; and one full-val prediction pass. Each config also checks its
logits against the reference path (train_rnn.Games + SeqModel.forward) on the same fp32 batch.

config = data:mode:amp:bucket
  data    cpu (train_rnn.Games.batch, numpy + H2D) | gpu (gru_fast.GpuGames)
  mode    orig (SeqModel.forward) | packed | padded (gru_fast.seq_forward)
  amp     none | fp16 | bf16 (torch.autocast)
  bucket  0 = random batches; k = length-sorted within chunks of k batches (gru_fast.bucketed_order)

usage (through gpuq):
  python state_seq/bench_gru.py --cache state_seq/cache_scale/n25000 --arm 2b \
      --configs cpu:orig:none:0,gpu:packed:none:0,gpu:padded:none:0
"""
import argparse
import contextlib
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import gru_fast as GF  # noqa: E402
import train_rnn as R  # noqa: E402
from train_mlp import TrainStates, build_encoder, epoch_order, train_loss  # noqa: E402


def sync():
    torch.cuda.synchronize()


def amp_ctx(amp):
    if amp == 'none':
        return contextlib.nullcontext()
    return torch.autocast('cuda', dtype={'fp16': torch.float16, 'bf16': torch.bfloat16}[amp])


def forward(model, b, data, mode, arm):
    base = b['base'] if R.needs_base(arm) else None
    if data == 'cpu':
        dev = next(model.parameters()).device
        x, ex = b['x'].to(dev), b['extra'].to(dev)
        base = base.to(dev) if base is not None else None
        if mode == 'orig':
            return model(x, ex, b['lens'], base)
        # build gi/pos for seq_forward
        lens = torch.as_tensor(b['lens'], device=dev)
        N = int(b['lens'].sum())
        gi = torch.repeat_interleave(torch.arange(len(lens), device=dev), lens, output_size=N)
        pos = torch.arange(N, device=dev) - (torch.cumsum(lens, 0) - lens)[gi]
        b = dict(b, x=x, extra=ex, gi=gi, pos=pos)
        return GF.seq_forward(model, b, mode, base)
    if mode == 'orig':
        return model(b['x'], b['extra'], b['lens'], base)
    return GF.seq_forward(model, b, mode, base)


def run_config(cfg, a, tr, gtr, va, gva, enc_state, dev):
    data, mode, amp, bucket = cfg.split(':'); bucket = int(bucket)
    torch.manual_seed(0)
    enc = enc_state()
    model = R.SeqModel(a.arm, enc, a.hidden, a.layers).to(dev)
    # 2b/2e heads start at zero, which would hide forward differences: perturb for the check
    with torch.no_grad():
        for p in model.head.parameters():
            p.normal_(0, 0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda', enabled=(amp == 'fp16'))
    src = tr if data == 'cpu' else gtr
    order = epoch_order(tr.size, 0, 0)
    batches = GF.bucketed_order(order, lambda g: tr.lengths[g % tr.G], a.batch_games, bucket, 0)

    # equivalence vs reference on the first batch (fp32, eval mode)
    model.eval()
    with torch.no_grad():
        rb = tr.batch(batches[0])
        ref, _, _ = forward(model, rb, 'cpu', 'orig', a.arm)
        fb = src.batch(batches[0])
        got, _, _ = forward(model, fb, data, mode, a.arm)
        with amp_ctx(amp):
            got_amp, _, _ = forward(model, fb, data, mode, a.arm)
        maxdiff = float((ref - got.float()).abs().max())
        maxdiff_amp = float((ref - got_amp.float()).abs().max())

    T = dict(batch=0., fwd=0., bwd=0.)
    nstates, pad_states = 0, 0
    for i in range(a.warmup + a.steps):
        if i == a.warmup:
            sync(); T = {k: 0. for k in T}; nstates = pad_states = 0; t_all = time.time()
        games = batches[i]
        t0 = time.time()
        b = src.batch(games)
        sync(); t1 = time.time()
        model.train()
        with amp_ctx(amp):
            logit, pa, h = forward(model, b, data, mode, a.arm)
            loss = train_loss(logit.float(), b['y'].to(dev), None, pa, b['idx'], 0.0, dev)
        sync(); t2 = time.time()
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sync(); t3 = time.time()
        T['batch'] += t1 - t0; T['fwd'] += t2 - t1; T['bwd'] += t3 - t2
        nstates += int(b['lens'].sum()); pad_states += len(b['lens']) * int(b['lens'].max())
    wall = time.time() - t_all
    res = dict(cfg=cfg, per_step_ms={k: round(1000 * v / a.steps, 1) for k, v in T.items()},
               step_ms=round(1000 * wall / a.steps, 1), states_per_s=round(nstates / wall),
               pad_fill=round(nstates / pad_states, 3), maxdiff_fp32=maxdiff, maxdiff_amp=maxdiff_amp,
               peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    if a.val:
        sync(); t = time.time()
        model.eval()
        vsrc = va if data == 'cpu' else gva
        order = np.argsort(va.lengths)
        with torch.no_grad(), amp_ctx(amp):
            for s in range(0, len(order), 256):
                vb = vsrc.batch(order[s:s + 256])
                logit, _, _ = forward(model, vb, data, mode, a.arm)
                logit.float().cpu()
        sync(); res['val_predict_s'] = round(time.time() - t, 2)
    torch.cuda.reset_peak_memory_stats()
    print(json.dumps(res), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default=os.path.join(HERE, 'cache_scale', 'n25000'))
    ap.add_argument('--arm', default='2b')
    ap.add_argument('--hidden', type=int, default=256)
    ap.add_argument('--layers', type=int, default=2)
    ap.add_argument('--batch-games', type=int, default=256)
    ap.add_argument('--extras', default='wp')
    ap.add_argument('--steps', type=int, default=30)
    ap.add_argument('--warmup', type=int, default=5)
    ap.add_argument('--val', type=int, default=1)
    ap.add_argument('--configs', default='cpu:orig:none:0,gpu:packed:none:0,gpu:padded:none:0')
    ap.add_argument('--out')
    a = ap.parse_args()
    dev = torch.device('cuda')
    t = time.time()
    states = TrainStates(a.cache)
    enc = build_encoder('std', states)

    def enc_state():
        return copy.deepcopy(enc)
    bn = R.base_name_of(a.arm)
    tr = R.Games('train', bn, swap=True, cache=a.cache, states=states, extras=a.extras)
    va = R.Games('val', bn, cache=a.cache, extras=a.extras)
    t1 = time.time()
    gtr, gva = GF.GpuGames(tr, dev), GF.GpuGames(va, dev)
    sync()
    print(f'load {t1 - t:.1f}s, to GPU {time.time() - t1:.1f}s; train {tr.n} states, val {va.n}; '
          f'{torch.cuda.get_device_name(0)} torch {torch.__version__} hip {torch.version.hip}', flush=True)
    results = [run_config(c, a, tr, gtr, va, gva, enc_state, dev) for c in a.configs.split(',')]
    if a.out:
        json.dump(dict(args=vars(a), results=results), open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()

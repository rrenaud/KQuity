#!/usr/bin/env python3
"""Phase 1: per-state MLPs distilled from the LightGBM teacher (no history).

Model: input encoding -> 3 x [Linear 256, SiLU, Dropout 0.1] -> logit head (+ auxiliary head).
Loss: BCE on the true label + lambda * auxiliary loss. AdamW (lr 1e-3, wd 1e-4), cosine schedule, batch
8,192 states, early stopping on val log loss (checked every --eval-steps steps, patience --patience).

Inputs (--input):
  std    standardized features (train mean / SD over original + swapped states)
  ple-q  piecewise-linear encoding with bins at train quantiles (--ple-bins per feature)
  ple-t  piecewise-linear encoding with bins at the teacher's split thresholds (at most --ple-bins per
         feature, evenly spaced in the sorted threshold list). Features with no bins (constant, or never
         split on) pass through standardized.

Arms (auxiliary target, always plus BCE on the true label). Regression targets are z-scored per
dimension with train statistics, so one lambda grid fits every arm:
  1a  none
  1b  MSE on teacher_logit
  1c  MSE on contrib (100 per-tree leaf values)
  1d  cross-entropy on leaves: 100 heads x 100-way (one Linear 256 -> 10,000, reshaped)
  1e  MSE on SVD-32 of the leaf one-hot (TruncatedSVD fit on train states only)
  1f  MSE on a 32-d leaf embedding: EmbeddingBag(10,000, 32, sum) -> Linear(32, 100) pretrained to
      reconstruct contrib from the leaf indices, then frozen
  1s  soft-label distillation on the main head (no aux head): (1 - a) * BCE(z, y) + a * T^2 * BCE(z / T,
      sigmoid(z_teacher / T)); a sweeps --kd-alphas (1.0 = pure distillation, no real labels), T = --kd-temp
  1g:<arm>  <arm> (1b, 1c or 1s) with out-of-fold teacher targets (build_data.py --oof). Leaf-based arms
      have no OOF version: the 5 fold models have different trees.

Symmetry augmentation is virtual: index i >= n is the swap of state i - n (symmetry.swap_teams), with
targets from the recomputed *_swap teacher arrays. Data order depends only on the seed, so arms are
paired.

usage:
  python state_seq/train_mlp.py --arms 1a,1b,1c,1d,1e,1f --input std --seeds 0,1,2 --sweep
  python state_seq/train_mlp.py --arms 1g:1c --input ple-t --seeds 0,1,2 --lambdas 0.3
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

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO); sys.path.insert(0, HERE)
from build_data import CACHE, EVAL_SPLITS, load_split  # noqa: E402
from symmetry import SWAP_PERM, SWAP_SIGN  # noqa: E402

RUNS = os.path.join(HERE, 'runs')
N_TREES, N_LEAVES = 100, 100  # the preferred teacher; a scaling.py cache records its own in meta.json


def tree_shape(cache):
    """(n_trees, n_leaves) of the teacher a cache was built with."""
    meta = os.path.join(cache, 'meta.json')
    m = json.load(open(meta)) if os.path.exists(meta) else {}
    return m.get('n_trees', N_TREES), m.get('num_leaves', N_LEAVES)


def aux_dim(kind, n_trees=N_TREES, n_leaves=N_LEAVES):
    # 1s (soft-label distillation) acts on the main head, so it has no auxiliary head
    return {'1a': 0, '1b': 1, '1c': n_trees, '1d': n_trees * n_leaves, '1e': 32, '1f': 32, '1s': 0}[kind]


def train_loss(logit, y, aux, pa, idx, lam, dev, kd_temp=1.0):
    """BCE on the real labels plus the arm's teacher term.

    1s (soft-label KD, Hinton et al. 2015 for a binary output): lam is the mixing weight alpha in [0, 1],
      (1 - alpha) * BCE(z, y) + alpha * T^2 * BCE(z / T, sigmoid(z_teacher / T)).
      alpha = 0 is 1a (labels only); alpha = 1 is pure distillation.
    other arms: BCE(z, y) + lam * aux.loss(aux head, target)."""
    bce = F.binary_cross_entropy_with_logits(logit, y)
    if aux is None or not aux.name or lam <= 0:
        return bce
    if aux.kind == '1s':
        T = kd_temp
        soft = torch.sigmoid(aux.train(idx).to(dev) / T)
        return (1 - lam) * bce + lam * T * T * F.binary_cross_entropy_with_logits(logit / T, soft)
    if pa is None:
        return bce
    return bce + lam * aux.loss(pa, aux.train(idx).to(dev))


def device():
    """cuda (ROCm too) if available; STATE_SEQ_DEVICE=cpu forces CPU (small-N trials outside the GPU queue)."""
    if os.environ.get('STATE_SEQ_DEVICE') == 'cpu':
        return torch.device('cpu')
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def base_arm(arm):
    return arm.split(':')[1] if arm.startswith('1g:') else arm


# ---------------------------------------------------------------- input encodings

class Standardize(nn.Module):
    def __init__(self, mu, sd):
        super().__init__()
        self.register_buffer('mu', torch.as_tensor(mu, dtype=torch.float32))
        self.register_buffer('sd', torch.as_tensor(sd, dtype=torch.float32))
        self.out_dim = len(mu)

    def forward(self, x):
        return (x - self.mu) / self.sd


class PLE(nn.Module):
    """Piecewise-linear encoding (Gorishniy et al. 2022): feature f with edges e_0 < ... < e_k becomes k
    components clamp((x - e_{j-1}) / (e_j - e_{j-1}), 0, 1). Features without edges pass through standardized."""

    def __init__(self, edges, mu, sd):
        super().__init__()
        fidx, lo, hi, plain = [], [], [], []
        for f, e in enumerate(edges):
            if len(e) >= 2:
                fidx += [f] * (len(e) - 1); lo += list(e[:-1]); hi += list(e[1:])
            else:
                plain.append(f)
        self.register_buffer('fidx', torch.as_tensor(fidx, dtype=torch.long))
        self.register_buffer('lo', torch.as_tensor(lo, dtype=torch.float32))
        self.register_buffer('width', torch.as_tensor(np.maximum(np.array(hi) - np.array(lo), 1e-6), dtype=torch.float32))
        self.register_buffer('plain', torch.as_tensor(plain, dtype=torch.long))
        self.register_buffer('mu', torch.as_tensor(np.asarray(mu)[plain], dtype=torch.float32))
        self.register_buffer('sd', torch.as_tensor(np.asarray(sd)[plain], dtype=torch.float32))
        self.out_dim = len(fidx) + len(plain)

    def forward(self, x):
        enc = ((x[:, self.fidx] - self.lo) / self.width).clamp(0, 1)
        return torch.cat([enc, (x[:, self.plain] - self.mu) / self.sd], 1)


def ple_edges(kind, X_sample, max_bins, thresholds=None):
    edges = []
    for f in range(X_sample.shape[1]):
        col = X_sample[:, f]
        lo, hi = float(col.min()), float(col.max())
        if hi <= lo:
            edges.append(np.array([])); continue
        if kind == 'ple-q':
            inner = np.unique(np.quantile(col, np.linspace(0, 1, max_bins + 1)[1:-1]))
        else:
            t = thresholds[f]
            if len(t) > max_bins - 1:
                t = t[np.unique(np.linspace(0, len(t) - 1, max_bins - 1).round().astype(int))]
            inner = t
        inner = inner[(inner > lo) & (inner < hi)]
        edges.append(np.unique(np.r_[lo, inner, hi]) if len(inner) or kind == 'ple-q' else np.array([]))
    return edges


def build_encoder(kind, data, max_bins=32):
    """Input encoder fit on train (original + swapped) states."""
    Xs = data.sample_features(1_000_000)
    mu = Xs.mean(0); sd = Xs.std(0); sd[sd < 1e-6] = 1.0
    if kind == 'std':
        return Standardize(mu, sd)
    thr = None
    if kind == 'ple-t':
        import teacher as T
        # a cache built by scaling.py carries its own (size-matched) teacher
        own = os.path.join(data.cache, 'teacher.mdl')
        thr = T.split_thresholds(T.load_teacher(own, n_trees=None) if os.path.exists(own) else T.load_teacher())
    return PLE(ple_edges(kind, Xs, max_bins, thr), mu, sd)


# ---------------------------------------------------------------- data

def swap_of(width):
    """(permutation, sign) of symmetry.swap_teams for 52, 54 or 60 features."""
    import symmetry as SY
    perm, sign = {52: (SWAP_PERM, SWAP_SIGN), 54: (SY.SWAP_PERM_54, SY.SWAP_SIGN_54),
                  60: (SY.SWAP_PERM_60, SY.SWAP_SIGN_60)}[width]
    return np.asarray(perm), np.asarray(sign, np.float32)


class TrainStates:
    """The train split with virtual symmetry augmentation: index i in [n, 2n) is the swap of state i - n."""

    def __init__(self, cache=CACHE, swap=True, split='train', rows=None, features='features'):
        self.cache = cache
        self.d = load_split(split, out=cache)
        self.fkey = features  # e.g. features60_lag (add_features60.py); the swap follows its width
        self.rows = rows  # sample_features draws from these states only (a CV fold's training games)
        self.n = len(self.d['labels'])
        self.swap = swap
        self.size = 2 * self.n if swap else self.n
        self.perm, self.sign = swap_of(self.d[features].shape[1])

    def _split(self, idx):
        idx = np.asarray(idx)
        s = idx >= self.n
        return idx % self.n, s

    def features(self, idx):
        base, s = self._split(idx)
        X = np.asarray(self.d[self.fkey][base], np.float32)
        if s.any():
            X[s] = X[s][:, self.perm] * self.sign
        return X

    def labels(self, idx):
        base, s = self._split(idx)
        y = np.asarray(self.d['labels'][base]).astype(np.float32)
        y[s] = 1 - y[s]
        return y

    def array(self, name, idx):
        """Per-state array `name`, taking `name + '_swap'` for swapped indices."""
        base, s = self._split(idx)
        out = np.asarray(self.d[name][base])
        if s.any():
            out = out.copy(); out[s] = np.asarray(self.d[name + '_swap'][base[s]])
        return out

    def sample_features(self, k, seed=0):
        if self.rows is not None:
            pool = np.r_[self.rows, self.rows + self.n] if self.swap else np.asarray(self.rows)
            idx = np.sort(np.random.default_rng(seed).choice(pool, size=min(k, len(pool)), replace=False))
            return self.features(idx)
        idx = np.sort(np.random.default_rng(seed).choice(self.size, size=min(k, self.size), replace=False))
        return self.features(idx)


def leaf_cols(leaves, n_leaves=N_LEAVES):
    return leaves.astype(np.int64) + (np.arange(leaves.shape[1]) * n_leaves)[None, :]


def _onehot(leaves, n_leaves=N_LEAVES):
    import scipy.sparse as sp
    n, t = leaves.shape
    return sp.csr_matrix((np.ones(n * t, np.float32), leaf_cols(leaves, n_leaves).ravel(),
                          np.arange(0, n * t + 1, t)), shape=(n, t * n_leaves))


def derived_targets(kind, data, val, cache=CACHE, block=500_000):
    """SVD-32 ('1e') or leaf-embedding ('1f') targets for train (+swap) and val, cached as float16."""
    d = os.path.join(cache, 'train')
    names = [f'{kind}32', f'{kind}32_swap']
    if all(os.path.exists(os.path.join(d, n + '.npy')) for n in names) and \
            os.path.exists(os.path.join(cache, 'val', f'{kind}32.npy')):
        return
    rng = np.random.default_rng(0)
    fit_idx = np.sort(rng.choice(data.size, size=min(1_000_000, data.size), replace=False))
    leaves_fit = data.array('leaves', fit_idx)
    _, nl = tree_shape(cache)
    if kind == 'svd':
        from sklearn.decomposition import TruncatedSVD
        model = TruncatedSVD(32, random_state=0).fit(_onehot(leaves_fit, nl))
        f = lambda L: model.transform(_onehot(L, nl)).astype(np.float32)  # noqa: E731
    else:
        f = pretrain_leaf_embedding(leaves_fit, data.array('contrib', fit_idx), n_leaves=nl)
    for src, name, dst in (('leaves', f'{kind}32', d), ('leaves_swap', f'{kind}32_swap', d),
                           ('leaves', f'{kind}32', os.path.join(cache, 'val'))):
        L = (data.d if dst == d else val)[src]
        out = np.empty((len(L), 32), np.float16)
        for s in range(0, len(L), block):
            out[s:s + block] = f(np.asarray(L[s:s + block]))
        np.save(os.path.join(dst, name + '.npy'), out)
    data.d = load_split('train', out=cache)
    print(f'{kind}32 targets built', flush=True)


def pretrain_leaf_embedding(leaves, contrib, epochs=5, batch=4096, seed=0, n_leaves=N_LEAVES):
    """EmbeddingBag(10,000, 32, sum) -> Linear(32, 100), trained to reconstruct z-scored contrib."""
    torch.manual_seed(seed)
    dev = device()
    c = contrib.astype(np.float32)
    mu, sd = c.mean(0), c.std(0) + 1e-6
    n_trees = leaves.shape[1]
    emb = nn.EmbeddingBag(n_trees * n_leaves, 32, mode='sum').to(dev)
    dec = nn.Linear(32, n_trees).to(dev)
    opt = torch.optim.Adam(list(emb.parameters()) + list(dec.parameters()), lr=3e-3)
    cols = torch.as_tensor(leaf_cols(leaves, n_leaves)); tgt = torch.as_tensor((c - mu) / sd)
    for ep in range(epochs):
        perm = torch.randperm(len(cols)); tot = 0.0
        for s in range(0, len(cols), batch):
            i = perm[s:s + batch]
            loss = F.mse_loss(dec(emb(cols[i].to(dev))), tgt[i].to(dev))
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(i)
        print(f'  leaf embedding epoch {ep}: reconstruction MSE (z-scored contrib) {tot / len(cols):.4f}', flush=True)
    emb.eval()

    def f(L):
        with torch.no_grad():
            return emb(torch.as_tensor(leaf_cols(L, n_leaves)).to(dev)).cpu().numpy().astype(np.float32)
    return f


class AuxTarget:
    """Fetches (and z-scores) the auxiliary target of an arm for train indices and for val."""

    def __init__(self, arm, data, val, cache=CACHE):
        self.arm, self.kind = arm, base_arm(arm)
        oof = arm.startswith('1g:')
        if oof and self.kind not in ('1b', '1c', '1s'):
            raise ValueError('1g supports 1b, 1c and 1s only (OOF leaves are not comparable across fold models)')
        self.name = {'1a': None, '1b': 'teacher_logit', '1c': 'contrib', '1d': 'leaves', '1e': 'svd32',
                     '1f': 'emb32', '1s': 'teacher_logit'}[self.kind]
        if self.name and oof:
            self.name += '_oof'
        if self.kind in ('1e', '1f'):
            derived_targets('svd' if self.kind == '1e' else 'emb', data, val, cache)
        self.data, self.val = data, val
        self.n_trees, self.n_leaves = tree_shape(cache)
        self.dim = aux_dim(self.kind, self.n_trees, self.n_leaves)
        self.mu = self.sd = None
        if self.name and self.kind not in ('1d', '1s'):
            s = np.sort(np.random.default_rng(1).choice(data.size, size=min(1_000_000, data.size), replace=False))
            v = self._raw(s).astype(np.float64)
            self.mu = v.mean(0).astype(np.float32); self.sd = (v.std(0) + 1e-6).astype(np.float32)

    def _raw(self, idx):
        v = self.data.array(self.name, idx)
        return v.reshape(len(idx), -1)

    def _fix(self, v):
        if self.kind == '1d':
            return torch.as_tensor(v.astype(np.int64))
        if self.kind == '1s':  # raw teacher logit: the soft label is sigmoid(logit / T)
            return torch.as_tensor(v.astype(np.float32).reshape(-1))
        return torch.as_tensor((v.astype(np.float32) - self.mu) / self.sd)

    def train(self, idx):
        return None if self.name is None else self._fix(self._raw(idx))

    def loss(self, pred, tgt):
        if self.kind == '1d':
            return F.cross_entropy(pred.view(-1, self.n_leaves), tgt.view(-1))
        return F.mse_loss(pred, tgt)


# ---------------------------------------------------------------- model

class MLP(nn.Module):
    def __init__(self, encoder, aux_dim, hidden=256, layers=3, dropout=0.1):
        super().__init__()
        self.encoder = encoder
        mods, d = [], encoder.out_dim
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.SiLU(), nn.Dropout(dropout)]
            d = hidden
        self.trunk = nn.Sequential(*mods)
        self.head = nn.Linear(hidden, 1)
        self.aux = nn.Linear(hidden, aux_dim) if aux_dim else None
        self.hidden = hidden

    def forward(self, x):
        h = self.trunk(self.encoder(x))
        return self.head(h).squeeze(-1), (self.aux(h) if self.aux is not None else None), h


@torch.no_grad()
def predict_logits(model, X, batch=65_536):
    model.eval()
    dev = next(model.parameters()).device
    out = np.empty(len(X), np.float32)
    for s in range(0, len(X), batch):
        out[s:s + batch] = model(torch.as_tensor(np.asarray(X[s:s + batch], np.float32)).to(dev))[0].cpu().numpy()
    return out


def bce_mn(logit, y):
    """Mean per-state log loss, milli-nats."""
    return float(F.binary_cross_entropy_with_logits(torch.as_tensor(logit, dtype=torch.float64),
                                                    torch.as_tensor(y, dtype=torch.float64)) * 1000)


def epoch_order(size, seed, epoch):
    g = torch.Generator().manual_seed(seed * 1_000_003 + epoch)
    return torch.randperm(size, generator=g).numpy()


def train_one(arm, lam, seed, enc_kind, data, val, a, encoder=None):
    """Train one (arm, lambda, seed); return (model, info)."""
    torch.manual_seed(seed); np.random.seed(seed)
    dev = device()
    aux = AuxTarget(arm, data, val, a.cache)
    encoder = encoder if encoder is not None else build_encoder(enc_kind, data, a.ple_bins)
    model = MLP(encoder, aux.dim, a.hidden, a.layers, a.dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps_per_epoch = math.ceil(data.size / a.batch)
    total = steps_per_epoch * a.max_epochs
    # small N overfits within 1-2 epochs, so evaluate (and checkpoint) several times per epoch
    eval_steps = min(a.eval_steps, max(10, math.ceil(steps_per_epoch / a.evals_per_epoch)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    Xv = np.asarray(val['features']); yv = np.asarray(val['labels'], np.float32)
    best, best_state, bad, step, t0 = float('inf'), None, 0, 0, time.time()
    history = []  # (step, val log loss mn, mean train label-BCE mn since the previous eval, with dropout)
    tr_sum, tr_n = torch.zeros((), device=dev), 0
    done = False
    for epoch in range(a.max_epochs):
        order = epoch_order(data.size, seed, epoch)
        for s in range(0, data.size, a.batch):
            idx = np.sort(order[s:s + a.batch])
            x = torch.as_tensor(data.features(idx)).to(dev); y = torch.as_tensor(data.labels(idx)).to(dev)
            model.train()
            logit, pa, _ = model(x)
            loss = train_loss(logit, y, aux, pa, idx, lam, dev, a.kd_temp)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); step += 1
            tr_sum += F.binary_cross_entropy_with_logits(logit.detach(), y); tr_n += 1
            if step % eval_steps == 0 or step == total:
                v = bce_mn(predict_logits(model, Xv), yv)
                history.append((step, v, float(tr_sum) * 1000 / max(tr_n, 1)))
                tr_sum.zero_(); tr_n = 0
                if v < best - 1e-4:
                    best, bad = v, 0
                    best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
                else:
                    bad += 1
                print(f'  {arm} lam={lam} seed={seed} step {step}/{total} ep {epoch} val {v:.2f} '
                      f'(best {best:.2f}) {time.time() - t0:.0f}s', flush=True)
                if bad >= a.patience:
                    done = True; break
        if done:
            break
    model.load_state_dict(best_state)
    return model, dict(arm=arm, lam=lam, seed=seed, input=enc_kind, val_logloss=best, steps=step, total_steps=total,
                       eval_steps=eval_steps, lr=a.lr, wd=a.wd, dropout=a.dropout, hidden=a.hidden, layers=a.layers,
                       seconds=time.time() - t0, history=history)


def run_dir(tag):
    d = os.path.join(RUNS, tag)
    os.makedirs(d, exist_ok=True)
    return d


def save_run(tag, name, model, info, evals):
    d = run_dir(tag)
    np.savez(os.path.join(d, f'{name}.npz'), **{s: predict_logits(model, X) for s, X in evals.items()})
    torch.save({'state_dict': model.state_dict(), 'info': info, 'encoder': type(model.encoder).__name__},
               os.path.join(d, f'{name}.pt'))
    json.dump(info, open(os.path.join(d, f'{name}.json'), 'w'), indent=1)


def load_preds(tag, name, split):
    return np.load(os.path.join(RUNS, tag, f'{name}.npz'))[split]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arms', default='1a,1b,1c,1d,1e,1f')
    ap.add_argument('--input', default='std', choices=['std', 'ple-q', 'ple-t'])
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--sweep', action='store_true', help='sweep lambda on val with the first seed, then fix it')
    ap.add_argument('--lambdas', default='0.1,0.3,1.0')
    ap.add_argument('--batch', type=int, default=8192)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--hidden', type=int, default=256)
    ap.add_argument('--layers', type=int, default=3)
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--ple-bins', type=int, default=32)
    ap.add_argument('--kd-temp', type=float, default=1.0, help='temperature T of the 1s soft-label loss')
    ap.add_argument('--kd-alphas', default='0.3,0.7,1.0', help='1s mixing weights (its lambda grid)')
    ap.add_argument('--max-epochs', type=int, default=10)
    ap.add_argument('--eval-steps', type=int, default=2000)
    ap.add_argument('--evals-per-epoch', type=int, default=4, help='at least this many val evals per epoch')
    ap.add_argument('--patience', type=int, default=5)
    ap.add_argument('--tag', help='run/results tag (default phase1_<input>)')
    ap.add_argument('--cache', default=CACHE)
    ap.add_argument('--threads', type=int, default=min(os.cpu_count() or 1, 16))
    return ap.parse_args(argv)


def main(argv=None):
    from evaluate import evaluate, write_report
    a = parse_args(argv)
    torch.set_num_threads(a.threads)
    tag = a.tag or f'phase1_{a.input}'
    seeds = [int(s) for s in a.seeds.split(',')]
    lambdas = [float(x) for x in a.lambdas.split(',')]
    data = TrainStates(a.cache)
    val = load_split('val', out=a.cache)
    evals = {s: np.asarray(load_split(s, ['features'], out=a.cache)['features']) for s in EVAL_SPLITS}
    evals['val'] = np.asarray(val['features'])
    print(f'train {data.n} states ({data.size} with swaps), val {len(val["labels"])}, device {device()}', flush=True)
    encoder = build_encoder(a.input, data, a.ple_bins)
    print(f'input {a.input}: {encoder.out_dim} dims', flush=True)
    summary = {}
    for arm in a.arms.split(','):
        grid = [float(x) for x in a.kd_alphas.split(',')] if base_arm(arm) == '1s' else lambdas
        lam_grid = [0.0] if base_arm(arm) == '1a' else (grid if a.sweep else grid[:1])
        sweep = {}
        for lam in lam_grid:
            model, info = train_one(arm, lam, seeds[0], a.input, data, val, a, encoder)
            sweep[lam] = info['val_logloss']
            save_run(tag, f'{arm}_lam{lam:g}_s{seeds[0]}', model, info, evals)
        lam = min(sweep, key=sweep.get)
        print(f'{arm}: lambda sweep {sweep} -> {lam}', flush=True)
        for seed in seeds[1:]:
            model, info = train_one(arm, lam, seed, a.input, data, val, a, encoder)
            save_run(tag, f'{arm}_lam{lam:g}_s{seed}', model, info, evals)
        summary[arm] = dict(lam=lam, sweep=sweep, runs=[f'{arm}_lam{lam:g}_s{s}' for s in seeds])
    sfile = os.path.join(run_dir(tag), 'summary.json')
    if os.path.exists(sfile):
        summary = {**json.load(open(sfile)), **summary}
    json.dump(summary, open(sfile, 'w'), indent=1)
    report(tag, summary, a.cache)


def report(tag, summary, cache=CACHE):
    from evaluate import evaluate, write_report
    results = []
    for split in EVAL_SPLITS + ('val',):
        arms = {arm: [load_preds(tag, r, split) for r in s['runs']] for arm, s in summary.items()}
        refs = ('teacher', '1a') if '1a' in arms else ('teacher',)
        results.append(evaluate(arms, split, refs=refs, cache=cache))
    hdr = f'{tag}: ' + ', '.join(f"{arm} lambda={s['lam']:g}" for arm, s in summary.items())
    write_report(results, tag, refs=('teacher', '1a') if '1a' in summary else ('teacher',), header=hdr)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Learn per-hole berry difficulty weights by gradient descent on win-probability log loss.

The shipped weights (berry_difficulty_weights.json, "lasthole") come from a proxy: the
median wait when a hole is a team's last open one. Here the weights are fit to the
win model's own log loss instead.

LightGBM's output is piecewise constant in its inputs, so the weights can't be learned
through the trees directly. Instead (cross-fitting):

  1. Split training games into folds A and B. Train trees on the 52 base features on
     each fold and predict the other, giving an out-of-fold margin F(x) per state.
  2. Freeze F and fit   logit = F(x) + h(z) - h(swap z)   by gradient descent, where
     z = (adj_blue(w), adj_gold(w), raw_blue, raw_gold, F, map) and
     adj(w) = 12 - sum_s w_s * empty_s.   h is a small MLP; the antisymmetric form keeps
     the head consistent with blue/gold symmetry. w = exp(theta) / mean(exp(theta))
     per map (positive, mean 1), with an L2 prior on log w toward the lasthole weights.
  3. Freeze w, rebuild the two adjusted-count features, and train/evaluate the 54-feature
     model with the repo's standard protocol, against the 52-feature baseline and the
     lasthole weights, over several seeds.

    python berry_slot_analysis/learn_weights.py \
        --qf ../KQ_hivemind_data/quality_filtered/encoded/all_games.kqg \
        --holdout ../KQ_hivemind_data/late_tournament_games/encoded/all_games.kqg
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, HERE]

import lightgbm as lgb
import numpy as np
import torch

import event_codec as ec
from difficulty_feature import (materialize, swap_with_bits, logloss, evaluate,
                                MAP_ONE_HOT_COLS, BLUE_FOOD, GOLD_FOOD, NB)

MAPS = ['map_day', 'map_night', 'map_dusk', 'map_twilight']   # one-hot order in fast_materialize
LGB_PARAMS = {'num_leaves': 100, 'objective': 'binary', 'metric': 'binary_logloss',
              'boosting': 'gbdt', 'verbose': -1}


def load_lasthole():
    d = json.load(open(os.path.join(ROOT, 'berry_difficulty_weights.json')))
    return np.array([d[m] for m in MAPS], np.float64)          # (4, 12)


def adj_features(X, W):
    """(N, 2) adjusted counts for a (4, 12) weight table; mirrors fast_materialize."""
    Wr = W[X[:, MAP_ONE_HOT_COLS].argmax(1)]
    return np.stack([np.round(12.0 - ((1.0 - X[:, o:o + 12]) * Wr).sum(1), 6)
                     for o in (NB, NB + 12)], 1).astype(np.float32)


def train_trees(X, y, seed, threads, rounds=100):
    p = dict(LGB_PARAMS, seed=seed, num_threads=threads)
    return lgb.train(p, lgb.Dataset(X, y, free_raw_data=True), num_boost_round=rounds)


def augment(X, y):
    Xs, ys = swap_with_bits(X, y)
    return np.vstack([X, Xs]), np.concatenate([y, ys])


# ---------------------------------------------------------------- the differentiable head

class Head(torch.nn.Module):
    def __init__(self, W0, learn_maps, hidden=32):
        super().__init__()
        self.theta = torch.nn.Parameter(torch.log(torch.tensor(W0, dtype=torch.float32)))
        self.register_buffer('theta0', torch.log(torch.tensor(W0, dtype=torch.float32)))
        self.register_buffer('learn', torch.tensor([[m in learn_maps] for m in MAPS], dtype=torch.float32))
        self.mlp = torch.nn.Sequential(torch.nn.Linear(9, hidden), torch.nn.SiLU(),
                                       torch.nn.Linear(hidden, hidden), torch.nn.SiLU(),
                                       torch.nn.Linear(hidden, 1))

    def weights(self):
        th = self.learn * self.theta + (1 - self.learn) * self.theta0   # frozen maps keep lasthole
        w = torch.exp(th)
        return w / w.mean(1, keepdim=True)

    def forward(self, empty_b, empty_g, raw_b, raw_g, F, map_oh, map_idx):
        Wr = self.weights()[map_idx]
        adj_b = 12 - (empty_b * Wr).sum(1)
        adj_g = 12 - (empty_g * Wr).sum(1)
        z = torch.stack([adj_b / 12, adj_g / 12, raw_b / 12, raw_g / 12, F / 4], 1)
        zs = torch.stack([adj_g / 12, adj_b / 12, raw_g / 12, raw_b / 12, -F / 4], 1)
        h = self.mlp(torch.cat([z, map_oh], 1)) - self.mlp(torch.cat([zs, map_oh], 1))
        return F + h.squeeze(1)

    def prior(self):
        return (((self.theta - self.theta0) * self.learn) ** 2).sum()


def tensors(X, F):
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a, np.float32))
    map_oh = X[:, MAP_ONE_HOT_COLS]
    return (t(1 - X[:, NB:NB + 12]), t(1 - X[:, NB + 12:NB + 24]), t(X[:, BLUE_FOOD]),
            t(X[:, GOLD_FOOD]), t(F), t(map_oh), torch.from_numpy(map_oh.argmax(1)))


def fit_head(T, y, W0, learn_maps, lam, epochs, seed, learn_w=True):
    torch.manual_seed(seed)
    head = Head(W0, learn_maps)
    head.theta.requires_grad_(learn_w)
    opt = torch.optim.Adam([{'params': head.mlp.parameters(), 'lr': 3e-3},
                            {'params': [head.theta], 'lr': 2e-2 if learn_w else 0.0}])
    yt = torch.from_numpy(y.astype(np.float32))
    n, bs = len(y), 32768
    bce = torch.nn.BCEWithLogitsLoss()
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            loss = bce(head(*(a[idx] for a in T)), yt[idx])
            obj = loss + lam * head.prior()
            opt.zero_grad(); obj.backward(); opt.step()
            tot += loss.item() * len(idx)
        print(f'    epoch {ep}: head log loss {tot / n:.5f}', flush=True)
    with torch.no_grad():
        full = bce(head(*T), yt).item()
    return head, full


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--qf', required=True)
    ap.add_argument('--holdout', required=True)
    ap.add_argument('--holdout-ids', default=os.path.join(ROOT, 'late_tournament_games/late_tournament_game_events_game_ids.txt'))
    ap.add_argument('--max-train-games', type=int, default=160000)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--drop', type=float, default=0.9)
    ap.add_argument('--lam', type=float, default=1e-4, help='L2 on log w toward lasthole')
    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--jobs', type=int, default=os.cpu_count())
    ap.add_argument('--out', default=os.path.join(HERE, 'learn_weights_results.json'))
    args = ap.parse_args()
    t0 = time.time()
    log = lambda s: print(f'{s}  [{time.time() - t0:.0f}s]', flush=True)

    hold_ids = {int(l) for l in open(args.holdout_ids) if l.strip()}
    entries = [(g, d) for g, d in ec.read_packed_games(args.qf) if g not in hold_ids]
    rng = np.random.default_rng(12345)
    is_val = rng.random(len(entries)) < 0.10
    val_e = [e for e, v in zip(entries, is_val) if v]
    train_e = [e for e, v in zip(entries, is_val) if not v]
    rng.shuffle(train_e)
    train_e = train_e[:args.max_train_games]
    hold_e = list(ec.read_packed_games(args.holdout))
    log(f'train {len(train_e)}  qf-val {len(val_e)}  holdout {len(hold_e)} games')

    W_last = load_lasthole()
    W_ones = np.ones_like(W_last)

    # ---- stage 1: out-of-fold tree margins on the 52 base features
    X, y, gids, _ = materialize(train_e, args.drop, 7, args.jobs)
    fold = (np.random.default_rng(99).random(gids.max() + 1) < 0.5)[gids]
    log(f'head-fit states: {len(y)} (fold A {fold.sum()})')
    F = np.empty(len(y), np.float64)
    for k in (True, False):
        Xa, ya = augment(X[fold == k], y[fold == k])
        m = train_trees(Xa[:, :NB], ya, seed=7, threads=args.jobs)
        del Xa, ya
        F[fold != k] = m.predict(X[fold != k][:, :NB], raw_score=True)
        log(f'  fold {"A" if k else "B"} trees -> out-of-fold margin')
    log(f'out-of-fold tree log loss: {logloss(y, 1 / (1 + np.exp(-F))):.5f}')

    # ---- stage 2: fit w (and head) on the frozen margins
    T = tensors(X, F)
    head_res = {}
    learned = {}
    for name, W0, maps, learn_w in [
            ('fixed_ones', W_ones, [], False),
            ('fixed_lasthole', W_last, [], False),
            ('learned_all', W_last, MAPS, True),
            ('learned_dusk_twi', W_last, ['map_dusk', 'map_twilight'], True)]:
        log(f'head: {name}')
        head, loss = fit_head(T, y, W0, maps, args.lam, args.epochs, seed=0, learn_w=learn_w)
        head_res[name] = loss
        learned[name] = head.weights().detach().numpy().astype(np.float64)
        log(f'  {name}: head log loss {loss:.5f}')
        for i, m in enumerate(MAPS):
            print(f'    {m:>13} ' + ' '.join(f'{v:.2f}' for v in learned[name][i]))
    del X, y, gids, F, T

    results = {'head_logloss': head_res,
               'weights': {k: {m: list(map(float, w[i])) for i, m in enumerate(MAPS)} for k, w in learned.items()},
               'runs': []}

    # ---- stage 3: standard protocol with the learned weights
    variants = {'base': None, 'lasthole': W_last,
                'learned_all': learned['learned_all'], 'learned_dusk_twi': learned['learned_dusk_twi']}
    Xh, yh, _, _ = materialize(hold_e, 0.0, 0, args.jobs)
    Xv, yv, _, _ = materialize(val_e, args.drop, 999, args.jobs)
    hi_h = np.maximum(Xh[:, BLUE_FOOD], Xh[:, GOLD_FOOD]) >= 9
    hi_v = np.maximum(Xv[:, BLUE_FOOD], Xv[:, GOLD_FOOD]) >= 9
    build = lambda X, W: X[:, :NB] if W is None else np.hstack([X[:, :NB], adj_features(X, W)])
    log(f'holdout {len(yh)} states, qf-val {len(yv)} states')
    for seed in args.seeds:
        X, y, _, _ = materialize(train_e, args.drop, seed, args.jobs)
        X, y = augment(X, y)
        log(f'seed {seed}: {len(y)} training rows (with symmetry)')
        for name, W in variants.items():
            model = train_trees(build(X, W), y, seed, args.jobs)
            rh = evaluate(model, build(Xh, W), yh, hi_h)
            rv = evaluate(model, build(Xv, W), yv, hi_v)
            results['runs'].append({'seed': seed, 'variant': name, 'holdout': rh, 'qfval': rv})
            log(f'  {name:>16}  holdout {rh["all"]:.5f} (9+ {rh["berry9plus"]:.5f})  qf-val {rv["all"]:.5f} '
                f'(dusk {rv["dusk"]:.5f} twi {rv["twilight"]:.5f} 9+ {rv["berry9plus"]:.5f})')
            json.dump(results, open(args.out, 'w'), indent=1)
        del X, y


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Difficulty-adjusted berry count as a win-probability feature.

Each map's 12 berry slots get a difficulty weight d_s (mean 1 per map), fit on the
training games only. For a team with empty slots E:

    adj_count = 12 - sum_{s in E} d_s

which equals the raw food_count when every slot is equally hard. Also tried:
remaining effort of the hardest empty slot (max_d), and the raw per-slot filled bits
(24 features, an upper bound on what slot identity can add).

Weightings:
  pref     conditional logit on every berryDeposit: P(slot s | open set) ~ exp(u_s).
           Read as competing hazards, exp(u_s) is the slot's relative fill rate, so
           d_s ~ exp(-u_s).
  prefhalf same with exp(-u/2): a tempered version, since order-of-fill convention
           inflates the spread of exp(-u).
  lasthole Kaplan-Meier median wait of the slot when it is the last hole, shrunk to
           the map median with a 200-event prior.

Protocol (same as the repo's model experiments): train on quality-filtered games
minus the late-tournament holdout, drop 0.9 of states, symmetry-augment,
LightGBM 100 leaves x 100 trees. Evaluate log loss on the late-tournament holdout
(all states) and on a 10% random game split of quality-filtered games.

    python berry_slot_analysis/difficulty_feature.py --qf qf_all_games.kqg \
        --holdout late_tournament_games/encoded/all_games.kqg --seeds 0 1 2
"""
import argparse
import json
import multiprocessing as mp
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, HERE]
os.chdir(ROOT)

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize

import event_codec as ec
from constants import Team
from fast_materialize import _vectorize_state, NUM_FEATURES
from symmetry import swap_teams
import berry_slots as bs

# fast_materialize one-hot order is MAP_NAMES = day, night, dusk, twilight
MAP_ONE_HOT_COLS = slice(45, 49)
BLUE_FOOD, GOLD_FOOD = 1, 21
NB = NUM_FEATURES  # 52; columns NB:NB+12 blue slot bits, NB+12:NB+24 gold slot bits


# ---------------------------------------------------------------- materialize

def _materialize_chunk(args):
    entries, drop, seed = args
    rng = random.Random(seed)
    rows, labels, gids, ts_out = [], [], [], []
    for gid, data in entries:
        start = len(rows)
        gs = None
        try:
            for rel_ts, gs in ec.walk_game_states(data):
                if rel_ts > 5.0 and (drop == 0.0 or rng.random() > drop):
                    buf = [None]
                    (w, eggs, fc, ms, mi, sx, sv, slt, ba, gsym) = ec._game_state_to_vectorize_args(gs)
                    _vectorize_state(buf, 0, w, eggs, fc, ms, mi, sx, sv, slt, rel_ts, ba, gsym)
                    bits = [float(b) for b in gs.teams[0].food_deposited] + \
                           [float(b) for b in gs.teams[1].food_deposited]
                    rows.append(buf[0] + bits)
                    ts_out.append(rel_ts)
        except Exception:
            del rows[start:], ts_out[start:]
            continue
        if gs is None or gs.winning_team is None:
            del rows[start:], ts_out[start:]
            continue
        n = len(rows) - start
        labels.extend([1 if gs.winning_team == Team.BLUE else 0] * n)
        gids.extend([gid] * n)
    return (np.asarray(rows, np.float32).reshape(-1, NB + 24), np.asarray(labels, np.int8),
            np.asarray(gids, np.int64), np.asarray(ts_out, np.float32))


def materialize(entries, drop, seed, jobs):
    chunks = [entries[i:i + 2000] for i in range(0, len(entries), 2000)]
    with mp.Pool(jobs) as pool:
        parts = pool.map(_materialize_chunk, [(c, drop, seed * 100003 + i) for i, c in enumerate(chunks)])
    return tuple(np.concatenate([p[k] for p in parts]) for k in range(4))


def swap_with_bits(X, y):
    Xs, ys = swap_teams(X[:, :NB], y)
    return np.hstack([Xs, X[:, NB + 12:NB + 24], X[:, NB:NB + 12]]), ys


# ---------------------------------------------------------------- weights

def fit_pref_weights(dec, temper=1.0):
    """Conditional-logit slot utilities per map -> difficulty exp(-u / temper), mean 1."""
    out = {}
    for m in bs.MAPS:
        D = dec[dec['map'] == m]
        masks = D['mask'].to_numpy(np.int64)
        open_ = ((masks[:, None] >> np.arange(12)) & 1).astype(bool)
        chosen = D['slot'].to_numpy()

        def nll(u12):
            u = np.where(open_, u12[None, :], -np.inf)
            lse = np.logaddexp.reduce(u, axis=1)
            return -(u12[chosen].sum() - lse.sum())

        def grad(u12):
            u = np.where(open_, u12[None, :], -np.inf)
            p = np.exp(u - np.logaddexp.reduce(u, axis=1)[:, None])
            g = p.sum(0) - np.bincount(chosen, minlength=12)
            return g

        res = minimize(nll, np.zeros(12), jac=grad, method='L-BFGS-B')
        u = res.x - res.x.mean()
        d = np.exp(-u / temper)
        out[m] = d / d.mean()
    return out


def fit_lasthole_weights(last, prior_n=200):
    out = {}
    for m in bs.MAPS:
        L = last[last['map'] == m]
        overall = bs.km_median(L.wait, L.filled)
        d = np.empty(12)
        for s in range(12):
            x = L[L.slot == s]
            med = bs.km_median(x.wait, x.filled) if len(x) >= 5 else None
            n = len(x) if med is not None else 0
            d[s] = (n * (med or 0) + prior_n * overall) / (n + prior_n)
        out[m] = d / d.mean()
    return out


def add_features(X, weights):
    """Return (adj_blue, adj_gold, maxd_blue, maxd_gold) for a weight table."""
    map_idx = X[:, MAP_ONE_HOT_COLS].argmax(1)
    order = ['map_day', 'map_night', 'map_dusk', 'map_twilight']
    W = np.stack([weights[m] for m in order])[map_idx]          # (N, 12)
    feats = []
    for off in (NB, NB + 12):
        empty = 1.0 - X[:, off:off + 12]
        feats.append(np.round(12.0 - (empty * W).sum(1), 6))
    for off in (NB, NB + 12):
        empty = 1.0 - X[:, off:off + 12]
        feats.append((empty * W).max(1))
    return np.stack(feats, 1).astype(np.float32)


# ---------------------------------------------------------------- variants

def build(X, variant, wts):
    base = X[:, :NB]
    if variant == 'base':
        return base
    if variant == 'slot_bits':
        return X
    kind, mode = variant.split(':')            # e.g. pref:add
    F = add_features(X, wts[kind])
    if mode == 'add':
        return np.hstack([base, F[:, :2]])
    if mode == 'add_max':
        return np.hstack([base, F])
    if mode == 'replace':
        b = base.copy()
        b[:, BLUE_FOOD], b[:, GOLD_FOOD] = F[:, 0], F[:, 1]
        return b
    raise ValueError(variant)


def logloss(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def evaluate(model, X, y, hi):
    """Log loss overall, per map, and on states where either team has >= 9 raw berries (hi)."""
    p = model.predict(X)
    res = {'all': logloss(y, p), 'n': int(len(y))}
    map_idx = X[:, MAP_ONE_HOT_COLS].argmax(1)
    for i, m in enumerate(['day', 'night', 'dusk', 'twilight']):
        k = map_idx == i
        res[m] = logloss(y[k], p[k])
    res['berry9plus'] = logloss(y[hi], p[hi])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--qf', required=True)
    ap.add_argument('--holdout', default='late_tournament_games/encoded/all_games.kqg')
    ap.add_argument('--holdout-ids', default='late_tournament_games/late_tournament_game_events_game_ids.txt')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--variants', nargs='+', default=[
        'base', 'pref:add', 'pref:replace', 'pref:add_max', 'prefhalf:add', 'lasthole:add', 'slot_bits'])
    ap.add_argument('--drop', type=float, default=0.9)
    ap.add_argument('--jobs', type=int, default=os.cpu_count())
    ap.add_argument('--out', default=os.path.join(HERE, 'difficulty_feature_results.json'))
    args = ap.parse_args()
    t0 = time.time()

    hold_ids = {int(l) for l in open(args.holdout_ids) if l.strip()}
    entries = [(g, d) for g, d in ec.read_packed_games(args.qf) if g not in hold_ids]
    rng = np.random.default_rng(12345)
    is_val = rng.random(len(entries)) < 0.10
    train_e = [e for e, v in zip(entries, is_val) if not v]
    val_e = [e for e, v in zip(entries, is_val) if v]
    hold_e = list(ec.read_packed_games(args.holdout))
    print(f'train {len(train_e)}  qf-val {len(val_e)}  holdout {len(hold_e)} games  [{time.time()-t0:.0f}s]', flush=True)

    # weights from training games only
    _, last, _, dec = bs.collect(iter(train_e), jobs=args.jobs)
    wts = {'pref': fit_pref_weights(dec), 'prefhalf': fit_pref_weights(dec, temper=2.0),
           'lasthole': fit_lasthole_weights(last)}
    geo = bs.slot_geometry()
    for k, w in wts.items():
        for m in bs.MAPS:
            print(k, m, ' '.join(f'{l}:{v:.2f}' for l, v in zip(geo[m]['labels'], w[m])))
    print(f'weights fit [{time.time()-t0:.0f}s]', flush=True)

    Xh, yh, _, _ = materialize(hold_e, 0.0, 0, args.jobs)
    Xv, yv, _, _ = materialize(val_e, args.drop, 999, args.jobs)
    hi_h = np.maximum(Xh[:, BLUE_FOOD], Xh[:, GOLD_FOOD]) >= 9   # raw counts: same states for every variant
    hi_v = np.maximum(Xv[:, BLUE_FOOD], Xv[:, GOLD_FOOD]) >= 9
    print(f'holdout {len(yh)} states, qf-val {len(yv)} states [{time.time()-t0:.0f}s]', flush=True)

    results = {'weights': {k: {m: list(map(float, w[m])) for m in w} for k, w in wts.items()}, 'runs': []}
    for seed in args.seeds:
        X, y, _, _ = materialize(train_e, args.drop, seed, args.jobs)
        Xs, ys = swap_with_bits(X, y)
        X = np.vstack([X, Xs]); y = np.concatenate([y, ys]); del Xs, ys
        print(f'seed {seed}: train {len(y)} rows (with symmetry) [{time.time()-t0:.0f}s]', flush=True)
        for v in args.variants:
            Xt = build(X, v, wts)
            params = {'num_leaves': 100, 'objective': 'binary', 'metric': 'binary_logloss',
                      'boosting': 'gbdt', 'verbose': -1, 'seed': seed, 'num_threads': args.jobs}
            model = lgb.train(params, lgb.Dataset(Xt, y, free_raw_data=True), num_boost_round=100)
            rh = evaluate(model, build(Xh, v, wts), yh, hi_h)
            rv = evaluate(model, build(Xv, v, wts), yv, hi_v)
            results['runs'].append({'seed': seed, 'variant': v, 'holdout': rh, 'qfval': rv})
            print(f'  {v:>16}  holdout {rh["all"]:.5f} (9+ {rh["berry9plus"]:.5f})  '
                  f'qf-val {rv["all"]:.5f} (dusk {rv["dusk"]:.5f} twi {rv["twilight"]:.5f} 9+ {rv["berry9plus"]:.5f})'
                  f'  [{time.time()-t0:.0f}s]', flush=True)
            json.dump(results, open(args.out, 'w'), indent=1)
        del X, y


if __name__ == '__main__':
    main()

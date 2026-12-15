#!/usr/bin/env python3
"""Berry hole weights built from a mix of the per-hole measurements in berry_slots.py.

Each candidate weighting is

    w_s = exp(sum_k alpha_k * z_k[s]),  normalized to mean 1 per map

where z_k are hole measurements (centered per map, unit spread pooled over maps) (all signed so that larger means
harder), fit on training games only:

  wait      log Kaplan-Meier median wait when the hole is the team's last open one
            (the basis of the shipped lasthole weights)
  loss      logit of how often a team loses when the hole is its last one
  unfilled  logit of how often the last hole is still empty at game end
  avoid     -log drone preference index (drones leave the hole for later)
  rank      mean fill order of the hole
  nokick    -logit of the share of the hole's fills that come from kick-ins

Last-hole measurements are shrunk toward the map value with a 200-event prior, as for
lasthole.

Selection (no holdout, no qf-val): the 160,000 training games of learn_weights.py are
split 120,000 / 40,000. Measurements are fit on the 120,000, trees are trained on them
(52 base features + the 2 adjusted counts), and candidates are ranked by log loss on
the 40,000. Candidates: each measurement alone at several strengths, alpha fit by
gradient descent through the frozen-tree head of learn_weights.py, and an even mix of
the best single measurements.

Final: the chosen candidates are refit on all 160,000 games and run through the
standard 3-seed protocol against the 52-feature baseline and lasthole.

    python berry_slot_analysis/composite_weights.py \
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

import numpy as np
import torch

import event_codec as ec
import berry_slots as bs
from difficulty_feature import materialize, logloss, evaluate, BLUE_FOOD, GOLD_FOOD, NB
from learn_weights import (MAPS, load_lasthole, adj_features, train_trees, augment,
                           Head, tensors)

COMPONENTS = ['wait', 'loss', 'unfilled', 'avoid', 'rank', 'nokick']
PRIOR_N = 200


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def components(train_e, jobs):
    """(K, 4, 12) measurements, centered per map and scaled over all maps; larger = harder."""
    games, last, fill, dec = bs.collect(iter(train_e), jobs=jobs)
    n_games = games['map'].value_counts().to_dict()
    tables = bs.slot_tables(last, fill, dec, bs.slot_geometry(), n_games)
    Z = np.zeros((len(COMPONENTS), 4, 12))
    for i, m in enumerate(MAPS):
        t, L = tables[m], last[last['map'] == m]
        n = t.last_n.to_numpy(float)
        shrink = lambda x, overall: (n * np.nan_to_num(x, nan=overall) + PRIOR_N * overall) / (n + PRIOR_N)
        overall_wait = bs.km_median(L.wait, L.filled)
        med = np.array([v if v is not None and not np.isnan(v) else overall_wait
                        for v in t.last_km_median_s.to_numpy(float)])
        raw = {
            'wait': np.log(shrink(med, overall_wait)),
            'loss': logit(shrink(t.last_loss_rate.to_numpy(float), 1 - L.won.mean())),
            'unfilled': logit(1 - shrink(t.last_fill_rate.to_numpy(float), L.filled.mean())),
            'avoid': -np.log(t.pref_all.to_numpy(float)),
            'rank': t.mean_fill_rank.to_numpy(float),
            'nokick': -logit(t.kick_share.to_numpy(float)),
        }
        for k, c in enumerate(COMPONENTS):
            Z[k, i] = raw[c] - raw[c].mean()
    # one scale per measurement, pooled over maps: maps whose holes differ little
    # (Day, Night) keep a small spread
    return Z / np.sqrt((Z ** 2).mean(axis=(1, 2), keepdims=True))


def weights_from(Z, alpha):
    lw = np.tensordot(np.asarray(alpha, float), Z, axes=1)        # (4, 12)
    w = np.exp(lw)
    return w / w.mean(1, keepdims=True)


class ComponentHead(Head):
    """learn_weights.Head with log w = sum_k alpha_k z_k (6 parameters, not 48)."""

    def __init__(self, Z, alpha0):
        super().__init__(np.ones((4, 12)), [])
        self.register_buffer('Z', torch.tensor(Z, dtype=torch.float32))
        self.alpha = torch.nn.Parameter(torch.tensor(alpha0, dtype=torch.float32))

    def weights(self):
        w = torch.exp(torch.tensordot(self.alpha, self.Z, dims=1))
        return w / w.mean(1, keepdim=True)


def fit_alpha(T, y, Z, alpha0, epochs, seed=0):
    torch.manual_seed(seed)
    head = ComponentHead(Z, alpha0)
    opt = torch.optim.Adam([{'params': head.mlp.parameters(), 'lr': 3e-3},
                            {'params': [head.alpha], 'lr': 1e-2}])
    yt = torch.from_numpy(y.astype(np.float32))
    bce = torch.nn.BCEWithLogitsLoss()
    for ep in range(epochs):
        perm = torch.randperm(len(y))
        for i in range(0, len(y), 32768):
            idx = perm[i:i + 32768]
            loss = bce(head(*(a[idx] for a in T)), yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        print(f'    epoch {ep}: alpha ' + ' '.join(f'{c}={a:+.3f}' for c, a in
                                                  zip(COMPONENTS, head.alpha.detach().numpy())), flush=True)
    return head.alpha.detach().numpy().astype(float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--qf', required=True)
    ap.add_argument('--holdout', required=True)
    ap.add_argument('--holdout-ids', default=os.path.join(ROOT, 'late_tournament_games/late_tournament_game_events_game_ids.txt'))
    ap.add_argument('--max-train-games', type=int, default=160000)
    ap.add_argument('--inner-val-games', type=int, default=40000)
    ap.add_argument('--strengths', type=float, nargs='+', default=[0.1, 0.2, 0.3, 0.45])
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--drop', type=float, default=0.9)
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--jobs', type=int, default=os.cpu_count())
    ap.add_argument('--out', default=os.path.join(HERE, 'composite_weights_results.json'))
    args = ap.parse_args()
    t0 = time.time()
    log = lambda s: print(f'{s}  [{time.time() - t0:.0f}s]', flush=True)

    # same splits as learn_weights.py
    hold_ids = {int(l) for l in open(args.holdout_ids) if l.strip()}
    entries = [(g, d) for g, d in ec.read_packed_games(args.qf) if g not in hold_ids]
    rng = np.random.default_rng(12345)
    is_val = rng.random(len(entries)) < 0.10
    val_e = [e for e, v in zip(entries, is_val) if v]
    train_e = [e for e, v in zip(entries, is_val) if not v]
    rng.shuffle(train_e)
    train_e = train_e[:args.max_train_games]
    hold_e = list(ec.read_packed_games(args.holdout))
    inner_tr, inner_va = train_e[args.inner_val_games:], train_e[:args.inner_val_games]
    log(f'train {len(train_e)} (inner {len(inner_tr)} / {len(inner_va)})  qf-val {len(val_e)}  holdout {len(hold_e)}')

    W_last = load_lasthole()
    Z_in = components(inner_tr, args.jobs)
    log('measurements fit on inner-train')
    corr = np.corrcoef(Z_in.reshape(len(COMPONENTS), -1))
    print('correlation of measurements (all maps pooled):')
    print('          ' + ' '.join(f'{c:>8}' for c in COMPONENTS))
    for c, row in zip(COMPONENTS, corr):
        print(f'{c:>9} ' + ' '.join(f'{v:+8.2f}' for v in row))
    lw_last = np.log(W_last)
    print('std of log w, lasthole: ' + ' '.join(f'{m}={s:.2f}' for m, s in zip(MAPS, lw_last.std(1))))

    # ---- selection on the inner split
    Xi, yi, gi, _ = materialize(inner_tr, args.drop, 11, args.jobs)
    Xv, yv, _, _ = materialize(inner_va, args.drop, 12, args.jobs)
    Xa, ya = augment(Xi, yi)
    log(f'inner train {len(ya)} rows, inner val {len(yv)} states')
    build = lambda X, W: X[:, :NB] if W is None else np.hstack([X[:, :NB], adj_features(X, W)])
    mapi = Xv[:, 45:49].argmax(1)

    def score(W, seed=0):
        m = train_trees(build(Xa, W), ya, seed, args.jobs)
        p = m.predict(build(Xv, W))
        return {'all': logloss(yv, p), 'dusk_twi': logloss(yv[mapi >= 2], p[mapi >= 2])}

    sel = {}
    def run(name, W, alpha=None):
        r = score(W)
        sel[name] = dict(r, alpha=None if alpha is None else list(map(float, alpha)))
        log(f'  {name:>24}  inner-val {r["all"]:.5f}  dusk+twi {r["dusk_twi"]:.5f}')

    run('base', None)
    run('lasthole', W_last)
    run('ones (raw count again)', np.ones((4, 12)))
    for k, c in enumerate(COMPONENTS):
        for s in args.strengths:
            a = np.zeros(len(COMPONENTS)); a[k] = s
            run(f'{c} x{s}', weights_from(Z_in, a), a)

    # alpha by gradient descent through frozen out-of-fold trees (as learn_weights.py)
    fold = (np.random.default_rng(99).random(gi.max() + 1) < 0.5)[gi]
    F = np.empty(len(yi))
    for k in (True, False):
        Xf, yf = augment(Xi[fold == k], yi[fold == k])
        F[fold != k] = train_trees(Xf[:, :NB], yf, 7, args.jobs).predict(Xi[fold != k][:, :NB], raw_score=True)
        del Xf, yf
    log('out-of-fold margins for the alpha fit')
    a0 = np.zeros(len(COMPONENTS)); a0[0] = np.sqrt((lw_last.var(1)).mean())   # start at "wait" alone, lasthole spread
    alpha_gd = fit_alpha(tensors(Xi, F), yi, Z_in, a0, args.epochs)
    run('gradient-fit mix', weights_from(Z_in, alpha_gd), alpha_gd)

    # even mix of the three best single measurements, each at its best strength
    best = {}
    for name, r in sel.items():
        if r['alpha'] is not None and ' x' in name:
            c = name.split(' x')[0]
            if c not in best or r['all'] < sel[best[c]]['all']:
                best[c] = name
    top = sorted(best.values(), key=lambda n: sel[n]['all'])[:3]
    a_mix = np.sum([np.array(sel[n]['alpha']) for n in top], 0) / np.sqrt(len(top))
    run('top-3 even mix', weights_from(Z_in, a_mix), a_mix)
    del Xa, ya, Xi, yi, Xv, yv, F

    results = {'components': COMPONENTS, 'selection': sel, 'runs': []}
    json.dump(results, open(args.out, 'w'), indent=1)

    # ---- final: refit measurements on all training games, standard protocol
    singles = sorted(best.values(), key=lambda n: sel[n]['all'])
    finalists = [singles[0], 'gradient-fit mix', 'top-3 even mix']
    Z = components(train_e, args.jobs)
    variants = {'base': None, 'lasthole': W_last}
    for n in finalists:
        variants[n] = weights_from(Z, sel[n]['alpha'])
    results['final_weights'] = {n: {m: list(map(float, variants[n][i])) for i, m in enumerate(MAPS)}
                                for n in finalists}
    log('finalists: ' + ', '.join(finalists))
    Xh, yh, _, _ = materialize(hold_e, 0.0, 0, args.jobs)
    Xq, yq, _, _ = materialize(val_e, args.drop, 999, args.jobs)
    hi_h = np.maximum(Xh[:, BLUE_FOOD], Xh[:, GOLD_FOOD]) >= 9
    hi_q = np.maximum(Xq[:, BLUE_FOOD], Xq[:, GOLD_FOOD]) >= 9
    for seed in args.seeds:
        X, y, _, _ = materialize(train_e, args.drop, seed, args.jobs)
        X, y = augment(X, y)
        log(f'seed {seed}: {len(y)} training rows')
        for name, W in variants.items():
            model = train_trees(build(X, W), y, seed, args.jobs)
            rh = evaluate(model, build(Xh, W), yh, hi_h)
            rq = evaluate(model, build(Xq, W), yq, hi_q)
            results['runs'].append({'seed': seed, 'variant': name, 'holdout': rh, 'qfval': rq})
            log(f'  {name:>24}  holdout {rh["all"]:.5f} (9+ {rh["berry9plus"]:.5f})  qf-val {rq["all"]:.5f} '
                f'(dusk {rq["dusk"]:.5f} twi {rq["twilight"]:.5f} 9+ {rq["berry9plus"]:.5f})')
            json.dump(results, open(args.out, 'w'), indent=1)
        del X, y


if __name__ == '__main__':
    main()

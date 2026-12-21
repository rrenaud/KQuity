#!/usr/bin/env python3
"""5-fold CV of the history-feature arms on the 200K quality-filtered train games, folds by game_id % 5.

The same split as models/catboost_berryfix_cv: fold k's model never sees a game with game_id % 5 == k, and
that model scores every state of those games. Pooling the five held-out folds gives out-of-fold predictions
for all 200K games (34M states), so arms are compared on ~20x the games of the 10K val split.

Arms (history_gbm.py): L0 the 54 CatBoost-54 inputs, L1 + clock, K L1 + combat windows (kills in the last
2 / 5 / 10 s, seconds since each kill type, recent gate activity), L3 L1 + 30 s / cumulative event history +
lagged state, L3K L3 + combat. Each fold fit uses the CatBoost-54 recipe (depth 7, lr 0.05, 10% of the
training folds' states, symmetry augmentation) early-stopped on 5% of the training folds' games.
Compact ablation arms C1..C6 (history_gbm.COMPACT): L1 plus a few named features.
Baseline cb54-cv: models/catboost_berryfix_cv (the released recipe, <= 600 its), via win_model.predict_held_out.
On the tournament splits every arm is the mean logit of its 5 fold models.

usage: python state_seq/history_cv.py [--arms L0,L1,K,L3K] [--folds 0,1,2,3,4]
Resumable: each (arm, fold) writes runs/<tag>/<arm>_f<k>.npz and is skipped when present.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, REPO)
from build_data import load_split  # noqa: E402
from history_gbm import arm_cols, history_features  # noqa: E402
from symmetry import swap_teams  # noqa: E402

K = 5
EVAL = ('tourn2026', 'tourn_old', 'val')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default=os.path.join(HERE, 'cache_scale', 'n200000'))
    ap.add_argument('--arms', default='L0,L1,K,L3K')
    ap.add_argument('--folds', default='0,1,2,3,4')
    ap.add_argument('--tag', default='hist_cv_n200000')
    ap.add_argument('--max-rounds', type=int, default=4000)
    ap.add_argument('--threads', type=int, default=28)
    ap.add_argument('--game-frac', type=float, default=1.0,
                    help='use a random fraction of the train games (fit and OOF scoring), for cheap sweeps')
    a = ap.parse_args(argv)
    os.chdir(REPO)
    from catboost import CatBoostClassifier
    from evaluate import evaluate, write_report
    from win_model import load_cv_win_models, predict_held_out
    t0 = time.time()
    prog = os.environ.get('CW_JOB_PROGRESS')

    def note(msg, frac=None):
        print(f'[{time.time() - t0:.0f}s] {msg}', flush=True)
        if prog and frac is not None:
            open(prog, 'a').write(json.dumps({'t': time.time(), 'frac': frac, 'msg': msg}) + '\n')

    out = os.path.join(HERE, 'runs', a.tag)
    os.makedirs(out, exist_ok=True)
    tr = load_split('train', ['game_offsets', 'game_ids', 'labels', 'features54'], out=a.cache)
    off = np.asarray(tr['game_offsets']); n = int(off[-1]); G = len(off) - 1
    gidx = np.repeat(np.arange(G), np.diff(off))
    gid = np.asarray(tr['game_ids'])[off[:-1]]
    fold_g = gid % K
    fold = fold_g[gidx]
    keep = np.random.default_rng(1).random(n) >= 0.9
    es_g = np.random.default_rng(7).random(G) < 0.05
    use_g = np.random.default_rng(11).random(G) < a.game_frac if a.game_frac < 1 else np.ones(G, bool)
    use = use_g[gidx]
    y = np.asarray(tr['labels']).astype(np.float32)
    X54 = np.asarray(tr['features54'], np.float32)
    H, names, perm, signs, groups = history_features(a.cache, 'train')  # all states (OOF scoring needs them)
    note(f'train: {G} games, {n} states, history {H.shape[1]}; games per fold {np.bincount(fold_g).tolist()}', 0.02)
    evs = {sp: (np.asarray(load_split(sp, ['features54'], out=a.cache)['features54'], np.float32),
                history_features(a.cache, sp)[0]) for sp in EVAL}
    arms = a.arms.split(',')
    folds = [int(x) for x in a.folds.split(',')]
    jobs = [(arm, k) for arm in arms for k in folds]
    info = json.load(open(os.path.join(out, 'info.json'))) if os.path.exists(os.path.join(out, 'info.json')) else {}
    for j, (arm, k) in enumerate(jobs):
        run = f'{arm}_f{k}'
        if os.path.exists(os.path.join(out, run + '.npz')):
            continue
        cols = arm_cols(arm, groups, names)

        def mat(rows, swap=False, X=X54, Hh=H):
            Xr, Hr = X[rows], Hh[rows]
            if swap:
                Xr = swap_teams(Xr, np.zeros(len(Xr), np.int8))[0]
                Hr = Hr[:, perm] * signs
            return np.hstack([Xr, Hr[:, cols]])

        trn = keep & (fold != k) & use
        fit_r = np.flatnonzero(trn & ~es_g[gidx]); es_r = np.flatnonzero(trn & es_g[gidx])
        Xf = np.vstack([mat(fit_r), mat(fit_r, True)]); yf = np.r_[y[fit_r], 1 - y[fit_r]]
        Xe = np.vstack([mat(es_r), mat(es_r, True)]); ye = np.r_[y[es_r], 1 - y[es_r]]
        m = CatBoostClassifier(iterations=a.max_rounds, depth=7, learning_rate=0.05, loss_function='Logloss',
                               thread_count=a.threads, random_seed=0, allow_writing_files=False,
                               early_stopping_rounds=40)
        m.fit(Xf, yf, eval_set=(Xe, ye), verbose=500)
        del Xf, Xe
        m.save_model(os.path.join(out, run + '.cbm'))
        ho = np.flatnonzero((fold == k) & use)
        pred = dict(oof=np.asarray(m.predict(mat(ho), prediction_type='RawFormulaVal'), np.float32), oof_rows=ho)
        for sp, (Xs, Hs) in evs.items():
            pred[sp] = np.asarray(m.predict(np.hstack([Xs, Hs[:, cols]]), prediction_type='RawFormulaVal'),
                                  np.float32)
        np.savez(os.path.join(out, run + '.npz'), **pred)
        info[run] = dict(rounds=int(m.best_iteration_) + 1, es_logloss=float(m.get_best_score()['validation']['Logloss']))
        json.dump(info, open(os.path.join(out, 'info.json'), 'w'), indent=1)
        note(f'{run}: {info[run]["rounds"]} rounds, held-out-train log loss {info[run]["es_logloss"]:.5f}',
             0.05 + 0.85 * (j + 1) / len(jobs))
    # ---- assemble OOF logits and report
    cv = load_cv_win_models(os.path.join(REPO, 'models', 'catboost_berryfix_cv'))
    oof = {}
    for arm in arms:
        z = np.full(n, np.nan, np.float32)
        for k in folds:
            p = np.load(os.path.join(out, f'{arm}_f{k}.npz'))
            z[p['oof_rows']] = p['oof']
        oof[arm] = z
    base = np.asarray(predict_held_out(cv, X54, gid[gidx], raw_score=True), np.float32)
    have = ~np.isnan(oof[arms[0]])
    note(f'scoring {have.sum()} OOF states', 0.95)
    if a.game_frac < 1:
        assert (have == use).all(), 'the report needs all 5 folds'
        results = []
        sample_table(oof, base, use, gidx, fold, y, arms, out, a.tag)
    else:
        assert have.all(), 'the report needs all 5 folds'
        results = [evaluate_oof(oof, base, have, off, y, tr, a.cache)]
    for sp in EVAL:
        armd = {arm: [np.mean([np.load(os.path.join(out, f'{arm}_f{k}.npz'))[sp] for k in folds], 0)]
                for arm in arms}
        armd['cb54-cv'] = [np.mean([m_.predict(evs[sp][0], raw_score=True) for m_ in cv], 0)]
        results.append(evaluate(armd, sp, refs=('cb54-cv', 'L1'), cache=a.cache))
    hdr = (f'{a.tag}: 5-fold CV by game_id % 5 over the 200K QF train games (folds {a.folds}); arms are CatBoost-54 '
           f'recipe fits with history features (history_gbm.py). cb54-cv = models/catboost_berryfix_cv. '
           f'"oof" = every state of every train game scored by the fold model that never saw it; on the other '
           f'splits each arm is the mean logit of its fold models. teacher = the cache LightGBM-52 (in sample on oof).\n'
           'Rounds: ' + ', '.join(f'{k} {v["rounds"]}' for k, v in sorted(info.items())))
    write_report(results, a.tag, refs=('cb54-cv', 'L1'), header=hdr)
    if a.game_frac >= 1:
        per_fold(oof, base, fold, y, arms, folds, out)
    note('done', 1.0)


def sample_table(oof, base, use, gidx, fold, y, arms, out, tag, B=1000):
    """OOF summary on the sampled games: mean loss and delta vs L1 / cb54-cv with a game-level Poisson bootstrap."""
    from evaluate import state_loss
    r = np.flatnonzero(use)
    g = np.unique(gidx[r], return_inverse=True)[1]
    ng = g.max() + 1
    W = np.random.default_rng(0).poisson(1.0, size=(B, ng)).astype(np.float64)
    cnt = np.bincount(g, minlength=ng).astype(np.float64)
    L = {arm: state_loss(oof[arm][r].astype(np.float64), y[r]) * 1000 for arm in arms}
    L['cb54-cv'] = state_loss(base[r].astype(np.float64), y[r]) * 1000
    lines = [f'{tag}: OOF on a {ng}-game sample ({len(r)} states); mn per state, 95% game-bootstrap CI',
             f"{'arm':10s}{'logloss':>9s}{'d vs L1':>9s}{'95% CI':>18s}{'d vs cb54-cv':>14s}  per fold vs L1"]
    rows = {}
    for arm, l in L.items():
        def dci(ref):
            d = l - L[ref]
            s_ = np.bincount(g, weights=d, minlength=ng)
            b = (W @ s_) / (W @ cnt)
            return d.mean(), *np.percentile(b, [2.5, 97.5])
        d1, lo, hi = dci('L1') if 'L1' in L else (np.nan, np.nan, np.nan)
        dc = (l - L['cb54-cv']).mean()
        pf = [float((l - L['L1'])[fold[r] == k].mean()) for k in range(K)] if 'L1' in L else []
        rows[arm] = dict(logloss=float(l.mean()), d_L1=float(d1), lo=float(lo), hi=float(hi), d_cb=float(dc), per_fold=pf)
        lines.append(f'{arm:10s}{l.mean():9.2f}{d1:+9.2f}  [{lo:+6.2f},{hi:+6.2f}]{dc:+14.2f}  '
                     + ' '.join(f'{v:+.2f}' for v in pf))
    txt = '\n'.join(lines)
    print(txt)
    open(os.path.join(HERE, f'results_{tag}_oof.txt'), 'w').write(txt + '\n')
    json.dump(rows, open(os.path.join(out, 'sample_oof.json'), 'w'), indent=1)


def evaluate_oof(oof, base, have, off, y, tr, cache):
    """evaluate() on the train split's OOF states (all states of the scored folds)."""
    from evaluate import evaluate
    armd = {arm: [np.where(have, z, 0.0)] for arm, z in oof.items()}
    armd['cb54-cv'] = [base]
    r = evaluate(armd, 'train', refs=('cb54-cv', 'L1'), cache=cache)
    r['split'] = 'oof (train, 5-fold)'
    return r


def per_fold(oof, base, fold, y, arms, folds, out):
    from evaluate import state_loss
    lb = state_loss(base.astype(np.float64), y)
    rows = {}
    for arm in arms:
        la = state_loss(oof[arm].astype(np.float64), y)
        rows[arm] = {k: float((la[fold == k] - lb[fold == k]).mean() * 1000) for k in folds}
    txt = 'per-fold OOF log loss minus cb54-cv (mn per state):\n' + '\n'.join(
        f'{arm:6s} ' + ' '.join(f'{v:+7.2f}' for v in r.values()) for arm, r in rows.items())
    print(txt)
    json.dump(rows, open(os.path.join(out, 'per_fold.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()

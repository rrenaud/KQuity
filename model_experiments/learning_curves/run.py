#!/usr/bin/env python3
"""Learning curves on the fresh-2026 split: LightGBM-52, LightGBM-54 (berry), tuned LightGBM-54 and CatBoost-54.

Reuses the future_recipe setup: the pinned pre-2026 training pool (/tmp/kquity_future/train.bin,
182K quality-ranked games before 2026-01-16), the Rust materializer built there with berry weights
fit before the cutoff, and the fresh 2026 tournament / competitive / casual eval sets from
KQuity-tq. For each seed, one 90%-state-drop materialization; each size takes a seeded random
subset of games. LightGBM-52/54 follow the repo's fixed scaling schedule; the tuned LightGBM-54 uses
leaves ~ n^0.47, lr 0.05 and early stopping on the same validation games as CatBoost (depth 7,
lr 0.05, up to 1200 rounds, 40-round early stopping on 10% of the training games).
Scores are mean per-game log loss (nats). Run with run_in cw-job; progress goes to $CW_JOB_PROGRESS.

  OMP_NUM_THREADS=16 ~/envs/kquity/bin/python model_experiments/learning_curves/run.py [--smoke]
"""
import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import lightgbm as lgb
from catboost import CatBoostClassifier
from symmetry import SWAP_PERM_54, SWAP_SIGN_54

TMP = Path('/tmp/kquity_future'); KQ = TMP / 'kq-rs/target/release/kq'; TRAIN = TMP / 'train.bin'
EVAL = {k: ROOT.parent / f'KQuity-tq/temporal_quality/cache/eval_time20260116_nohold_{k}.bin'
        for k in ('tourn', 'competitive', 'casual')}
OUT = Path(__file__).resolve().parent
THREADS = int(os.environ.get('OMP_NUM_THREADS', 16))


def capacity(n):
    for lim, cap in ((2500, (15, 25)), (5000, (35, 35)), (20000, (50, 50)), (40000, (75, 75))):
        if n <= lim:
            return cap
    return (100, 100)


def sha(p):
    h = hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()


def mat(path, name, drop, seed):
    out = TMP / f'lc_{name}'
    subprocess.run([str(KQ), 'materialize', '--bin', str(path), '--drop', str(drop), '--seed', str(seed),
                    '--berry-difficulty', '--out', str(out)], check=True, stdout=subprocess.DEVNULL)
    a = [np.load(f'{out}_{n}.npy') for n in ('states', 'labels', 'game_ids')]
    for n in ('states', 'labels', 'game_ids', 'timestamps'):
        Path(f'{out}_{n}.npy').unlink(missing_ok=True)
    return a


def game_loss(p, y, g):
    p = np.clip(p, 1e-7, 1 - 1e-7); ll = -(y * np.log(p) + (1 - y) * np.log1p(-p))
    _, inv = np.unique(g, return_inverse=True)
    return np.bincount(inv, weights=ll) / np.bincount(inv)


def aug(X, y):
    return np.concatenate([X, X[:, SWAP_PERM_54] * SWAP_SIGN_54]), np.concatenate([y, 1 - y])


def progress(step, total, msg):
    if os.environ.get('CW_JOB_PROGRESS'):
        with open(os.environ['CW_JOB_PROGRESS'], 'a') as f:
            f.write(json.dumps({'t': time.time(), 'step': step, 'total': total, 'msg': msg}) + '\n')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--smoke', action='store_true'); args = ap.parse_args()
    sizes = [500, 1000] if args.smoke else [2500, 5000, 10000, 20000, 40000, 80000, None]
    seeds = [0] if args.smoke else [0, 1]
    out = OUT / ('results_smoke.json' if args.smoke else 'results.json')
    t0 = time.time()
    res = {'inputs': {str(p): sha(p) for p in [TRAIN, *EVAL.values()]}, 'kq_sha256': sha(KQ),
           'threads': THREADS, 'runs': []}
    ev = {k: mat(p, f'eval_{k}', 0, 0) for k, p in EVAL.items()}
    if args.smoke:
        ev = {k: [a[:20000] for a in v] for k, v in ev.items()}
    total, step = len(sizes) * len(seeds), 0
    for seed in seeds:
        X, y, g = mat(TRAIN, 'train', 0.9, seed)
        pool = np.unique(g); print(f'seed {seed}: {len(pool):,} games, {len(y):,} states', flush=True)
        for n in sizes:
            n = len(pool) if n is None else n
            rng = np.random.default_rng(seed)
            pick = rng.choice(pool, n, replace=False)
            m = np.isin(g, pick)
            leaves, trees = capacity(n)
            row = {'n_games': int(n), 'seed': seed, 'leaves': leaves, 'trees': trees, 'scores': {}}
            Xa, ya = aug(X[m], y[m])
            val = np.isin(g, rng.choice(pick, max(1, n // 10), replace=False))
            Xt, yt = aug(X[m & ~val], y[m & ~val]); Xv, yv = aug(X[m & val], y[m & val])
            preds = {}
            for cols, name in ((52, 'lgb52'), (54, 'lgb54')):
                mdl = lgb.train({'objective': 'binary', 'verbosity': -1, 'num_leaves': leaves,
                                 'num_threads': THREADS, 'seed': seed},
                                lgb.Dataset(Xa[:, :cols], label=ya), num_boost_round=trees)
                preds[name] = {k: mdl.predict(Xe[:, :cols], num_threads=THREADS) for k, (Xe, _, _) in ev.items()}
            # Tuned LightGBM: leaves ~ n^0.47 (td_targets capacity search), lr 0.05, early stopping
            # on the same validation games as CatBoost, so neither booster gets a sizing advantage.
            es_leaves = int(np.clip(round(8 * (n / 5000) ** 0.47), 4, 128))
            mdl = lgb.train({'objective': 'binary', 'verbosity': -1, 'num_leaves': es_leaves,
                             'learning_rate': 0.05, 'num_threads': THREADS, 'seed': seed},
                            lgb.Dataset(Xt, label=yt), num_boost_round=60 if args.smoke else 3000,
                            valid_sets=[lgb.Dataset(Xv, label=yv)],
                            callbacks=[lgb.early_stopping(40, verbose=False)])
            row['lgb_es_leaves'], row['lgb_es_trees'] = es_leaves, int(mdl.best_iteration)
            preds['lgb54es'] = {k: mdl.predict(Xe, num_iteration=mdl.best_iteration, num_threads=THREADS)
                                for k, (Xe, _, _) in ev.items()}
            cb = CatBoostClassifier(depth=7, learning_rate=0.05, iterations=60 if args.smoke else 1200,
                                    od_type='Iter', od_wait=40, random_seed=seed, thread_count=THREADS,
                                    verbose=False, allow_writing_files=False)
            cb.fit(Xt, yt, eval_set=(Xv, yv), use_best_model=True)
            row['cat_trees'] = int(cb.get_best_iteration()) + 1
            preds['cat54'] = {k: cb.predict_proba(Xe)[:, 1] for k, (Xe, _, _) in ev.items()}
            for k, (_, ye, ge) in ev.items():
                base = game_loss(preds['lgb52'][k], ye, ge)
                for name, p in preds.items():
                    v = game_loss(p[k], ye, ge); d = v - base
                    row['scores'].setdefault(name, {})[k] = {
                        'mean': float(v.mean()), 'delta_vs_lgb52': float(d.mean()),
                        'se_delta': float(d.std(ddof=1) / np.sqrt(len(d))), 'n_eval_games': len(v)}
            res['runs'].append(row); res['elapsed_seconds'] = time.time() - t0
            out.write_text(json.dumps(res, indent=1) + '\n')
            step += 1
            msg = f"n={n} s{seed} tourn " + ' '.join(f"{a}={row['scores'][a]['tourn']['mean']:.4f}" for a in preds)
            print(msg, f'cat_trees={row["cat_trees"]} ({time.time() - t0:.0f}s)', flush=True)
            progress(step, total, msg)
        del X, y, g
    print('done', out, flush=True)


if __name__ == '__main__':
    main()
    sys.stdout.flush(); os._exit(0)

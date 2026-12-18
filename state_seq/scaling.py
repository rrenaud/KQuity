#!/usr/bin/env python3
"""Data-size scaling with size-matched teachers.

At each training size N (games), the teacher is a fresh LightGBM fit on exactly the N training games the
students see, with the preferred recipe (90% state drop, symmetry augmentation) at a capacity chosen by
--capacity:
  tuned (default)  per N on val: for each num_leaves in TUNE_LEAVES, boost with early stopping on val log loss
                   (up to TUNE_MAX_TREES rounds) and keep the best (leaves, trees): the strongest LGB at that size.
  matched          the repo's size schedule (model_experiments/combined_li_qf/combined_scaling_report.md).
                   At 2K games its 15 leaves x 25 trees is badly underfit: 595.6 mn on tourn2026 vs 571.0
                   tuned (3 leaves x 502 trees).
  preferred        100 leaves x 100 trees at every N (overfits small N: 655 mn on val at 500 games).
So "teacher" in every table at scale N is the size-matched LGB: students never learn from a model that
saw more data, and every delta is at matched data.

Train subsets are nested: game prefix of one fixed permutation of the 200K train games in state_seq/cache,
so the N=5K games contain the N=2K games. Val (10K games) and the eval splits are the full ones; their base
arrays (features, labels, ...) are symlinked from state_seq/cache, and their teacher arrays are recomputed
with the size-matched teacher.

Layout: state_seq/cache_scale/n<N>/{train,val,tourn2026,tourn_old}/ (same arrays as build_data.py) plus
teacher.mdl and meta.json. Runs are tagged scale_n<N>_<input>.

usage:
  python state_seq/scaling.py build --n 2000,5000,10000,25000 [--oof] [--capacity preferred]
  python state_seq/scaling.py run   --n 2000,5000 --input std --arms 1a,1b,1c --seeds 0,1,2 [-- extra train_mlp args]
  python state_seq/scaling.py tune  --n 2000,5000 --input std [-- --trials 16]   (hyperparameters tuned on val)
  python state_seq/scaling.py summary --input std [--hp]   # results_scaling_<input>[_hp].{txt,json} + plot
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO); sys.path.insert(0, HERE)
import build_data as B  # noqa: E402
import teacher as T  # noqa: E402

SCALE_ROOT = os.path.join(HERE, 'cache_scale')
BASE_ARRAYS = B.BASE_ARRAYS
TEACHER_ARRAYS = ('teacher_logit', 'leaves', 'contrib')
PERM_SEED = 0
# (min games, num_leaves, num_trees): combined_scaling_report.md's schedule. Its 200K row is 150/150
# without symmetry augmentation; with it (as here), 100/100 is the preferred model's capacity.
CAPACITY = ((0, 15, 25), (5_000, 35, 35), (10_000, 50, 50), (50_000, 75, 75), (100_000, 100, 100))


TUNE_LEAVES = (3, 7, 15, 31, 63, 127)
TUNE_MAX_TREES = 1000


def capacity(n, kind='matched'):
    if kind == 'preferred':
        return T.N_LEAVES, T.N_TREES
    assert kind == "matched", kind
    return [(lv, tr) for lo, lv, tr in CAPACITY if n >= lo][-1]


def tune_capacity(X, y, Xv, yv, threads, seed=0, leaves=TUNE_LEAVES, max_trees=TUNE_MAX_TREES):
    """(num_leaves, num_trees, grid) with the best val log loss, preferred recipe otherwise."""
    import lightgbm as lgb
    from symmetry import swap_teams
    keep = np.random.default_rng(seed + 1).random(len(y)) >= 0.9
    Xk, yk = X[keep], y[keep]
    Xs, ys = swap_teams(Xk, yk)
    dtr = lgb.Dataset(np.vstack([Xk, Xs]), np.r_[yk, ys], free_raw_data=False)
    dva = lgb.Dataset(Xv, yv, reference=dtr)
    grid = []
    for lv in leaves:
        b = lgb.train(dict(T.PREFERRED_PARAMS, num_leaves=lv, seed=seed, num_threads=threads), dtr,
                      num_boost_round=max_trees, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(20, verbose=False)])
        grid.append(dict(num_leaves=lv, n_trees=b.best_iteration, val_logloss=b.best_score['valid_0']['binary_logloss']))
        print(f'  tune: {lv} leaves -> {b.best_iteration} trees, val {grid[-1]["val_logloss"] * 1000:.2f} mn', flush=True)
    best = min(grid, key=lambda g: g['val_logloss'])
    return best['num_leaves'], best['n_trees'], grid


def scale_dir(n, cap='tuned'):
    return os.path.join(SCALE_ROOT, f'n{n}' + ('' if cap == 'tuned' else f'_{cap}'))


def teacher_path(cache):
    return os.path.join(cache, 'teacher.mdl')


def game_subset(n, src=B.CACHE):
    """Sorted indices (into the source train split's games) of the nested N-game subset."""
    n_games = len(np.load(os.path.join(src, 'train', 'game_offsets.npy'), mmap_mode='r')) - 1
    if n > n_games:
        raise ValueError(f'N={n} > {n_games} train games')
    return np.sort(np.random.default_rng(PERM_SEED).permutation(n_games)[:n])


def fit_teacher(X, y, threads, num_leaves, num_trees, seed=0):
    """The preferred recipe on (X, y) (90% state drop, symmetry augmentation) at the given capacity."""
    import lightgbm as lgb
    from symmetry import swap_teams
    keep = np.random.default_rng(seed + 1).random(len(y)) >= 0.9
    Xk, yk = X[keep], y[keep]
    Xs, ys = swap_teams(Xk, yk)
    b = lgb.train(dict(T.PREFERRED_PARAMS, num_leaves=num_leaves, seed=seed, num_threads=threads),
                  lgb.Dataset(np.vstack([Xk, Xs]), np.r_[yk, ys]), num_boost_round=num_trees)
    return b, int(2 * keep.sum())


def build(n, threads, oof=False, cap='tuned', src=B.CACHE, leaves=TUNE_LEAVES, max_trees=TUNE_MAX_TREES):
    from symmetry import swap_teams
    t0 = time.time()
    out = scale_dir(n, cap)
    games = game_subset(n, src)
    tr = B.load_split('train', BASE_ARRAYS, out=src)
    off = np.asarray(tr['game_offsets'])
    idx = np.concatenate([np.arange(off[g], off[g + 1]) for g in games])
    X = np.asarray(tr['features'][idx]); y = np.asarray(tr['labels'][idx])
    g = np.asarray(tr['game_ids'][idx]); ts = np.asarray(tr['timestamps'][idx])
    hold = B.holdout_ids()
    assert not np.isin(np.unique(g), hold).any(), 'holdout game in train subset'

    grid = None
    if cap == 'tuned':
        va = B.load_split('val', ['features', 'labels'], out=src)
        num_leaves, num_trees, grid = tune_capacity(X, y, np.asarray(va['features']), np.asarray(va['labels']),
                                                    threads, leaves=leaves, max_trees=max_trees)
    else:
        num_leaves, num_trees = capacity(n, cap)
    assert num_leaves <= 255, 'leaf indices are stored as uint8'
    b, n_fit = fit_teacher(X, y, threads, num_leaves, num_trees)
    os.makedirs(out, exist_ok=True)
    b.save_model(teacher_path(out))
    tab = T.leaf_value_table(b)
    assert T.check_sum_identity(b, X) < 1e-3

    B.save_split('train', X, y, g, ts, T.teacher_arrays(b, X, threads, table=tab), out)
    for k, v in T.teacher_arrays(b, swap_teams(X, y)[0], threads, table=tab).items():
        np.save(os.path.join(out, 'train', k + '_swap.npy'), v)
    meta = {'n_games': n, 'n_states': int(len(y)), 'teacher_fit_states': n_fit, 'perm_seed': PERM_SEED,
            'capacity': cap, 'num_leaves': num_leaves, 'n_trees': num_trees, 'tune_grid': grid,
            'source': os.path.relpath(src, REPO), 'splits': {}}
    meta['splits']['train'] = B.stats('train', g, B.offsets_of(g))

    for name in ('val',) + B.EVAL_SPLITS:
        d = os.path.join(out, name)
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(d):  # stale derived/teacher arrays from an old build
            os.remove(os.path.join(d, f))
        for k in BASE_ARRAYS:
            os.symlink(os.path.abspath(os.path.join(src, name, k + '.npy')), os.path.join(d, k + '.npy'))
        Xo = np.asarray(B.load_split(name, ['features'], out=src)['features'])
        for k, v in T.teacher_arrays(b, Xo, threads, table=tab).items():
            np.save(os.path.join(d, k + '.npy'), v)
        meta['splits'][name] = json.load(open(os.path.join(src, 'meta.json')))['splits'].get(name)
    if oof:
        T.build_oof(out, threads, num_leaves=num_leaves, num_trees=num_trees)
    meta['seconds'] = round(time.time() - t0, 1)
    json.dump(meta, open(os.path.join(out, 'meta.json'), 'w'), indent=1)
    print(json.dumps({k: meta[k] for k in ('n_games', 'n_states', 'num_leaves', 'n_trees', 'teacher_fit_states',
                                           'seconds')}), flush=True)


def epochs_for(n_states, batch=8192, target_steps=10_000, lo=4, hi=16):
    """Default schedule length in epochs (the cosine decays to 0 over it; early stopping can end it sooner).
    Small N overfits within 1-2 epochs at lr 1e-3, so a long horizon only means an undecayed lr; tune.py also
    searches max_epochs."""
    steps_per_epoch = math.ceil(2 * n_states / batch)
    return int(min(hi, max(lo, math.ceil(target_steps / steps_per_epoch))))


def tag_of(n, inp, cap='tuned', hp=False):
    """hp: False (fixed defaults), True ('_hp', tune.py) or a suffix string such as 'bo' (hpsearch.py)."""
    sfx = '' if not hp else ('_hp' if hp is True else f'_{hp}')
    return f'scale_n{n}_{inp}' + ('' if cap == 'tuned' else f'_{cap}') + sfx


def run(ns, inp, arms, seeds, extra, cap='tuned'):
    import train_mlp
    for n in ns:
        cache = scale_dir(n, cap)
        meta = json.load(open(os.path.join(cache, 'meta.json')))
        argv = ['--arms', arms, '--input', inp, '--seeds', seeds, '--cache', cache, '--tag', tag_of(n, inp, cap),
                '--max-epochs', str(epochs_for(meta['n_states']))] + extra
        print(f'== N={n} games ({meta["n_states"]} states): train_mlp {" ".join(argv)}', flush=True)
        train_mlp.main(argv)


def tune(ns, inp, arms, seeds, extra, cap='tuned'):
    """Per N: tune.py (trunk random search on 1a, then lambda x lr per arm, then seeds), all on val."""
    import tune as TU
    for n in ns:
        cache = scale_dir(n, cap)
        meta = json.load(open(os.path.join(cache, 'meta.json')))
        argv = ['--cache', cache, '--tag', tag_of(n, inp, cap, hp=True), '--input', inp, '--arms', arms,
                '--seeds', seeds, '--max-epochs', str(epochs_for(meta['n_states']))] + extra
        print(f'== N={n} games ({meta["n_states"]} states): tune {" ".join(argv)}', flush=True)
        TU.main(argv)


def summary(inp, ns=None, cap='tuned', hp=False):
    """Delta vs the size-matched teacher, by arm and N, on every eval split."""
    import train_mlp
    from evaluate import evaluate
    ns = ns or sorted(n for n in (int(d[1:].split('_')[0]) for d in os.listdir(SCALE_ROOT))
                      if os.path.exists(os.path.join(train_mlp.RUNS, tag_of(n, inp, cap, hp), 'summary.json')))
    ns = sorted(set(ns))
    rows = []
    sfx = ('' if cap == 'tuned' else f'_{cap}') + ('' if not hp else ('_hp' if hp is True else f'_{hp}'))
    for n in ns:
        tag = tag_of(n, inp, cap, hp)
        summ = json.load(open(os.path.join(train_mlp.RUNS, tag, 'summary.json')))
        for split in B.EVAL_SPLITS + ('val',):
            arms = {arm: [train_mlp.load_preds(tag, r, split) for r in s['runs']] for arm, s in summ.items()}
            res = evaluate(arms, split, refs=('teacher',), cache=scale_dir(n, cap))
            meta = json.load(open(os.path.join(scale_dir(n, cap), 'meta.json')))
            for arm, r in res['arms'].items():
                rows.append(dict(n=n, split=split, arm=arm, lam=summ.get(arm, {}).get('lam'),
                                 teacher=f"{meta['num_leaves']}L/{meta['n_trees']}T", **_flat(r)))
    json.dump(rows, open(os.path.join(HERE, f'results_scaling_{inp}{sfx}.json'), 'w'), indent=1)
    txt = format_rows(rows, inp + sfx)
    open(os.path.join(HERE, f'results_scaling_{inp}{sfx}.txt'), 'w').write(txt)
    print(txt)
    plot(rows, inp + sfx)


def _flat(r):
    out = {'logloss': r['logloss'], 'seed_sd': r['logloss_seed_sd'], 'seeds': r['n_seeds']}
    d = r.get('deltas', {}).get('teacher')
    if d:
        out.update(delta=d['delta'], ci_lo=d['ci'][0], ci_hi=d['ci'][1])
    return out


def format_rows(rows, inp):
    lines = [f'Scaling ({inp} input): log loss in milli-nats per state; delta = arm - size-matched LGB teacher '
             '(negative = arm better), paired game-bootstrap 95% CI, * = CI excludes 0']
    for split in B.EVAL_SPLITS + ('val',):
        lines.append(f'\n== {split}')
        lines.append(f'{"N games":>8} {"teacher":>9}  {"arm":<8} {"lam":>4} {"seeds":>5} {"logloss":>8} {"seedSD":>6} '
                     f'{"delta":>7}  {"95% CI":>18}')
        for r in sorted((r for r in rows if r['split'] == split), key=lambda r: (r['n'], r['arm'] != 'teacher', r['arm'])):
            if 'delta' in r:
                star = '*' if r['ci_lo'] > 0 or r['ci_hi'] < 0 else ''
                d = f'{r["delta"]:+7.2f}  [{r["ci_lo"]:+7.2f}, {r["ci_hi"]:+7.2f}]{star}'
            else:
                d = ''
            lam = '' if r['lam'] is None else f'{r["lam"]:g}'
            lines.append(f'{r["n"]:>8} {r["teacher"]:>9}  {r["arm"]:<8} {lam:>4} {r["seeds"]:>5} {r["logloss"]:8.2f} '
                         f'{r["seed_sd"]:6.2f} {d}')
    return '\n'.join(lines) + '\n'


def plot(rows, inp):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    splits = B.EVAL_SPLITS + ('val',)
    fig, axes = plt.subplots(1, len(splits), figsize=(5 * len(splits), 4), sharey=False)
    for ax, split in zip(axes, splits):
        rs = [r for r in rows if r['split'] == split and 'delta' in r]
        for arm in sorted({r['arm'] for r in rs}):
            a = sorted((r for r in rs if r['arm'] == arm), key=lambda r: r['n'])
            n = [r['n'] for r in a]
            ax.plot(n, [r['delta'] for r in a], marker='o', label=arm)
            ax.fill_between(n, [r['ci_lo'] for r in a], [r['ci_hi'] for r in a], alpha=0.15)
        ax.axhline(0, color='k', lw=0.8)
        ax.set_xscale('log'); ax.set_xlabel('training games'); ax.set_title(split)
        ax.set_ylabel('log loss - size-matched LGB (milli-nats)')
    axes[0].legend(fontsize=8)
    fig.suptitle(f'State MLPs vs size-matched LightGBM ({inp} input); band = paired bootstrap 95% CI')
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, f'scaling_{inp}.png'), dpi=120)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    extra = []
    if '--' in argv:
        i = argv.index('--'); argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['build', 'run', 'tune', 'summary'])
    ap.add_argument('--n', default='2000,5000,10000,25000')
    ap.add_argument('--input', default='std')
    ap.add_argument('--arms', default=None, help='default: 1a-1f for run, 1b-1f,1s,1g:1c for tune')
    ap.add_argument('--hp', action='store_true', help='summary: the tune (hyperparameter-tuned) runs')
    ap.add_argument('--hp-tag', help="summary: runs tagged scale_n<N>_<input>_<HP_TAG>, e.g. bo (hpsearch.py)")
    ap.add_argument('--tune-leaves', default=','.join(map(str, TUNE_LEAVES)), help='build: teacher num_leaves grid')
    ap.add_argument('--tune-max-trees', type=int, default=TUNE_MAX_TREES, help='build: max boosting rounds')
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--oof', action='store_true')
    ap.add_argument('--capacity', default='tuned', choices=['matched', 'preferred', 'tuned'],
                    help='teacher capacity: the size-matched schedule, 100 leaves x 100 trees at every N, '
                         'or tuned on val per N')
    ap.add_argument('--threads', type=int, default=T.default_threads())
    a = ap.parse_args(argv)
    ns = [int(x) for x in a.n.split(',')]
    if a.cmd == 'build':
        for n in ns:
            build(n, a.threads, a.oof, a.capacity, leaves=[int(x) for x in a.tune_leaves.split(',')],
                  max_trees=a.tune_max_trees)
    elif a.cmd == 'run':
        run(ns, a.input, a.arms or '1a,1b,1c,1d,1e,1f', a.seeds, extra, a.capacity)
    elif a.cmd == 'tune':
        tune(ns, a.input, a.arms or '1b,1c,1d,1e,1f,1s,1g:1c', a.seeds, extra, a.capacity)
    else:
        summary(a.input, ns if '--n' in argv else None, a.capacity, a.hp_tag or a.hp)


if __name__ == '__main__':
    main()

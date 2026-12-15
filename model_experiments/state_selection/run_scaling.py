#!/usr/bin/env python3
"""Scaling sweep for the state-selection experiment.

Does the per-game weighting result (run_state_selection.py) hold as the
training set grows from 20k games to the whole quality-filtered pool, and with
a bigger model? Arms are budget-matched to A (keep each event w.p. --p) as in
the main experiment; the novelty arms are left out (they matched A, and
novelty+w matched B/D).

Memory: the materialized training events (every event after 5 s, ~60M rows
for the full pool) go to an on-disk cache of memory-mapped arrays, built once.
Each (size, arm, seed) then selects on game ids and timestamps alone and
gathers only its own rows, so peak RAM is one model's training set.

Training sizes are nested prefixes of one shuffled order of the pool, with a
fixed dev fold. Arm parameters (k, c, dt) are calibrated once, on the first
--calib-games training games, and reused at every size.

Usage:
  python model_experiments/state_selection/run_scaling.py \
      --sizes 20000,50000,100000,all --seeds 3 \
      --big-trees 600 --big-arms A,B,Bp0.25,Bp0.5,D --big-seeds 2
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import zlib
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402

import state_selection as ss  # noqa: E402
from run_state_selection import (  # noqa: E402
    DEFAULT_HOLDOUT, DEFAULT_POOL, WEIGHTINGS, Selector, bootstrap_delta,
    eval_weights, load_holdout, logloss_vec, weighted_metrics)
from symmetry import swap_teams  # noqa: E402

N_FEAT = 52


# --- On-disk cache of materialized training events ---

def build_cache(entries: list[Any], cache: str, chunk_games: int) -> None:
    os.makedirs(cache, exist_ok=True)
    meta_path = os.path.join(cache, 'meta.json')
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        if meta['n_games'] == len(entries):
            print(f'  cache {cache}: {meta["n_rows"]:,} rows, reusing')
            return
    from event_codec import materialize_entries
    files = {k: open(os.path.join(cache, f'{k}.bin'), 'wb') for k in ('X', 'y', 'g', 'ts')}
    n_rows = 0
    t0 = time.time()
    for i in range(0, len(entries), chunk_games):
        X, y, g, ts = materialize_entries(entries[i:i + chunk_games],
                                          drop_state_probability=0.0)
        assert X.shape[1] == N_FEAT
        files['X'].write(np.ascontiguousarray(X, dtype=np.float32).tobytes())
        files['y'].write(y.astype(np.int8).tobytes())
        files['g'].write(g.astype(np.int64).tobytes())
        files['ts'].write(ts.astype(np.float32).tobytes())
        n_rows += len(y)
        print(f'  cached {min(i + chunk_games, len(entries)):,}/{len(entries):,} games, '
              f'{n_rows:,} rows ({time.time() - t0:.0f}s)')
    for f in files.values():
        f.close()
    with open(meta_path, 'w') as f:
        json.dump({'n_games': len(entries), 'n_rows': n_rows}, f)


def open_cache(cache: str) -> tuple[np.ndarray, ...]:
    with open(os.path.join(cache, 'meta.json')) as f:
        n = json.load(f)['n_rows']

    def mm(name: str, dtype: Any, shape: tuple[int, ...]) -> np.ndarray:
        return np.memmap(os.path.join(cache, f'{name}.bin'), dtype=dtype, mode='r', shape=shape)
    return (mm('X', np.float32, (n, N_FEAT)), np.asarray(mm('y', np.int8, (n,))),
            np.asarray(mm('g', np.int64, (n,))), np.asarray(mm('ts', np.float32, (n,))))


# --- Training ---

def train(X: np.ndarray, y: np.ndarray, w: np.ndarray | None, num_leaves: int,
          num_trees: int, seed: int) -> lgb.Booster:
    """Symmetry-augmented LightGBM, same params as run_state_selection.train."""
    sw_X, sw_y = swap_teams(X, y)
    X2 = np.concatenate([X, sw_X])
    del sw_X
    y2 = np.concatenate([y, sw_y])
    w2 = None if w is None else np.concatenate([w, w])
    param = {
        'num_leaves': num_leaves, 'objective': 'binary',
        'metric': 'binary_logloss', 'boosting': 'gbdt', 'verbose': -1,
        'seed': seed, 'num_threads': min(os.cpu_count() or 1, 16),
    }
    ds = lgb.Dataset(X2, y2, weight=w2, free_raw_data=True)
    ds.construct()
    del X2
    return lgb.train(param, ds, num_boost_round=num_trees)


# --- Main ---

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pool', default=DEFAULT_POOL)
    ap.add_argument('--holdout', default=DEFAULT_HOLDOUT)
    ap.add_argument('--benchmark', default='',
                    help='benchmark dir from build_benchmark.py (all_games.kqg + components.csv); '
                         'replaces --holdout, and all its games are excluded from training')
    ap.add_argument('--max-games', type=int, default=0, help='cap on pool games (0 = all)')
    ap.add_argument('--dev-games', type=int, default=5_000)
    ap.add_argument('--calib-games', type=int, default=5_000)
    ap.add_argument('--chunk-games', type=int, default=5_000)
    ap.add_argument('--sizes', default='20000,50000,100000,all')
    ap.add_argument('--arms', default='A,B,Bp0.25,Bp0.5,Bp0.75,D,C+w0.5')
    ap.add_argument('--p', type=float, default=0.1)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--num-leaves', type=int, default=100)
    ap.add_argument('--num-trees', type=int, default=100)
    ap.add_argument('--big-trees', type=int, default=0,
                    help='also train this many trees at the largest size')
    ap.add_argument('--big-arms', default='A,B,Bp0.25,Bp0.5,D')
    ap.add_argument('--big-seeds', type=int, default=2)
    ap.add_argument('--bootstrap', type=int, default=1000)
    ap.add_argument('--cache', default=os.path.join(ROOT, '.cache', 'state_selection_scaling'))
    ap.add_argument('--out-dir', default=os.path.join(HERE, 'results'))
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore[union-attr]
    os.chdir(ROOT)
    os.makedirs(args.out_dir, exist_ok=True)
    t_start = time.time()

    # Selector needs these from the main experiment's args.
    args.window, args.floor = 8, 0.0
    arm_names = [a.strip() for a in args.arms.split(',') if a.strip()]
    if 'A' not in arm_names:
        arm_names.insert(0, 'A')
    big_arms = [a.strip() for a in args.big_arms.split(',') if a.strip()] if args.big_trees else []
    for a in arm_names + big_arms:
        if Selector(a, args, {}).kind == 'novelty':
            raise SystemExit('novelty arms are not supported in the scaling sweep')

    print('Loading data...')
    from packed_games import read_packed_games
    from event_codec import materialize_entries
    bench_sets: list[tuple[str, Any]] = []
    if args.benchmark:
        import pandas as pd
        comp = pd.read_csv(os.path.join(args.benchmark, 'components.csv'))
        comp_of = dict(zip(comp.game_id.tolist(), comp.component.tolist()))
        bench = [(gid, d) for gid, d in read_packed_games(os.path.join(args.benchmark, 'all_games.kqg'))]
        exclude = {gid for gid, _ in bench} | set(comp_of)
        groups = {'bench': bench,
                  'tourn': [e for e in bench if comp_of[e[0]].startswith('tourn')],
                  'high_login': [e for e in bench if comp_of[e[0]] == 'high_login']}
        for name, ents in groups.items():
            print(f'  benchmark {name}: {len(ents):,} games')
            bench_sets.append((name, materialize_entries(ents, drop_state_probability=0.0)))
        del bench
        holdout = None
    else:
        holdout = load_holdout(args.holdout)
        exclude = set() if holdout is None else set(np.unique(holdout[2]).tolist())
    entries = [(gid, d) for gid, d in read_packed_games(args.pool) if gid not in exclude]
    if args.max_games:
        entries = entries[:args.max_games]
    random.Random(0).shuffle(entries)
    dev_entries = entries[:args.dev_games]
    train_entries = entries[args.dev_games:]
    del entries
    n_train_games = len(train_entries)
    sizes = sorted({n_train_games if s == 'all' else min(int(s), n_train_games)
                    for s in args.sizes.split(',')})
    print(f'  {n_train_games:,} training games, {len(dev_entries):,} dev games; sizes {sizes}')

    print('Building training cache...')
    build_cache(train_entries, args.cache, args.chunk_games)
    del train_entries
    Xc, yc, gc, tsc = open_cache(args.cache)
    starts_all = ss.game_starts(gc)
    assert len(starts_all) - 1 == n_train_games, 'game ids must be contiguous and unique'

    print('Loading eval sets...')
    eval_sets: dict[str, dict[str, Any]] = {}
    named = [('dev', materialize_entries(dev_entries, drop_state_probability=0.0))]
    del dev_entries
    if holdout is not None:
        named.append(('holdout', holdout))
    named += bench_sets
    del bench_sets
    for name, (X, y, g, ts) in named:
        sw_X, sw_y = swap_teams(X, y)
        w = eval_weights(g, ts)
        eval_sets[name] = {
            'X': np.concatenate([X, sw_X]), 'y': np.concatenate([y, sw_y]).astype(np.float64),
            'g': np.concatenate([g, g]), 'w': {k: np.concatenate([v, v]) for k, v in w.items()},
            'n_games': len(np.unique(g)), 'n_states': len(y),
        }
    del named

    print('Calibrating arms...')
    calib_rows = int(starts_all[args.calib_games])
    calib_chunk = (None, None, gc[:calib_rows], tsc[:calib_rows])
    calib_starts = starts_all[:args.calib_games + 1]
    selectors = {a: Selector(a, args, {}) for a in dict.fromkeys(arm_names + big_arms)}
    for sel in selectors.values():
        sel.calibrate(calib_chunk, calib_starts, None)  # type: ignore[arg-type]

    configs = [(n, args.num_trees, arm_names, args.seeds) for n in sizes]
    if args.big_trees:
        configs.append((sizes[-1], args.big_trees, big_arms, args.big_seeds))

    results: dict[str, Any] = {'args': vars(args), 'n_train_games': n_train_games,
                               'params': {a: s.param for a, s in selectors.items()},
                               'eval_sets': {e: {'n_games': es['n_games'], 'n_states': es['n_states']}
                                             for e, es in eval_sets.items()},
                               'configs': []}
    out_json = os.path.join(args.out_dir, 'scaling.json')
    for n_games, n_trees, arms, n_seeds in configs:
        rows = int(starts_all[n_games])
        g, ts, starts = gc[:rows], tsc[:rows], starts_all[:n_games + 1]
        n_events = rows
        print(f'\n== {n_games:,} games ({n_events:,} events), {n_trees} trees ==')
        cfg: dict[str, Any] = {'n_games': n_games, 'n_events': n_events,
                               'num_trees': n_trees, 'arms': {}}
        preds: dict[str, dict[str, list[np.ndarray]]] = {}
        for a in arms:
            sel = selectors[a]
            arm_res: dict[str, Any] = {'seeds': []}
            preds[a] = {e: [] for e in eval_sets}
            for s in range(n_seeds):
                rng = np.random.default_rng([s, n_games, zlib.crc32(a.encode())])
                t0 = time.time()
                idx, w = sel.select((None, None, g, ts), starts, None, rng)  # type: ignore[arg-type]
                X = np.asarray(Xc[idx])
                y = yc[idx]
                w = w * (len(w) / w.sum())
                uniform = bool(np.allclose(w, 1.0))
                t_sel = time.time() - t0
                model = train(X, y, None if uniform else w, args.num_leaves, n_trees, s)
                del X, y
                seed_res: dict[str, Any] = {'n_train_states': int(len(idx)),
                                            'select_s': round(t_sel, 1),
                                            'train_s': round(time.time() - t0 - t_sel, 1)}
                for e, es in eval_sets.items():
                    p = model.predict(es['X'], num_threads=os.cpu_count() or 1)
                    preds[a][e].append(p.astype(np.float32))
                    seed_res[e] = {k: weighted_metrics(p, es['y'], wk)
                                   for k, wk in es['w'].items()}
                del model
                arm_res['seeds'].append(seed_res)
                print(f'  {a:<8} seed {s}: {len(idx):,} states, train {seed_res["train_s"]:.0f}s  '
                      f'dev ll event={seed_res["dev"]["event"]["log_loss"]:.4f} '
                      f'game_time={seed_res["dev"]["game_time"]["log_loss"]:.4f}')
            cfg['arms'][a] = arm_res

        rng = np.random.default_rng(0)
        for e, es in eval_sets.items():
            base = [logloss_vec(p, es['y']) for p in preds['A'][e]]
            base_mean = logloss_vec(np.mean(preds['A'][e], axis=0), es['y'])
            for a in arms:
                r = cfg['arms'][a]
                r.setdefault('mean', {})[e] = {
                    k: {m: {'mean': float(np.mean([sr[e][k][m] for sr in r['seeds']])),
                            'std': float(np.std([sr[e][k][m] for sr in r['seeds']]))}
                        for m in r['seeds'][0][e][k]}
                    for k in es['w']}
                if a == 'A':
                    continue
                loss_mean = logloss_vec(np.mean(preds[a][e], axis=0), es['y'])
                losses = [logloss_vec(p, es['y']) for p in preds[a][e]]
                r.setdefault('delta_vs_A', {})[e] = {}
                for k, wk in es['w'].items():
                    d = bootstrap_delta(loss_mean, base_mean, wk, es['g'], args.bootstrap, rng)
                    # Paired per-seed deltas (seed s of the arm vs seed s of A).
                    per_seed = [float(np.average(la - lb, weights=wk))
                                for la, lb in zip(losses, base)]
                    d['seed_mean'] = float(np.mean(per_seed))
                    d['seed_std'] = float(np.std(per_seed))
                    r['delta_vs_A'][e][k] = d
        results['configs'].append(cfg)
        results['elapsed_s'] = round(time.time() - t_start, 1)
        with open(out_json, 'w') as f:
            json.dump(results, f, indent=2)
        print(f'  wrote {out_json} ({results["elapsed_s"]:.0f}s elapsed)')

    summary = render_summary(results, list(eval_sets))
    with open(os.path.join(args.out_dir, 'scaling_summary.md'), 'w') as f:
        f.write(summary)
    print('\n' + summary)
    plot(results, list(eval_sets), os.path.join(args.out_dir, 'scaling_delta.png'))
    print(f'Done in {time.time() - t_start:.0f}s')


def render_summary(res: dict[str, Any], evals: list[str]) -> str:
    out = ['# State selection scaling results', '',
           f'{res["n_train_games"]:,} training games available; budget p={res["args"]["p"]}; '
           f'{res["args"]["num_leaves"]} leaves. Arm parameters calibrated on the first '
           f'{res["args"]["calib_games"]:,} games: ' +
           ', '.join(f'{a}={v:.4g}' for a, v in res['params'].items()) + '.', '']
    for cfg in res['configs']:
        arms = list(cfg['arms'])
        n_seeds = len(cfg['arms']['A']['seeds'])
        out += [f'## {cfg["n_games"]:,} games, {cfg["num_trees"]} trees '
                f'({cfg["n_events"]:,} events, {n_seeds} seeds)', '']
        for e in evals:
            out += [f'**{e}**: log loss (mean of seeds); Δ vs A from seed-averaged predictions '
                    'with 95% CI over games', '',
                    '| Arm | ' + ' | '.join(WEIGHTINGS) + ' | AUC (event) | ECE event | ECE game_time |',
                    '|---|' + '---|' * (len(WEIGHTINGS) + 3)]
            for a in arms:
                r = cfg['arms'][a]
                cells = []
                for k in WEIGHTINGS:
                    ll = r['mean'][e][k]['log_loss']['mean']
                    if a == 'A':
                        cells.append(f'{ll:.4f}')
                    else:
                        d = r['delta_vs_A'][e][k]
                        sig = '**' if d['hi'] < 0 or d['lo'] > 0 else ''
                        cells.append(f'{ll:.4f} ({sig}{d["delta"]:+.4f}{sig} '
                                     f'[{d["lo"]:+.4f}, {d["hi"]:+.4f}])')
                m = r['mean'][e]
                out.append(f'| {a} | ' + ' | '.join(cells) +
                           f' | {m["event"]["auc"]["mean"]:.4f} | {m["event"]["ece"]["mean"]:.4f}'
                           f' | {m["game_time"]["ece"]["mean"]:.4f} |')
            out.append('')
    out += ['Bold deltas: 95% CI excludes 0. Negative = better than A.', '']
    return '\n'.join(out)


def plot(res: dict[str, Any], evals: list[str], path: str) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    base_trees = res['args']['num_trees']
    cfgs = [c for c in res['configs'] if c['num_trees'] == base_trees]
    big = [c for c in res['configs'] if c['num_trees'] != base_trees]
    arms = [a for a in cfgs[0]['arms'] if a != 'A']
    colors = dict(zip(arms, plt.get_cmap('tab10').colors))
    fig, axes = plt.subplots(len(evals), 2, figsize=(12, 4.2 * len(evals)), squeeze=False)
    for i, e in enumerate(evals):
        for j, k in enumerate(('event', 'game_time')):
            ax = axes[i][j]
            for a in arms:
                xs = [c['n_games'] for c in cfgs]
                mu = np.array([c['arms'][a]['delta_vs_A'][e][k]['seed_mean'] for c in cfgs])
                sd = np.array([c['arms'][a]['delta_vs_A'][e][k]['seed_std'] for c in cfgs])
                ax.plot(xs, mu, marker='o', color=colors[a], label=a)
                ax.fill_between(xs, mu - sd, mu + sd, color=colors[a], alpha=0.15)
                for c in big:
                    if a in c['arms']:
                        d = c['arms'][a]['delta_vs_A'][e][k]['seed_mean']
                        ax.scatter([c['n_games']], [d], marker='*', s=140,
                                   color=colors[a], edgecolor='black', zorder=5)
            ax.axhline(0, color='gray', lw=1)
            ax.set_xscale('log')
            ax.set_xlabel('training games')
            ax.set_ylabel('Δ log loss vs A (negative = better)')
            ax.set_title(f'{e}, {k} weighting')
            ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=8, ncol=2)
    if big:
        fig.suptitle(f'Lines: {base_trees} trees (band: mean ± std of paired per-seed deltas). '
                     f'Stars: {big[0]["num_trees"]} trees at the largest size.', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f'Wrote {path}')


if __name__ == '__main__':
    main()

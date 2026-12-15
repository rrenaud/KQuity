#!/usr/bin/env python3
"""Compare game-state selection schemes for the win-probability model.

Every arm gets the same budget of training states (the count the current
scheme, A: keep each event w.p. --p, produces), so the question each arm
answers is "which N states should we train on?", not "how many?".

Arms (see state_selection.py for the selectors):
  A          keep each event w.p. p                      (current scheme)
  B          ~k states per game, evenly by event index
  Bp<a>      ~c * n_g^a states per game (n_g = events), evenly by event index;
             a=0 is B, a=1 is proportional to length (e.g. Bp0.5)
  C          state in force every dt seconds (weighted by grid points covered)
  D          C, then every game gets equal total weight
  E_leaf     novelty: L1 distance of trial-model leaf values
  E_frac     novelty: number of trial trees whose leaf differs ("c% disagree")
  Ep_gain    novelty: split gain where the two root-to-leaf paths part
  Ep_value   novelty: gap between the two subtrees' values where paths part
  Ep_edges   novelty: number of edges between the two leaves
Append "+w" to any arm to also give each game equal total weight (D = C+w),
or "+w<a>" to make each game's total weight proportional to n_g^a (+w = +w0).

Novelty arms keep a state only if it is farther than tau (calibrated to the
budget) from each of the last --window kept states of its game, plus a random
floor of --floor of all events. The trial model is trained on a separate fold
of games with scheme A.

Evaluation: the dev fold (same pool, unseen games) and the late-tournament
holdout, both with every state, symmetry-augmented, scored under four
weightings of the eval states:
  event      every event state counts once (what A and the old metrics assume)
  time       uniform in game time (state weight = seconds it is in force)
  game       every game counts equally, events uniform within a game
  game_time  every game counts equally, uniform in time within a game
Deltas vs A come with a 95% bootstrap CI over games (predictions averaged over
seeds, paired by eval state).

Usage:
  python model_experiments/state_selection/run_state_selection.py \
      --train-games 20000 --seeds 3
  # smoke test on the bundled benchmark CSVs:
  python model_experiments/state_selection/run_state_selection.py \
      --csv-glob 'tests/benchmark_events_*.csv.gz' --trial-games 400 \
      --train-games 1000 --dev-games 400 --chunk-games 500 --seeds 2 \
      --num-trees 30 --trial-trees 30 --out-dir /tmp/ss_smoke
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import zlib
from collections.abc import Iterator
from typing import Any, NamedTuple

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import sklearn.metrics  # noqa: E402

import state_selection as ss  # noqa: E402
from eval_metrics import compute_kq_metrics  # noqa: E402
from symmetry import swap_teams  # noqa: E402

DEFAULT_POOL = 'quality_filtered/encoded/all_games.kqg'
DEFAULT_HOLDOUT = 'late_tournament_games/encoded/all_games.kqg'
DEFAULT_ARMS = ('A,B,Bp0.25,Bp0.5,Bp0.75,C,D,C+w0.5,E_leaf,E_frac,Ep_gain,Ep_value,'
                'Ep_edges,Ep_gain+w,Ep_value+w,Ep_gain+w0.5')
WEIGHTINGS = ('event', 'time', 'game', 'game_time')

Chunk = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]  # X, y, gids, ts


# --- Data ---

class Source:
    """Splits a pool of games into trial/train/dev folds and yields chunks of
    fully materialized states (every event after 5 s) for each fold."""

    def __init__(self, args: argparse.Namespace, exclude: set[int]) -> None:
        self.chunk_games = args.chunk_games
        sizes = {'trial': args.trial_games, 'train': args.train_games,
                 'dev': args.dev_games}
        need = sum(sizes.values())
        if args.csv_glob:
            from fast_materialize import fast_materialize
            X, y, g, ts = fast_materialize(args.csv_glob)
            keep = ~np.isin(g, list(exclude))
            self.csv: Chunk | None = (X[keep], y[keep], g[keep], ts[keep])
            gids = list(dict.fromkeys(self.csv[2].tolist()))
            entries: list[Any] = gids
        else:
            from packed_games import read_packed_games
            self.csv = None
            entries = []
            for gid, data in read_packed_games(args.pool):
                if gid in exclude:
                    continue
                entries.append((gid, data))
                if len(entries) >= need:
                    break
        if len(entries) < need:
            raise SystemExit(f'pool has {len(entries)} games, need {need}')
        # The pool is sorted by quality; take the top `need`, then shuffle so
        # every fold has the same quality mix.
        entries = entries[:need]
        random.Random(0).shuffle(entries)
        self.folds: dict[str, list[Any]] = {}
        start = 0
        for name, n in sizes.items():
            self.folds[name] = entries[start:start + n]
            start += n

    def chunks(self, fold: str) -> Iterator[Chunk]:
        items = self.folds[fold]
        for i in range(0, len(items), self.chunk_games):
            part = items[i:i + self.chunk_games]
            if self.csv is not None:
                X, y, g, ts = self.csv
                m = np.isin(g, part)
                yield X[m], y[m], g[m], ts[m]
            else:
                from event_codec import materialize_entries
                yield materialize_entries(part, drop_state_probability=0.0)

    def load(self, fold: str) -> Chunk:
        parts = list(self.chunks(fold))
        return tuple(np.concatenate([p[i] for p in parts]) for i in range(4))  # type: ignore[return-value]


def load_holdout(path: str) -> Chunk | None:
    if not os.path.exists(path) and not os.path.exists(path[:-4] + '.bin'):
        print(f'  holdout {path} not found; skipping')
        return None
    from event_codec import fast_materialize_from_codec
    return fast_materialize_from_codec(path)


# --- Training ---

def train(X: np.ndarray, y: np.ndarray, w: np.ndarray | None, num_leaves: int,
          num_trees: int, seed: int) -> lgb.Booster:
    sw_X, sw_y = swap_teams(X, y)
    X2 = np.concatenate([X, sw_X])
    y2 = np.concatenate([y, sw_y])
    w2 = None if w is None else np.concatenate([w, w])
    param = {
        'num_leaves': num_leaves, 'objective': 'binary',
        'metric': 'binary_logloss', 'boosting': 'gbdt', 'verbose': -1,
        'seed': seed, 'num_threads': min(os.cpu_count() or 1, 16),
    }
    return lgb.train(param, lgb.Dataset(X2, y2, weight=w2), num_boost_round=num_trees)


# --- Arms ---

class Arm(NamedTuple):
    kind: str                 # bernoulli, per_game, time or novelty
    dist: str | None          # novelty distance kind
    w_alpha: float | None     # game reweighting exponent (None: no reweighting)
    sel_alpha: float = 0.0    # per_game: states per game ~ n_g^sel_alpha


def _alpha(text: str, name: str) -> float:
    try:
        a = float(text)
    except ValueError:
        raise SystemExit(f'bad exponent in arm {name!r}') from None
    if not 0.0 <= a <= 1.0:
        raise SystemExit(f'exponent in arm {name!r} must be in [0, 1]')
    return a


def parse_arm(name: str) -> Arm:
    """'Ep_gain+w' -> Arm('novelty', 'gain', 0.0); 'Bp0.5' -> Arm('per_game',
    None, None, 0.5); 'C+w0.5' -> Arm('time', None, 0.5)."""
    base, sep, suffix = name.partition('+')
    w_alpha: float | None = None
    if sep:
        if not suffix.startswith('w'):
            raise SystemExit(f'unknown arm suffix in {name!r}')
        w_alpha = _alpha(suffix[1:], name) if suffix[1:] else 0.0
    if base == 'D':
        if sep:
            raise SystemExit(f'D already has game weights; use C{"+" + suffix}')
        return Arm('time', None, 0.0)
    if base in ('A', 'B', 'C'):
        return Arm({'A': 'bernoulli', 'B': 'per_game', 'C': 'time'}[base], None, w_alpha)
    if base.startswith('Bp'):
        return Arm('per_game', None, w_alpha, _alpha(base[2:], name))
    for prefix in ('E_', 'Ep_'):
        if base.startswith(prefix) and base[len(prefix):] in ss.DISTANCE_KINDS:
            return Arm('novelty', base[len(prefix):], w_alpha)
    raise SystemExit(f'unknown arm {name!r}')


class Selector:
    def __init__(self, name: str, args: argparse.Namespace,
                 tables: dict[str, np.ndarray]) -> None:
        self.name = name
        self.arm = parse_arm(name)
        self.kind, self.dist = self.arm.kind, self.arm.dist
        self.args = args
        self.table = tables[self.dist] if self.dist else None
        self.param = args.p  # p, k, dt or tau; set by calibrate()

    def select(self, chunk: Chunk, starts: np.ndarray, leaves: np.ndarray | None,
               rng: np.random.Generator, param: float | None = None
               ) -> tuple[np.ndarray, np.ndarray]:
        x = self.param if param is None else param
        _, _, g, ts = chunk
        if self.kind == 'bernoulli':
            idx, w = ss.select_bernoulli(len(g), x, rng)
        elif self.kind == 'per_game':
            idx, w = ss.select_per_game(starts, x, rng, self.arm.sel_alpha)
        elif self.kind == 'time':
            idx, w = ss.select_time_grid(starts, ts, x, rng)
        else:
            assert leaves is not None and self.table is not None
            idx, w = ss.select_novelty(leaves, starts, self.table, x,
                                       self.args.window, rng, self.args.floor)
        if self.arm.w_alpha is not None and len(idx):
            sizes = None
            if self.arm.w_alpha != 0.0:  # each kept row's game event count
                game_of_row = np.searchsorted(starts, idx, side='right') - 1
                sizes = np.diff(starts)[game_of_row].astype(np.float64)
            w = ss.per_game_weights(g[idx], w, sizes, self.arm.w_alpha)
        return idx, w

    def calibrate(self, chunk: Chunk, starts: np.ndarray,
                  leaves: np.ndarray | None) -> None:
        """Set the arm's parameter so it keeps about p * (events) states."""
        n = len(chunk[2])
        target = int(round(self.args.p * n))

        def count(x: float) -> int:
            rng = np.random.default_rng(999)
            return len(self.select(chunk, starts, leaves, rng, x)[0])

        if self.kind == 'bernoulli':
            self.param = self.args.p
        elif self.kind == 'per_game':
            self.param = ss.bisect_param(count, target, 0.0,
                                         float(np.diff(starts).max()), True)
        elif self.kind == 'time':
            span = float(chunk[3].max() - chunk[3].min()) + 1.0
            self.param = ss.bisect_param(count, target, 1e-3, span, False)
        else:
            assert self.table is not None
            hi = ss.novelty_distance_bound(self.table)
            self.param = ss.bisect_param(count, target, 0.0, hi, False)
        print(f'    {self.name:<12} param={self.param:.5g}  '
              f'kept {count(self.param):,} / target {target:,}')


# --- Metrics ---

def eval_weights(g: np.ndarray, ts: np.ndarray) -> dict[str, np.ndarray]:
    t = ss.time_gap_weights(g, ts)
    return {'event': np.ones(len(g)), 'time': t,
            'game': ss.per_game_weights(g), 'game_time': ss.per_game_weights(g, t)}


def weighted_metrics(p: np.ndarray, y: np.ndarray, w: np.ndarray) -> dict[str, float]:
    m = w > 0
    p, y, w = np.clip(p[m], 1e-7, 1 - 1e-7), y[m], w[m]
    ws = w.sum()
    bins = np.minimum((p * 10).astype(int), 9)
    ece = 0.0
    for b in range(10):
        sel = bins == b
        if sel.any():
            wb = w[sel]
            ece += wb.sum() / ws * abs(np.average(p[sel], weights=wb) -
                                       np.average(y[sel], weights=wb))
    return {
        'log_loss': float(sklearn.metrics.log_loss(y, p, sample_weight=w, labels=[0, 1])),
        'brier': float(np.average((p - y) ** 2, weights=w)),
        'auc': float(sklearn.metrics.roc_auc_score(y, p, sample_weight=w)),
        'accuracy': float(np.average((p > 0.5) == y, weights=w)),
        'ece': float(ece),
    }


def logloss_vec(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def bootstrap_delta(loss_arm: np.ndarray, loss_base: np.ndarray, w: np.ndarray,
                    g: np.ndarray, n_boot: int, rng: np.random.Generator
                    ) -> dict[str, float]:
    """Weighted mean of (arm - base) loss with a 95% CI, resampling games."""
    _, inv = np.unique(g, return_inverse=True)
    num = np.bincount(inv, weights=w * (loss_arm - loss_base))
    den = np.bincount(inv, weights=w)
    n_g = len(num)
    est = num.sum() / den.sum()
    boots = np.empty(n_boot)
    for b in range(n_boot):
        s = rng.integers(0, n_g, n_g)
        boots[b] = num[s].sum() / den[s].sum()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {'delta': float(est), 'lo': float(lo), 'hi': float(hi)}


def selection_stats(lengths: np.ndarray, durations: np.ndarray,
                    kept: np.ndarray, kept_w: np.ndarray,
                    gaps: list[np.ndarray]) -> dict[str, float]:
    """How a selection spreads over games: is it still driven by length?"""
    from scipy.stats import spearmanr
    q = np.quantile(durations, [0.25, 0.75])
    short, long_ = durations <= q[0], durations >= q[1]
    total_w = kept_w.sum()
    gap = np.concatenate(gaps) if gaps else np.zeros(0)
    return {
        'kept': int(kept.sum()),
        'kept_per_game': float(kept.mean()),
        'spearman_kept_vs_events': float(spearmanr(kept, lengths).statistic),
        'long_over_short_kept_ratio': float(kept[long_].mean() / max(kept[short].mean(), 1e-9)),
        'weight_share_longest_quartile': float(kept_w[long_].sum() / total_w) if total_w else 0.0,
        'median_gap_s': float(np.median(gap)) if len(gap) else float('nan'),
        'p10_gap_s': float(np.percentile(gap, 10)) if len(gap) else float('nan'),
    }


# --- Main ---

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pool', default=DEFAULT_POOL)
    ap.add_argument('--csv-glob', help='use raw CSVs instead of --pool (smoke tests)')
    ap.add_argument('--holdout', default=DEFAULT_HOLDOUT)
    ap.add_argument('--trial-games', type=int, default=10_000)
    ap.add_argument('--train-games', type=int, default=20_000)
    ap.add_argument('--dev-games', type=int, default=5_000)
    ap.add_argument('--chunk-games', type=int, default=5_000)
    ap.add_argument('--p', type=float, default=0.1,
                    help='budget: arm A keep rate; other arms match its count')
    ap.add_argument('--arms', default=DEFAULT_ARMS)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--window', type=int, default=8)
    ap.add_argument('--floor', type=float, default=0.01,
                    help='novelty arms: random keep rate on top of novelty')
    ap.add_argument('--num-leaves', type=int, default=100)
    ap.add_argument('--num-trees', type=int, default=100)
    ap.add_argument('--trial-leaves', type=int, default=100)
    ap.add_argument('--trial-trees', type=int, default=100)
    ap.add_argument('--bootstrap', type=int, default=1000)
    ap.add_argument('--out-dir', default=os.path.join(ROOT, 'model_experiments',
                                                      'state_selection', 'results'))
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore[union-attr]
    os.chdir(ROOT)
    os.makedirs(args.out_dir, exist_ok=True)
    t_start = time.time()

    arm_names = [a.strip() for a in args.arms.split(',') if a.strip()]
    if 'A' not in arm_names:
        arm_names.insert(0, 'A')
    kinds_needed = {parse_arm(a).dist for a in arm_names} - {None}

    print('Loading data...')
    holdout = None if args.csv_glob else load_holdout(args.holdout)
    exclude = set() if holdout is None else set(np.unique(holdout[2]).tolist())
    src = Source(args, exclude)

    # Trial model for the novelty arms.
    tables: dict[str, np.ndarray] = {}
    trial = None
    if kinds_needed:
        print(f'Training trial model ({args.trial_leaves}L/{args.trial_trees}T)...')
        tX, ty, _, _ = src.load('trial')
        sel = np.random.default_rng(12345).random(len(ty)) < args.p
        trial = train(tX[sel], ty[sel], None, args.trial_leaves, args.trial_trees, 0)
        del tX, ty
        dump = trial.dump_model()
        for kind in sorted(kinds_needed):  # type: ignore[type-var]
            tables[kind] = ss.build_distance_tables(dump, kind)  # type: ignore[arg-type]
        if args.trial_leaves > 255:
            raise SystemExit('trial model needs <= 255 leaves (uint8 leaf ids)')

    def leaves_of(X: np.ndarray) -> np.ndarray | None:
        if trial is None:
            return None
        return trial.predict(X, pred_leaf=True).astype(np.uint8)

    selectors = [Selector(a, args, tables) for a in arm_names]

    # Select training states, chunk by chunk.
    print('Selecting training states...')
    picked: dict[tuple[str, int], list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {
        (a, s): [] for a in arm_names for s in range(args.seeds)}
    diag: dict[str, dict[str, list[np.ndarray]]] = {
        a: {'kept': [], 'kept_w': [], 'gaps': []} for a in arm_names}
    lengths: list[np.ndarray] = []
    durations: list[np.ndarray] = []
    n_events = 0
    for ci, chunk in enumerate(src.chunks('train')):
        X, y, g, ts = chunk
        starts = ss.game_starts(g)
        leaves = leaves_of(X) if kinds_needed else None
        n_events += len(g)
        lengths.append(np.diff(starts))
        durations.append(ts[starts[1:] - 1] - ts[starts[:-1]])
        if ci == 0:
            print('  calibrating on first chunk:')
            for sel_ in selectors:
                sel_.calibrate(chunk, starts, leaves)
        game_of_row = np.repeat(np.arange(len(starts) - 1), np.diff(starts))
        for s in range(args.seeds):
            for sel_ in selectors:
                rng = np.random.default_rng([s, ci, zlib.crc32(sel_.name.encode())])
                idx, w = sel_.select(chunk, starts, leaves, rng)
                picked[(sel_.name, s)].append((X[idx], y[idx], w))
                if s == 0:
                    gr = game_of_row[idx]
                    d = diag[sel_.name]
                    d['kept'].append(np.bincount(gr, minlength=len(starts) - 1))
                    d['kept_w'].append(np.bincount(gr, weights=w, minlength=len(starts) - 1))
                    same = gr[1:] == gr[:-1]
                    d['gaps'].append((ts[idx][1:] - ts[idx][:-1])[same])
        print(f'  chunk {ci}: {len(g):,} events from {len(starts) - 1:,} games')
    all_len, all_dur = np.concatenate(lengths), np.concatenate(durations)
    sel_stats = {a: selection_stats(all_len, all_dur, np.concatenate(d['kept']),
                                    np.concatenate(d['kept_w']), d['gaps'])
                 for a, d in diag.items()}

    # Eval sets.
    print('Loading eval sets...')
    eval_sets: dict[str, dict[str, Any]] = {}
    named = [('dev', src.load('dev'))] + ([('holdout', holdout)] if holdout else [])
    for name, (X, y, g, ts) in named:
        sw_X, sw_y = swap_teams(X, y)
        w = eval_weights(g, ts)
        eval_sets[name] = {
            'X': np.concatenate([X, sw_X]), 'y': np.concatenate([y, sw_y]).astype(np.float64),
            'g': np.concatenate([g, g]), 'w': {k: np.concatenate([v, v]) for k, v in w.items()},
            'n_games': len(np.unique(g)), 'n_states': len(y),
        }

    # Train and evaluate.
    results: dict[str, Any] = {'args': vars(args), 'n_train_events': n_events,
                               'arms': {}}
    preds: dict[str, dict[str, list[np.ndarray]]] = {a: {e: [] for e in eval_sets}
                                                     for a in arm_names}
    for sel_ in selectors:
        a = sel_.name
        arm_res: dict[str, Any] = {'param': sel_.param, 'selection': sel_stats[a],
                                   'seeds': []}
        for s in range(args.seeds):
            parts = picked.pop((a, s))
            X = np.concatenate([p[0] for p in parts])
            y = np.concatenate([p[1] for p in parts])
            w = np.concatenate([p[2] for p in parts])
            w = w * (len(w) / w.sum())
            uniform = bool(np.allclose(w, 1.0))
            t0 = time.time()
            model = train(X, y, None if uniform else w, args.num_leaves,
                          args.num_trees, s)
            seed_res: dict[str, Any] = {'n_train_states': len(y),
                                        'train_s': round(time.time() - t0, 1)}
            for e, es in eval_sets.items():
                p = model.predict(es['X'])
                preds[a][e].append(p.astype(np.float32))
                seed_res[e] = {k: weighted_metrics(p, es['y'], wk)
                               for k, wk in es['w'].items()}
                if e == 'holdout' or len(eval_sets) == 1:
                    n0 = es['n_states']
                    seed_res[e]['kq'] = compute_kq_metrics(model, es['X'][:n0], es['y'][:n0])
            arm_res['seeds'].append(seed_res)
            ll = seed_res['dev']['event']['log_loss']
            llg = seed_res['dev']['game_time']['log_loss']
            print(f'  {a:<12} seed {s}: {len(y):,} states  dev ll event={ll:.4f} '
                  f'game_time={llg:.4f}')
        results['arms'][a] = arm_res

    # Seed-averaged metrics and paired deltas vs A.
    rng = np.random.default_rng(0)
    for e, es in eval_sets.items():
        base_loss = logloss_vec(np.mean(preds['A'][e], axis=0), es['y'])
        for a in arm_names:
            p_mean = np.mean(preds[a][e], axis=0)
            loss = logloss_vec(p_mean, es['y'])
            mean_block = results['arms'][a].setdefault('mean', {})
            delta_block = results['arms'][a].setdefault('delta_vs_A', {})
            mean_block[e] = {}
            delta_block[e] = {}
            for k, wk in es['w'].items():
                vals = [sr[e][k] for sr in results['arms'][a]['seeds']]
                mean_block[e][k] = {m: {'mean': float(np.mean([v[m] for v in vals])),
                                        'std': float(np.std([v[m] for v in vals]))}
                                    for m in vals[0]}
                if a != 'A':
                    delta_block[e][k] = bootstrap_delta(loss, base_loss, wk, es['g'],
                                                        args.bootstrap, rng)

    results['eval_sets'] = {e: {'n_games': es['n_games'], 'n_states': es['n_states']}
                            for e, es in eval_sets.items()}
    results['elapsed_s'] = round(time.time() - t_start, 1)
    with open(os.path.join(args.out_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    summary = render_summary(results, arm_names, list(eval_sets))
    with open(os.path.join(args.out_dir, 'summary.md'), 'w') as f:
        f.write(summary)
    print('\n' + summary)
    print(f'Wrote {args.out_dir}/results.json and summary.md '
          f'({results["elapsed_s"]:.0f}s)')


def render_summary(res: dict[str, Any], arms: list[str], evals: list[str]) -> str:
    out = ['# State selection results', '',
           f'{res["n_train_events"]:,} candidate training events; '
           f'{res["args"]["seeds"]} seeds; budget p={res["args"]["p"]}.', '']
    out += ['## Selection', '',
            '| Arm | Param | Kept | Kept/game | Spearman(kept, events) | '
            'Long/short kept | Weight share, longest 25% | Median gap (s) |',
            '|---|---|---|---|---|---|---|---|']
    for a in arms:
        s = res['arms'][a]['selection']
        out.append(f'| {a} | {res["arms"][a]["param"]:.4g} | {s["kept"]:,} | '
                   f'{s["kept_per_game"]:.1f} | {s["spearman_kept_vs_events"]:.2f} | '
                   f'{s["long_over_short_kept_ratio"]:.2f} | '
                   f'{s["weight_share_longest_quartile"]:.2f} | {s["median_gap_s"]:.2f} |')
    for e in evals:
        out += ['', f'## {e}: log loss (mean of seeds) and Δ vs A (seed-averaged '
                'predictions, 95% CI over games)', '',
                '| Arm | ' + ' | '.join(WEIGHTINGS) + ' | AUC (event) | ECE (game_time) |',
                '|---|' + '---|' * (len(WEIGHTINGS) + 2)]
        for a in arms:
            r = res['arms'][a]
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
            auc = r['mean'][e]['event']['auc']['mean']
            ece = r['mean'][e]['game_time']['ece']['mean']
            out.append(f'| {a} | ' + ' | '.join(cells) + f' | {auc:.4f} | {ece:.4f} |')
    out += ['', 'Bold deltas: 95% CI excludes 0. Negative = better than A.', '']
    return '\n'.join(out)


if __name__ == '__main__':
    main()

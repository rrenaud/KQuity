#!/usr/bin/env python3
"""EBM win-probability attributions for every state of a pooled state_seq cache, to bucket game situations.

For each state, the EBM (model_experiments/ebm/ebm_qf_12m, symmetrized) splits logit P(blue wins) into the 12
game-concept groups of ebm_model.GROUP_NAMES (each team's eggs, berries, warriors and workers; maidens, map,
snail, berries available; an interaction term is split half/half between its groups). The EBM inputs are the
cache's 52 base features as a sequence model sees them before event t: features60_lag.npy columns 0-51 (lagged
berries_avail, fixed feature) with column 49 replaced by events/snail_lag.npy (the snail feature at ts_t leaks
the next event's time; see build_events.py).

Writes <cache>/all/ebm_attr/ (outside git):
  groups.npy  (n, 13) float16  blue-perspective group contributions (GROUP_NAMES order), then their sum
  meta.json   model and its sha256, inputs, column names, the queen-perspective columns (QUEEN_COLS) and their
              bin edges (deciles over a sample of states, pooled over both sides), checks, timings, git commit

Queen perspective (queen_view): for the blue queen, own_* = blue_*, opp_* = gold_*, shared groups as stored; for
the gold queen, own_* = -gold_*, opp_* = -blue_*, shared groups negated. Positive always means "helps the queen's
team win". The EBM is symmetrized, so this equals evaluating the team-swapped state (checked on a sample).

usage: python state_seq/build_ebm_attr.py --cache state_seq/cache_scale/queens [--limit N]
"""
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import ebm_model as EM  # noqa: E402

TEAMS = ('eggs', 'berries', 'warriors', 'workers')
SHARED = ('maidens', 'map', 'snail', 'berries_available')
QUEEN_COLS = [f'own_{x}' for x in TEAMS] + [f'opp_{x}' for x in TEAMS] + list(SHARED) + ['total']
N_BINS = 10


def _perm(side):
    """Column indices into groups.npy and signs giving QUEEN_COLS for side 0 (blue) or 1 (gold)."""
    g = {n: i for i, n in enumerate(EM.GROUP_NAMES)}
    own, opp = ('blue', 'gold') if side == 0 else ('gold', 'blue')
    idx = [g[f'{own}_{x}'] for x in TEAMS] + [g[f'{opp}_{x}'] for x in TEAMS] + [g[x] for x in SHARED] + [len(g)]
    return np.array(idx), (1.0 if side == 0 else -1.0)


def queen_view(G, side):
    """(n, 13) blue-perspective groups.npy rows -> (n, 13) QUEEN_COLS for the queen of `side` (0 blue, 1 gold)."""
    idx, s = _perm(side)
    return s * np.asarray(G, np.float32)[:, idx]


def bin_index(V, edges):
    """(n, 13) queen-view values -> (n, 13) int8 bin ids, with meta.json's per-column edges."""
    return np.stack([np.searchsorted(np.asarray(e, np.float32), V[:, j], side='right')
                     for j, e in enumerate(edges)], 1).astype(np.int8)


def pacific():
    return datetime.datetime.now(datetime.timezone.utc).astimezone(
        __import__('zoneinfo').ZoneInfo('America/Los_Angeles')).isoformat(timespec='seconds')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', default=os.path.join(HERE, 'cache_scale', 'queens'))
    ap.add_argument('--model', default=os.path.join(os.path.dirname(HERE), 'model_experiments', 'ebm',
                                                    'ebm_qf_12m.ebm.pkl'))
    ap.add_argument('--chunk', type=int, default=1_000_000)
    ap.add_argument('--sample', type=int, default=2_000_000, help='states for the bin edges')
    ap.add_argument('--limit', type=int, default=0, help='smoke test: first N states, written to ebm_attr_limit<N>/')
    a = ap.parse_args(argv)
    t0, start = time.time(), pacific()

    d = os.path.join(a.cache, 'all')
    F = np.load(os.path.join(d, 'features60_lag.npy'), mmap_mode='r')
    snail = np.load(os.path.join(d, 'events', 'snail_lag.npy'), mmap_mode='r')
    n = len(F) if not a.limit else min(a.limit, len(F))
    assert len(snail) == len(F), (len(snail), len(F))
    out_dir = os.path.join(d, 'ebm_attr' if not a.limit else f'ebm_attr_limit{a.limit}')
    os.makedirs(out_dir, exist_ok=True)
    ebm = EM.load_ebm(a.model)  # symmetrized
    ng = len(EM.GROUP_NAMES)

    def inputs(lo, hi):
        X = np.array(F[lo:hi, :52], np.float32)
        X[:, 49] = snail[lo:hi]
        return X

    tmp = os.path.join(out_dir, 'groups.npy.tmp')
    out = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.float16, shape=(n, ng + 1))
    for lo in range(0, n, a.chunk):
        hi = min(n, lo + a.chunk)
        g = ebm.group_contributions(inputs(lo, hi))
        out[lo:hi, :ng] = g
        out[lo:hi, ng] = g.sum(1)
        print(f'{hi:,}/{n:,} states, {time.time() - t0:.0f}s', flush=True)
    out.flush()
    del out
    os.replace(tmp, os.path.join(out_dir, 'groups.npy'))
    G = np.load(os.path.join(out_dir, 'groups.npy'), mmap_mode='r')

    rng = np.random.default_rng(0)
    r = np.sort(rng.choice(n, min(n, 200_000), replace=False))
    X = np.array(F[r, :52], np.float32)
    X[:, 49] = snail[r]
    checks = {}
    # 1. groups sum to the EBM's logit (float16 storage error only)
    logit = ebm.decision_function(X)
    checks['sum_vs_logit_max_abs'] = float(np.abs(np.asarray(G[r, ng], np.float32) - logit).max())
    # 2. the gold queen's view equals the blue queen's view of the team-swapped state
    Gs = ebm.group_contributions(EM._swap(X))
    Gs = np.c_[Gs, Gs.sum(1)]
    checks['queen_view_vs_swap_max_abs'] = float(np.abs(queen_view(G[r], 1) - queen_view(Gs, 0)).max())
    # 3. EBM fit on these states (label: blue wins)
    y = np.load(os.path.join(d, 'labels.npy'), mmap_mode='r')[r].astype(np.float64)
    p = np.clip(1 / (1 + np.exp(-logit)), 1e-6, 1 - 1e-6)
    checks['ebm_log_loss_sample'] = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    assert checks['sum_vs_logit_max_abs'] < 0.05, checks
    assert checks['queen_view_vs_swap_max_abs'] < 0.05, checks

    s = np.sort(rng.choice(n, min(n, a.sample), replace=False))
    V = np.r_[queen_view(G[s], 0), queen_view(G[s], 1)]
    qs = np.linspace(0, 1, N_BINS + 1)[1:-1]
    edges = [np.unique(np.round(np.quantile(V[:, j], qs), 4)).tolist() for j in range(len(QUEEN_COLS))]

    sha = hashlib.sha256(open(a.model, 'rb').read()).hexdigest()
    commit = subprocess.run(['git', '-C', HERE, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    meta = dict(
        model=os.path.relpath(a.model, os.path.dirname(HERE)), model_sha256=sha, symmetrized=True,
        inputs='features60_lag.npy[:, :52] with column 49 = events/snail_lag.npy', states=n,
        columns=list(EM.GROUP_NAMES) + ['total'], perspective='blue (logit P(blue wins))', dtype='float16',
        queen_cols=QUEEN_COLS, bins=dict(kind=f'quantiles {qs.round(2).tolist()} of queen-view values, '
                                         f'{len(s):,} states x both sides', edges=edges),
        checks=checks, git_commit=commit, command=' '.join(sys.argv), start=start, end=pacific(),
        seconds=round(time.time() - t0, 1))
    json.dump(meta, open(os.path.join(out_dir, 'meta.json'), 'w'), indent=1)
    print(json.dumps(checks), f'\n{out_dir}: {n:,} states, {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Per-shard extraction: 69 quality features + win-prob-model leaf occupancy per game.

For each game, every materialized state is pushed through the win-probability model
(pred_leaf=True). The game is represented, for each of the model's trees, by the
fraction of the game spent in each leaf. Two weightings are stored:
  time  -- state i holds until state i+1 (dt weight), normalized per game
  event -- every state counts once, normalized per game
Also stores per-game win-prob trajectory summaries.

Output: leaf_game_rep/cache/<set>/<shard>.npz
"""
import glob
import os
import sys
from multiprocessing import Pool

import lightgbm as lgb
import numpy as np
import scipy.sparse as sp

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from fast_materialize import fast_materialize  # noqa: E402
from game_quality_classifier.game_quality_features import (  # noqa: E402
    compute_quality_features, FEATURE_COLUMNS)

MODEL = os.environ.get('LEAF_MODEL', os.path.join(REPO, 'current_preferred_model.mdl'))
CACHE = os.path.join(REPO, 'leaf_game_rep', 'cache')
SETS = {
    'unf_train': 'unfiltered_partitioned/gameevents_[0-9]0[01].csv.gz',
    'unf_eval': 'unfiltered_partitioned/gameevents_[0-9]0[23].csv.gz',
    'logged_in': 'logged_in_games/gameevents_0[0-3][0-9].csv.gz',
    'tournament': 'late_tournament_games/late_tournament_game_events.csv.gz',
    # fresh 2026 sets (build_fresh_tournament.py); the preferred model never saw post-2026-01-16 games
    'unf_fresh': 'unfiltered_partitioned/gameevents_1[01][0-9][23].csv.gz',
    'tourn2026': 'leaf_game_rep/cache/fresh/tourn2026.csv.gz',
}
_booster = None


def _model():
    global _booster
    if _booster is None:
        _booster = lgb.Booster(model_file=MODEL)
    return _booster


def leaf_offsets(b):
    d = b.dump_model()
    nl = np.array([t['num_leaves'] for t in d['tree_info']])
    return np.concatenate([[0], np.cumsum(nl)])


def drop_unknown_map_games(path, set_name):
    """The Python event parser only knows day/night/dusk/twilight; drop other maps (e.g. bonus maps)."""
    import csv, gzip
    from constants import Map
    known = {m.value for m in Map}
    with gzip.open(path, 'rt') as f:
        rows = list(csv.reader(f))
    bad = {r[-1] for r in rows[1:] if r[2] == 'mapstart' and r[3].strip('{}').split(',')[0] not in known}
    if not bad:
        return path
    tmp = os.path.join(CACHE, 'tmp', set_name + '_' + os.path.basename(path))
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    with gzip.open(tmp, 'wt', newline='') as f:
        w = csv.writer(f)
        w.writerow(rows[0])
        w.writerows(r for r in rows[1:] if r[-1] not in bad)
    print(f'{path}: dropped {len(bad)} games on unknown maps', flush=True)
    return tmp


def process(args):
    set_name, path = args
    out = os.path.join(CACHE, set_name, os.path.basename(path).replace('.csv.gz', '.npz'))
    if os.path.exists(out):
        return out
    path = drop_unknown_map_games(path, set_name)
    qf = compute_quality_features(path)
    states, labels, gids, ts = fast_materialize(path)
    b = _model()
    offs = leaf_offsets(b)
    leaves = b.predict(states, pred_leaf=True).astype(np.int64)  # (n, T)
    raw = b.predict(states, raw_score=True)
    n_trees = leaves.shape[1]
    cols = leaves + offs[:-1][None, :]

    # games are contiguous in fast_materialize output
    starts = np.flatnonzero(np.r_[True, gids[1:] != gids[:-1]])
    ends = np.r_[starts[1:], len(gids)]
    game_ids = gids[starts]
    qf = qf.set_index('game_id')
    keep = np.isin(game_ids, qf.index.values)

    rows_t, rows_e, cols_all, w_t, w_e = [], [], [], [], []
    traj = []
    out_gids, out_labels = [], []
    r = 0
    for gi, (s, e) in enumerate(zip(starts, ends)):
        if not keep[gi]:
            continue
        t = ts[s:e].astype(np.float64)
        dur = max(float(qf.loc[game_ids[gi], 'duration']) if 'duration' in qf.columns else t[-1], t[-1])
        dt = np.diff(np.r_[t, dur])
        dt = np.maximum(dt, 0)
        if dt.sum() <= 0:
            dt = np.ones_like(dt)
        wt = dt / dt.sum()
        we = np.full(e - s, 1.0 / (e - s))
        c = cols[s:e]  # (m, T)
        # accumulate per (leaf col) -> sum weight
        flat = c.ravel()
        uq, inv = np.unique(flat, return_inverse=True)
        st = np.bincount(inv, weights=np.repeat(wt, n_trees))
        se = np.bincount(inv, weights=np.repeat(we, n_trees))
        cols_all.append(uq); w_t.append(st); w_e.append(se)
        rows_t.append(np.full(len(uq), r))
        p = 1 / (1 + np.exp(-raw[s:e]))
        sgn = np.sign(p - 0.5)
        lead_changes = int(np.sum(sgn[1:] * sgn[:-1] < 0))
        traj.append([
            np.sum(wt * np.abs(raw[s:e])),          # time-wtd |logit|
            np.sum(wt * np.abs(p - 0.5)),          # time-wtd decisiveness
            np.sum(wt * (np.minimum(p, 1 - p))),    # time-wtd uncertainty
            lead_changes,
            lead_changes / max(dur, 1.0),
            np.std(p),
            np.max(np.abs(np.diff(p))) if e - s > 1 else 0.0,
            np.sum(np.abs(np.diff(p))),            # total variation
            np.sum(wt * (p > 0.5)),               # time-frac blue favored (label 1 = blue wins)
            float(np.mean(np.abs(p - 0.5) < 0.15)),
            e - s,
        ])
        out_gids.append(game_ids[gi]); out_labels.append(labels[s])
        r += 1
    rows = np.concatenate(rows_t); cc = np.concatenate(cols_all)
    shape = (r, int(offs[-1]))
    Lt = sp.csr_matrix((np.concatenate(w_t), (rows, cc)), shape=shape, dtype=np.float32)
    Le = sp.csr_matrix((np.concatenate(w_e), (rows, cc)), shape=shape, dtype=np.float32)
    out_gids = np.array(out_gids)
    Q = qf.loc[out_gids, FEATURE_COLUMNS].values.astype(np.float32)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, game_ids=out_gids, labels=np.array(out_labels), Q=Q,
                        traj=np.array(traj, dtype=np.float32),
                        Lt_data=Lt.data, Lt_indices=Lt.indices, Lt_indptr=Lt.indptr,
                        Le_data=Le.data, Le_indices=Le.indices, Le_indptr=Le.indptr,
                        shape=np.array(shape))
    return out


if __name__ == '__main__':
    os.chdir(REPO)
    jobs = []
    for name, pat in SETS.items():
        files = sorted(glob.glob(pat))
        if name == 'tournament':
            files = [os.path.join(REPO, '..', 'KQ_hivemind_data', pat)]
        jobs += [(name, f) for f in files]
    print(len(jobs), 'shards')
    with Pool(4) as pool:
        for i, o in enumerate(pool.imap_unordered(process, jobs)):
            print(i, o, flush=True)

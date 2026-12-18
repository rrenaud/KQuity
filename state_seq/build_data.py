#!/usr/bin/env python3
"""Phase 0: per-state arrays for the state-sequence experiments.

Splits (holdout games are excluded from train and val, and this is asserted):
  train      the top --train-games games of quality_filtered/encoded/all_games.kqg (file order is quality
             score descending). Symmetry augmentation is virtual: the swapped copy of every state is
             symmetry.swap_teams of the stored features (done on the fly by the trainers), and the
             teacher outputs for the swapped copy are recomputed and stored as *_swap arrays.
  val        the next --val-games games, not augmented.
  tourn_old  late_tournament_games/encoded/all_games.kqg (693 games).
  tourn2026  leaf_game_rep/cache/fresh/tourn2026.csv.gz through fast_materialize, after
             leaf_game_rep/extract.drop_unknown_map_games: the 1,231-game protocol of leaf_game_rep. The CSV is
             rebuilt with leaf_game_rep/build_fresh_tournament.py when missing (needs unfiltered_partitioned/).
             Only if that is impossible does it fall back to the codec file
             late_tournament_games_2026/encoded/wide_gt7teams_last10.kqg, which is NOT the same set: the CSV
             parser fails 8 games the codec keeps, 1 game is CSV-only, and 28 states differ on shared games.
             meta.json records the source used.

Codec splits also drop games with an all-zero map one-hot (unknown maps), mirroring drop_unknown_map_games.

Per split, in state_seq/cache/<split>/ (all .npy, open with np.load(mmap_mode='r')):
  game_offsets (G+1,) int64   CSR offsets: game i's states are [game_offsets[i], game_offsets[i+1])
  features     (n, 52) float32
  labels       (n,) int8      1 = blue wins (the teacher's target)
  game_ids     (n,) int64
  timestamps   (n,) float32   seconds since game start
  teacher_logit (n,) float32  raw score of current_preferred_model.mdl
  leaves       (n, 100) uint8 leaf index per tree
  contrib      (n, 100) float16  leaf value per tree (sum = teacher_logit)
  train only:  teacher_logit_swap, leaves_swap, contrib_swap (teacher on swap_teams(features))
  with --oof:  teacher_logit_oof, contrib_oof (+ *_oof_swap on train); see teacher.py

usage: python state_seq/build_data.py [--max-games 5000] [--oof]
  --max-games N caps train at N games and val at N // 20 (a quick end-to-end run).
"""
import argparse
import json
import os
import shutil
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
import packed_games  # noqa: E402
from event_codec import materialize_entries  # noqa: E402

CACHE = os.path.join(HERE, 'cache')
N_FEATURES = 52
MAP_COLS = slice(45, 49)
EVAL_SPLITS = ('tourn2026', 'tourn_old')
SPLITS = ('train', 'val') + EVAL_SPLITS
BASE_ARRAYS = ('game_offsets', 'features', 'labels', 'game_ids', 'timestamps')


def data_path(rel):
    """A data file, from the repo checkout (symlinked data dirs) or the sibling KQ_hivemind_data clone."""
    for root in (REPO, os.path.join(REPO, '..', 'KQ_hivemind_data')):
        p = os.path.join(root, rel)
        if os.path.exists(p) or os.path.exists(os.path.splitext(p)[0] + '.bin'):
            return p
    raise FileNotFoundError(rel)


QF = 'quality_filtered/encoded/all_games.kqg'
TOURN_OLD = 'late_tournament_games/encoded/all_games.kqg'
TOURN_2026 = 'late_tournament_games_2026/encoded/wide_gt7teams_last10.kqg'
TOURN_2026_CSV = os.path.join(REPO, 'leaf_game_rep', 'cache', 'fresh', 'tourn2026.csv.gz')
HOLDOUT_ID_FILES = ('late_tournament_games/late_tournament_game_events_game_ids.txt',
                    'late_tournament_games_2026/wide_gt7teams_last10_game_ids.txt',
                    'late_tournament_games_2026/all_games_game_ids.txt')


def holdout_ids():
    """Every holdout game ID: both late-tournament sets, from the ID lists and the encoded files."""
    ids = [packed_games.read_game_ids(data_path(TOURN_OLD)), packed_games.read_game_ids(data_path(TOURN_2026))]
    for rel in HOLDOUT_ID_FILES:
        try:
            p = data_path(rel)
        except FileNotFoundError:
            continue
        ids.append(np.array([int(x) for x in open(p) if x.strip()], dtype=np.int64))
    return np.unique(np.concatenate(ids))


def select_train_val(n_train, n_val, hold):
    """Game IDs of train and val: QF file order (quality descending) minus holdouts."""
    ids = packed_games.read_game_ids(data_path(QF))
    keep = ids[~np.isin(ids, hold)]
    print(f'QF: {len(ids)} games, {len(ids) - len(keep)} holdout games excluded', flush=True)
    if n_train + n_val > len(keep):
        raise ValueError(f'asked for {n_train}+{n_val} games, QF has {len(keep)} after exclusion')
    return keep[:n_train], keep[n_train:n_train + n_val]


def _materialize_chunk(args):
    path, wanted, tmp = args
    wanted = set(int(x) for x in wanted)
    entries = [(g, e) for g, e in packed_games.read_packed_games(path) if g in wanted]
    X, y, g, ts = materialize_entries(entries, drop_state_probability=0.0)
    np.savez(tmp, X=X, y=y, g=g, ts=ts)
    return tmp


def materialize_games(path, game_ids, workers, tmpdir):
    """All states of the given games (in file order), materialized in parallel chunks."""
    os.makedirs(tmpdir, exist_ok=True)
    chunks = np.array_split(np.asarray(game_ids), max(1, min(len(game_ids) // 2000, 4 * workers)))
    jobs = [(path, c, os.path.join(tmpdir, f'{i:05d}.npz')) for i, c in enumerate(chunks) if len(c)]
    if workers > 1 and len(jobs) > 1:
        with Pool(workers) as pool:
            files = pool.map(_materialize_chunk, jobs)
    else:
        files = [_materialize_chunk(j) for j in jobs]
    n = [len(np.load(f)['y']) for f in files]
    X = np.empty((sum(n), N_FEATURES), np.float32); y = np.empty(sum(n), np.int8)
    g = np.empty(sum(n), np.int64); ts = np.empty(sum(n), np.float32)
    s = 0
    for f, k in zip(files, n):  # one chunk in memory at a time
        z = np.load(f)
        X[s:s + k], y[s:s + k], g[s:s + k], ts[s:s + k] = z['X'], z['y'], z['g'], z['ts']
        s += k
    shutil.rmtree(tmpdir)
    return X, y, g, ts


def offsets_of(g):
    """CSR game offsets of a per-state game-ID array whose games are contiguous."""
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    off = np.r_[starts, len(g)].astype(np.int64)
    if len(starts) != len(np.unique(g)):
        raise AssertionError('games are not contiguous')
    return off


def tourn2026_from_csv():
    """(X, y, g, ts) of the leaf_game_rep tourn2026 protocol, or None if the CSV can't be had."""
    if not os.path.exists(TOURN_2026_CSV):
        if not os.path.isdir(os.path.join(REPO, 'unfiltered_partitioned')):
            return None
        import subprocess
        os.makedirs(os.path.dirname(TOURN_2026_CSV), exist_ok=True)
        subprocess.run([sys.executable, os.path.join(REPO, 'leaf_game_rep', 'build_fresh_tournament.py')],
                       cwd=REPO, check=True)
    sys.path.insert(0, os.path.join(REPO, 'leaf_game_rep'))
    from extract import drop_unknown_map_games
    from fast_materialize import fast_materialize
    X, y, g, ts = fast_materialize(drop_unknown_map_games(TOURN_2026_CSV, 'state_seq_tourn2026'))
    return X, y, g, ts


def drop_unknown_maps(X, y, g, ts):
    off = offsets_of(g)
    known = X[off[:-1], MAP_COLS].sum(1) > 0
    n_bad = int((~known).sum())
    if n_bad:
        keep = np.repeat(known, np.diff(off))
        X, y, g, ts = X[keep], y[keep], g[keep], ts[keep]
    return X, y, g, ts, n_bad


def save_split(name, X, y, g, ts, extra=None, out=CACHE):
    d = os.path.join(out, name)
    shutil.rmtree(d, ignore_errors=True)  # derived (svd32, emb32) and OOF arrays of an old build are stale
    os.makedirs(d)
    arrays = dict(game_offsets=offsets_of(g), features=X.astype(np.float32), labels=y.astype(np.int8),
                  game_ids=g.astype(np.int64), timestamps=ts.astype(np.float32), **(extra or {}))
    for k, v in arrays.items():
        np.save(os.path.join(d, k + '.npy'), v)


def load_split(name, arrays=None, mmap=True, out=CACHE):
    """Dict of a split's arrays (memmapped by default). arrays=None loads every array present."""
    d = os.path.join(out, name)
    if not os.path.isdir(d):
        raise FileNotFoundError(f'{d}: run state_seq/build_data.py first')
    names = arrays or sorted(f[:-4] for f in os.listdir(d) if f.endswith('.npy'))
    return {k: np.load(os.path.join(d, k + '.npy'), mmap_mode='r' if mmap else None) for k in names}


def stats(name, g, off):
    L = np.diff(off)
    return dict(split=name, games=int(len(L)), states=int(len(g)), states_per_game_mean=float(L.mean()),
                states_per_game_p50=float(np.percentile(L, 50)), states_per_game_p99=float(np.percentile(L, 99)),
                states_per_game_max=int(L.max()))


def main(argv=None):
    import teacher as T
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--train-games', type=int, default=200_000)
    ap.add_argument('--val-games', type=int, default=10_000)
    ap.add_argument('--max-games', type=int, help='quick run: train = N games, val = N // 20')
    ap.add_argument('--splits', default=','.join(SPLITS))
    ap.add_argument('--workers', type=int, default=min(os.cpu_count() or 1, 32))
    ap.add_argument('--threads', type=int, default=min(os.cpu_count() or 1, 16), help='LightGBM threads')
    ap.add_argument('--oof', action='store_true', help='also build the cross-fitted (out-of-fold) teacher')
    ap.add_argument('--out', default=CACHE)
    a = ap.parse_args(argv)
    if a.max_games:
        a.train_games, a.val_games = a.max_games, max(a.max_games // 20, 100)
    print('decoder backend:', packed_games.decoder_backend(), flush=True)
    hold = holdout_ids()
    train_ids, val_ids = select_train_val(a.train_games, a.val_games, hold)
    assert not np.isin(train_ids, hold).any() and not np.isin(val_ids, hold).any()
    sources = {'train': (QF, train_ids), 'val': (QF, val_ids), 'tourn_old': (TOURN_OLD, None),
               'tourn2026': (TOURN_2026, None)}
    booster = T.load_teacher()
    meta = {'args': vars(a), 'splits': {}}
    meta_path = os.path.join(a.out, 'meta.json')
    if os.path.exists(meta_path):
        meta['splits'] = json.load(open(meta_path)).get('splits', {})
    for name in a.splits.split(','):
        t0 = time.time()
        rel, ids = sources[name]
        csv_set = tourn2026_from_csv() if name == 'tourn2026' else None
        if csv_set is not None:
            X, y, g, ts = csv_set
            src, n_bad = os.path.relpath(TOURN_2026_CSV, REPO), 0
        else:
            if name == 'tourn2026':
                print('WARNING: tourn2026 CSV unavailable; using the codec file (8 more games, see docstring)')
            path = data_path(rel)
            if ids is None:
                ids = packed_games.read_game_ids(path)
            X, y, g, ts = materialize_games(path, ids, a.workers, os.path.join(a.out, 'tmp_' + name))
            X, y, g, ts, n_bad = drop_unknown_maps(X, y, g, ts)
            src = rel
        if name in ('train', 'val'):
            assert not np.isin(g, hold).any(), f'holdout games leaked into {name}'
        save_split(name, X, y, g, ts, T.teacher_arrays(booster, X, a.threads), a.out)
        if name == 'train':  # teacher on the swapped states, saved separately to bound peak memory
            from symmetry import swap_teams
            Xs, _ = swap_teams(X, y)
            for k, v in T.teacher_arrays(booster, Xs, a.threads).items():
                np.save(os.path.join(a.out, name, k + '_swap.npy'), v)
            del Xs
        s = stats(name, g, offsets_of(g)); s['unknown_map_games_dropped'] = n_bad; s['source'] = src
        s['seconds'] = round(time.time() - t0, 1)
        meta['splits'][name] = s
        print(json.dumps(s), flush=True)
        json.dump(meta, open(meta_path, 'w'), indent=1)
    if a.oof:
        T.build_oof(a.out, a.threads)


if __name__ == '__main__':
    sys.path.insert(0, HERE)
    main()

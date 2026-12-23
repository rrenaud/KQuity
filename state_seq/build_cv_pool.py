#!/usr/bin/env python3
"""One pool of games for 5-fold cross-validation on game id (fold = game_id % 5, as models/catboost_nl90_cv).

Concatenates the train, val, tourn_old and tourn2026 splits of a state_seq cache into <out>/all/, with only the
arrays the WP GRU and its sequence auxiliaries need:

  features, labels, timestamps, game_ids, game_offsets   per state, as in the source splits
  nl90_logit_oof  CatBoost-60 held-out logit (build_nl90_base.py), when every source split has it: a reference
  source        int8 per game: index into meta['sources'] (train, val, tourn_old, tourn2026)
  events/       build_events.py sidecar (lagged clock, snail_lag, next-event class)
  intents/      build_intents.py sidecar (per-player next action, how the game ends)

Tournament games are ordinary pool games here, not a held-out set. tourn2026 has no sidecars in the source cache
(28 games disagree by one state between its CSV-built cache and the codec), so its events and intents are walked
here and the disagreeing games are dropped, as build_events.py does for whole splits; the count is in meta.json.

usage: python state_seq/build_cv_pool.py --cache state_seq/cache_scale/n200000 --out state_seq/cache_scale/cv_n200000
       [--max-games 300]   (smoke: the first 300 games of each source)
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from build_data import load_split  # noqa: E402

SOURCES = ('train', 'val', 'tourn_old', 'tourn2026')
STATE_ARRAYS = ('features', 'labels', 'timestamps', 'game_ids')
EV_ARRAYS = ('ev_op', 'ev_team', 'ev_sub', 'ev_dt', 'ev_ts_prev', 'ev_dt_lag', 'snail_lag')
INT_ARRAYS = ('int_next', 'int_win', 'int_end')


def load_source(cache, name, workers, extra=()):
    """(state arrays, events, intents, game offsets, dropped game ids) of one split, sidecars built if missing."""
    d = load_split(name, list(STATE_ARRAYS) + list(extra) + ['game_offsets'], out=cache)
    off = np.asarray(d['game_offsets'])
    st = {k: d[k] for k in STATE_ARRAYS + tuple(extra)}  # memmapped: rows are gathered per game below
    evd, ind = os.path.join(cache, name, 'events'), os.path.join(cache, name, 'intents')
    bad = set()
    if os.path.isdir(evd):
        ev = {k: np.load(os.path.join(evd, k + '.npy'), mmap_mode='r') for k in EV_ARRAYS}
    else:
        import build_events as BE
        ev, b = BE.build_split(cache, name, workers)
        bad |= {x['game'] for x in b}
    if os.path.isdir(ind):
        it = {k: np.load(os.path.join(ind, k + '.npy'), mmap_mode='r') for k in INT_ARRAYS}
    else:
        import build_intents as BI
        it, b = BI.build_split(cache, name, workers)
        bad |= set(b)
    return st, ev, it, off, sorted(bad)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=min(os.cpu_count() or 1, 16))
    ap.add_argument('--max-games', type=int, default=0, help='smoke test: keep the first N games of each source')
    a = ap.parse_args(argv)
    t0 = time.time()
    extra = ('nl90_logit_oof',) if all(os.path.exists(os.path.join(a.cache, s, 'nl90_logit_oof.npy')) for s in SOURCES) else ()
    STATE = STATE_ARRAYS + extra
    parts, meta = [], dict(source_cache=a.cache, sources=SOURCES, folds='game_id % 5', splits={}, arrays=STATE)
    for si, name in enumerate(SOURCES):
        st, ev, it, off, bad = load_source(a.cache, name, a.workers, extra)
        gid = np.asarray(st['game_ids'])[off[:-1]]
        keep = ~np.isin(gid, bad)
        if a.max_games:
            keep &= np.arange(len(keep)) < a.max_games
        if keep.all():
            rows = slice(0, int(off[-1]))
        else:
            rows = np.concatenate([np.arange(off[i], off[i + 1]) for i in np.flatnonzero(keep)])
        L = np.diff(off)[keep]
        parts.append(dict(st={k: np.asarray(v[rows]) for k, v in st.items()}, ev={k: np.asarray(v[rows]) for k, v in ev.items()},
                          it={k: np.asarray(v[rows]) for k, v in it.items()}, L=L, src=np.full(len(L), si, np.int8)))
        meta['splits'][name] = dict(games=int(keep.sum()), states=int(L.sum()), dropped_games=len(bad),
                                    dropped_examples=bad[:5])
        print(f'{name}: {keep.sum()} games, {L.sum()} states, dropped {len(bad)}', flush=True)
    out = os.path.join(a.out, 'all')
    os.makedirs(os.path.join(out, 'events'), exist_ok=True)
    os.makedirs(os.path.join(out, 'intents'), exist_ok=True)
    for k in STATE:
        np.save(os.path.join(out, k + '.npy'), np.concatenate([p['st'][k] for p in parts]))
    for k in EV_ARRAYS:
        np.save(os.path.join(out, 'events', k + '.npy'), np.concatenate([p['ev'][k] for p in parts]))
    for k in INT_ARRAYS:
        np.save(os.path.join(out, 'intents', k + '.npy'), np.concatenate([p['it'][k] for p in parts]))
    L = np.concatenate([p['L'] for p in parts])
    np.save(os.path.join(out, 'game_offsets.npy'), np.r_[0, np.cumsum(L)].astype(np.int64))
    np.save(os.path.join(out, 'source.npy'), np.concatenate([p['src'] for p in parts]))
    gid = np.load(os.path.join(out, 'game_ids.npy'))[np.r_[0, np.cumsum(L)[:-1]]]
    assert len(np.unique(gid)) == len(gid), 'a game is in two source splits'
    meta.update(games=int(len(L)), states=int(L.sum()), fold_games=np.bincount(gid % 5, minlength=5).tolist(),
                seconds=round(time.time() - t0, 1))
    json.dump(meta, open(os.path.join(a.out, 'meta.json'), 'w'), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == '__main__':
    main()

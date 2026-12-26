#!/usr/bin/env python3
"""A state_seq cache of every game with a known queen, for per-player style models (player_style.py).

Queens. Per game and side, the queen's HiveMind user id, from:
  login   a HiveMind login on the queen seat (unfiltered_partitioned/usergame.csv, position 1 gold, 2 blue)
  corpus  KQTrueSkill's rating corpus (data/corpus/games.csv.gz: tournament lineups, inferred queens), used
          where the seat has no login
Both are mapped through KQTrueSkill's data/account_merges.csv (a person's alias account -> main account).
Games: those of quality_filtered and logged_in_games (.kqg, KQ_hivemind_data) with at least one known queen
and a known map. Tournament games are ordinary games here.

Features come from the pre-berries_avail-fix code (--prefix-code, a checkout of aef47f9): every state_seq cache
and the GRUs trained on them use the old feature 51, and the old code reproduces those caches exactly. Events
and intents (build_events.py, build_intents.py) are walked with the current code and checked against the cache
timestamps; games that disagree are dropped.

Writes <out>/all/ like build_cv_pool.py (features, labels, timestamps, game_ids, game_offsets, source,
events/, intents/) plus per game:
  queen_blue, queen_gold   int64 user id (-1 unknown)
  queen_how                int8 (n_games, 2) [blue, gold]: 0 unknown, 1 login, 2 corpus
and <out>/queens.csv (user id, name, games by side and source).

usage: python state_seq/build_queen_cache.py --out state_seq/cache_scale/queens [--max-games 2000]
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
HM = '/home/rrenaud/KQ_hivemind_data'
SOURCES = {'qf': f'{HM}/quality_filtered/encoded/all_games.kqg', 'li': f'{HM}/logged_in_games/encoded/all_games.kqg'}
KQTS = '/home/rrenaud/KQTrueSkill'
PREFIX = '/home/rrenaud/.t3/worktrees/KQuity/prefix-aef47f9'
MAP_COLS = slice(45, 49)


def merges(kqts):
    import pandas as pd
    m = pd.read_csv(os.path.join(kqts, 'data', 'account_merges.csv'))
    return dict(zip(m.alias_user_id.astype(int), m.user_id.astype(int)))


def queen_labels(kqts):
    """{game_id: (blue, gold, how_blue, how_gold)} and {user_id: name}."""
    import pandas as pd
    mg = merges(kqts)
    ug = pd.read_csv(os.path.join(REPO, 'unfiltered_partitioned', 'usergame.csv'))
    ug = ug[ug.position_id.isin([1, 2])].drop_duplicates(['game_id', 'position_id'], keep='last')
    ug['uid'] = ug.user_id.astype(int).map(lambda u: mg.get(u, u))
    names = dict(zip(ug.uid, ug.name))
    lab = {}
    for g, pos, u in zip(ug.game_id.astype(int), ug.position_id, ug.uid):
        r = lab.setdefault(g, [-1, -1, 0, 0])
        side = 0 if pos == 2 else 1  # position 2 = blue queen, 1 = gold queen
        r[side], r[2 + side] = u, 1
    c = pd.read_csv(os.path.join(kqts, 'data', 'corpus', 'games.csv.gz'), low_memory=False)
    c = c[c.id > 0]
    disagree = 0
    for g, b, gq in zip(c.id.astype(int), c.blue_queen, c.gold_queen):
        r = lab.setdefault(g, [-1, -1, 0, 0])
        for side, u in ((0, b), (1, gq)):
            if not (u == u) or int(u) <= 0:
                continue
            u = mg.get(int(u), int(u))
            if r[2 + side] == 0:
                r[side], r[2 + side] = u, 2
            elif r[side] != u:
                disagree += 1
    return lab, names, disagree


def materialize_prefix(path, ids, workers, out_npz):
    """Run the pre-fix materializer in a subprocess (its modules shadow the current ones)."""
    with tempfile.NamedTemporaryFile(suffix='.npy', delete=False) as f:
        np.save(f, np.asarray(ids, np.int64))
    subprocess.run([sys.executable, '-u', os.path.abspath(__file__), '--_materialize', path, f.name, out_npz,
                    '--workers', str(workers), '--prefix-code', PREFIX_CODE], check=True)
    os.remove(f.name)


def _mat_chunk(args):
    path, wanted = args
    import packed_games
    from event_codec import materialize_entries
    wanted = set(int(x) for x in wanted)
    X, y, g, ts = materialize_entries([(gg, e) for gg, e in packed_games.read_packed_games(path) if gg in wanted],
                                      drop_state_probability=0.0)
    return np.asarray(X, np.float32), np.asarray(y, np.int8), np.asarray(g, np.int64), np.asarray(ts, np.float32)


def _materialize_main(path, ids_file, out_npz, workers):
    from multiprocessing import Pool
    ids = np.load(ids_file)
    chunks = [c for c in np.array_split(ids, max(1, min(len(ids) // 1000, 8 * workers))) if len(c)]
    with Pool(workers) as pool:
        parts = pool.map(_mat_chunk, [(path, c) for c in chunks])
    X, y, g, ts = (np.concatenate([p[i] for p in parts]) for i in range(4))
    np.savez(out_npz, X=X, y=y, g=g, ts=ts)


def offsets_of(g):
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    assert len(starts) == len(np.unique(g)), 'games not contiguous'
    return np.r_[starts, len(g)].astype(np.int64)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out')
    ap.add_argument('--kqtrueskill', default=KQTS)
    ap.add_argument('--prefix-code', default=PREFIX)
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--max-games', type=int, default=0, help='smoke test: first N games per source')
    ap.add_argument('--_materialize', nargs=3, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    global PREFIX_CODE
    PREFIX_CODE = a.prefix_code
    if a._materialize:
        sys.path.insert(0, a.prefix_code)
        _materialize_main(*a._materialize, a.workers)
        return
    sys.path.insert(0, REPO); sys.path.insert(0, HERE)
    import packed_games
    import build_events as BE
    import build_intents as BI
    from build_cv_pool import EV_ARRAYS, INT_ARRAYS
    from build_data import save_split
    t0 = time.time()
    lab, names, disagree = queen_labels(a.kqtrueskill)
    print(f'queen labels: {len(lab)} games, {disagree} corpus queens disagree with a login (login kept), '
          f'{time.time() - t0:.0f}s', flush=True)
    meta = dict(sources=SOURCES, kqtrueskill=a.kqtrueskill, prefix_code=a.prefix_code, corpus_login_disagree=disagree,
                splits={})
    seen = set()
    parts = []
    for si, (name, path) in enumerate(SOURCES.items()):
        ids = packed_games.read_game_ids(path)
        ids = np.array([g for g in ids if int(g) in lab and int(g) not in seen], np.int64)
        if a.max_games:
            ids = ids[:a.max_games]
        seen |= set(ids.tolist())
        tmp = os.path.join(a.out, f'tmp_{name}.npz')
        os.makedirs(a.out, exist_ok=True)
        materialize_prefix(path, ids, a.workers, tmp)
        z = np.load(tmp)
        X, y, g, ts = z['X'], z['y'], z['g'], z['ts']
        off = offsets_of(g)
        known = X[off[:-1], MAP_COLS].sum(1) > 0
        keep = np.repeat(known, np.diff(off))
        X, y, g, ts = X[keep], y[keep], g[keep], ts[keep]
        split = f'src_{name}'
        save_split(split, X, y, g, ts, out=a.out)
        BE.SOURCES[split] = path
        ev, bad_e = BE.build_split(a.out, split, a.workers)
        it, bad_i = BI.build_split(a.out, split, a.workers)
        off = offsets_of(g)
        gid = g[off[:-1]]
        bad = set(x['game'] for x in bad_e) | set(bad_i)
        ok = ~np.isin(gid, list(bad))
        rows = np.repeat(ok, np.diff(off))
        q = np.array([lab[int(x)] for x in gid[ok]], np.int64)
        parts.append(dict(st=dict(features=X[rows], labels=y[rows], timestamps=ts[rows], game_ids=g[rows]),
                          ev={k: v[rows] for k, v in ev.items()}, it={k: v[rows] for k, v in it.items()},
                          L=np.diff(off)[ok], src=np.full(int(ok.sum()), si, np.int8), q=q))
        meta['splits'][name] = dict(games_with_queen=int(len(ids)), unknown_map=int((~known).sum()),
                                    walk_disagree=len(bad), games=int(ok.sum()), states=int(rows.sum()))
        print(name, meta['splits'][name], f'{time.time() - t0:.0f}s', flush=True)
        os.remove(tmp)
        import shutil
        shutil.rmtree(os.path.join(a.out, split))
    out = os.path.join(a.out, 'all')
    for sub in ('events', 'intents'):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    for k in ('features', 'labels', 'timestamps', 'game_ids'):
        np.save(os.path.join(out, k + '.npy'), np.concatenate([p['st'][k] for p in parts]))
    for k in EV_ARRAYS:
        np.save(os.path.join(out, 'events', k + '.npy'), np.concatenate([p['ev'][k] for p in parts]))
    for k in INT_ARRAYS:
        np.save(os.path.join(out, 'intents', k + '.npy'), np.concatenate([p['it'][k] for p in parts]))
    L = np.concatenate([p['L'] for p in parts])
    np.save(os.path.join(out, 'game_offsets.npy'), np.r_[0, np.cumsum(L)].astype(np.int64))
    np.save(os.path.join(out, 'source.npy'), np.concatenate([p['src'] for p in parts]))
    q = np.concatenate([p['q'] for p in parts])
    np.save(os.path.join(out, 'queen_blue.npy'), q[:, 0]); np.save(os.path.join(out, 'queen_gold.npy'), q[:, 1])
    np.save(os.path.join(out, 'queen_how.npy'), q[:, 2:].astype(np.int8))
    import pandas as pd
    rows = []
    for side, col in ((0, 'blue'), (1, 'gold')):
        for how, hn in ((1, 'login'), (2, 'corpus')):
            m = q[:, 2 + side] == how
            rows.append(pd.DataFrame({'user_id': q[m, side], 'col': f'{col}_{hn}'}))
    t = pd.concat(rows).groupby(['user_id', 'col']).size().unstack(fill_value=0)
    t['games'] = t.sum(1)
    t.insert(0, 'name', [names.get(int(u), '') for u in t.index])
    t.sort_values('games', ascending=False).to_csv(os.path.join(a.out, 'queens.csv'))
    meta.update(games=int(len(L)), states=int(L.sum()), queens=int(len(t)), queens_ge50=int((t.games >= 50).sum()),
                sides_known=int((q[:, 2:] > 0).sum()), sources_order=list(SOURCES), seconds=round(time.time() - t0))
    json.dump(meta, open(os.path.join(a.out, 'meta.json'), 'w'), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == '__main__':
    main()

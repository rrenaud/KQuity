#!/usr/bin/env python3
"""Per-game skill and scene context for the queen cache (queen_style.py --context), so queen embeddings need not
re-learn how strong a queen is or where she plays.

Skill: KQTrueSkill's production Weng-Lin ratings (results/player_history.json: each player's rating per role after
each day they played rated games, days in Pacific time). A game on Pacific day D uses each player's rating from the last day before D, so no
game's own result leaks in. Per team: queen mu and a known flag (queen role rating), and the mean drone mu over
drones with a drone rating, with the share of the 4 drone seats that had one. Seats: HiveMind logins
(unfiltered_partitioned/usergame.csv; 1/2 gold/blue queen, odd gold, even blue) after account merges; tournament
games also take KQTrueSkill corpus lineups where a seat has no login. The queen is the cache's queen label.

Scene: the cabinet's scene (KQTrueSkill results/cabinets.json), else the cabinet itself; scenes with under
--min-games cache games share index 0.

Writes <cache>/all/context.npy (n_games, 8) float32, blue then gold:
  [bq_mu, bq_known, bd_mu, bd_share, gq_mu, gq_known, gd_mu, gd_share]
<cache>/all/scene.npy (n_games,) int64 and <cache>/scenes.json.
Time: <cache>/all/era.npy (n_games,) float32, years since ERA0 (a smooth trend, so metas can drift), and
<cache>/all/version_group.npy (n_games,) int64, the game version group (VERSION_GROUPS) from the packed-games header.

usage: python state_seq/build_queen_context.py [--cache state_seq/cache_scale/queens]
"""
import argparse
import bisect
import collections
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO); sys.path.insert(0, HERE)
from build_queen_cache import merges  # noqa: E402

ERA0 = '2022-09-01'
VERSION_GROUPS = ('unknown', '17.x', '19.x', '20.0-20.10', '20.11+', '21.x')  # Dusk berries changed at 20.11


def version_group(v):
    """game_versions.json version string -> index into VERSION_GROUPS."""
    if not v:
        return 0
    major, minor = (int(x) for x in v.split('.')[:2])
    return {17: 1, 19: 2, 21: 5}.get(major, 4 if major == 20 and minor >= 11 else 3 if major == 20 else 0)


def version_groups(cache, gid):
    """Per game of all/: the game version group, from the packed-games header (game_version.unpack_header)."""
    import packed_games
    import game_version as GV
    names = json.load(open(os.path.join(REPO, 'game_versions.json')))['versions']
    meta = json.load(open(os.path.join(cache, 'meta.json')))
    want, ver = set(gid.tolist()), {}
    for name in meta['sources_order']:
        for g, e in packed_games.read_packed_games(meta['sources'][name]):
            if g in want and g not in ver:
                i = GV.unpack_header(e[0])[2]
                ver[g] = version_group(names[i - 1] if i else '')
    return np.array([ver.get(int(g), 0) for g in gid], np.int64)


CTX_COLS = ('bq_mu', 'bq_known', 'bd_mu', 'bd_share', 'gq_mu', 'gq_known', 'gd_mu', 'gd_share')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', default=os.path.join(HERE, 'cache_scale', 'queens'))
    ap.add_argument('--kqts', default='/home/rrenaud/KQTrueSkill')
    ap.add_argument('--min-games', type=int, default=300)
    ap.add_argument('--tiers', type=int, default=0,
                    help='> 0: coarsen the queen rating and the drone mean rating to this many quantile tiers each (value = '
                         'the tier mean; exact drone means identify the regular team, and so the queen), written to '
                         'context_t<N>.npy. Exact ratings nearly identify the queen (with scene: 87%% top-1 on fold 0)')
    a = ap.parse_args(argv)
    d = os.path.join(a.cache, 'all')
    off = np.load(os.path.join(d, 'game_offsets.npy'))
    gid = np.load(os.path.join(d, 'game_ids.npy'), mmap_mode='r')[off[:-1]].astype(np.int64)
    qb, qg = np.load(os.path.join(d, 'queen_blue.npy')), np.load(os.path.join(d, 'queen_gold.npy'))
    n = len(gid); want = set(gid.tolist())
    mg = merges(a.kqts)

    gm = pd.read_csv(os.path.join(REPO, 'unfiltered_partitioned', 'game.csv'), usecols=['id', 'start_time', 'cabinet_id'])
    gm = gm[gm.id.isin(want)].set_index('id')
    # KQTrueSkill's daily ratings are stamped with the Pacific date (scripts/export_player_history.py), so the game's
    # day must be its Pacific date too: with the UTC date, evening games (81%) got the rating at the end of their own
    # Pacific day, which includes the game's result and the rest of the night.
    when = pd.to_datetime(gm.start_time.reindex(gid).values, utc=True, format='mixed').tz_convert('America/Los_Angeles')
    day = when.strftime('%Y-%m-%d').values
    # era: years since ERA0, a smooth trend input (no per-period buckets: with scene and skill tiers, a quarter label
    # lets the context identify the queen 58% of the time on fold 0, against 41% without)
    era = ((when - pd.Timestamp(ERA0, tz='America/Los_Angeles')).total_seconds() / (365.25 * 86400)).values.astype(np.float32)
    cab = gm.cabinet_id.reindex(gid).values

    # drones per (game, side)
    ug = pd.read_csv(os.path.join(REPO, 'unfiltered_partitioned', 'usergame.csv'), usecols=['game_id', 'position_id', 'user_id'])
    ug = ug[ug.game_id.isin(want) & (ug.position_id >= 3)].drop_duplicates(['game_id', 'position_id'], keep='last')
    drones = collections.defaultdict(set)
    for g, p, u in zip(ug.game_id.astype(int), ug.position_id.astype(int), ug.user_id.astype(int)):
        drones[(g, 0 if p % 2 == 0 else 1)].add(mg.get(u, u))
    c = pd.read_csv(os.path.join(a.kqts, 'data', 'corpus', 'games.csv.gz'), low_memory=False,
                    usecols=['id', 'blue_drones', 'gold_drones'])
    c = c[c.id.isin(want)]
    filled = 0
    for g, bd, gd in zip(c.id.astype(int), c.blue_drones, c.gold_drones):
        for side, s in ((0, bd), (1, gd)):
            if (g, side) in drones or not isinstance(s, str):
                continue
            us = {mg.get(int(x), int(x)) for x in s.split() if int(x) > 0}
            if us:
                drones[(g, side)] = us; filled += 1

    hist = collections.defaultdict(lambda: ([], []))
    for e in json.load(open(os.path.join(a.kqts, 'results', 'player_history.json'))):
        h = hist[(int(e['id']), e['role'])]; h[0].append(e['d']); h[1].append(e['mu'])
    for h in hist.values():
        o = np.argsort(h[0], kind='stable'); h[0][:] = [h[0][i] for i in o]; h[1][:] = [h[1][i] for i in o]

    def rating(u, role, dday):
        h = hist.get((u, role))
        if h is None:
            return None
        i = bisect.bisect_left(h[0], dday) - 1  # last day strictly before the game's day
        return h[1][i] if i >= 0 else None

    ctx = np.zeros((n, 8), np.float32)
    for i in range(n):
        g, dday = int(gid[i]), day[i]
        if not isinstance(dday, str) or dday == 'NaT':
            continue
        for side, q in ((0, qb[i]), (1, qg[i])):
            o = 4 * side
            r = rating(int(q), 'queen', dday) if q >= 0 else None
            if r is not None:
                ctx[i, o], ctx[i, o + 1] = r, 1.0
            rs = [x for x in (rating(u, 'drone', dday) for u in drones.get((g, side), ())) if x is not None]
            if rs:
                ctx[i, o + 2], ctx[i, o + 3] = np.mean(rs), len(rs) / 4.0

    cabs = json.load(open(os.path.join(a.kqts, 'results', 'cabinets.json')))['cabinets']
    cab_scene = {int(x['cabinet_id']): x['scene'] for x in cabs if x.get('scene')}
    names = np.array([cab_scene.get(int(x), f'cab{int(x)}') if x == x else 'unknown' for x in cab], object)
    cnt = collections.Counter(names.tolist())
    vocab = {s: j + 1 for j, (s, k) in enumerate(cnt.most_common()) if k >= a.min_games and s != 'unknown'}
    scene = np.array([vocab.get(s, 0) for s in names], np.int64)

    if a.tiers:
        for cols in ((0, 4), (2, 6)):  # queen mu, drone mean mu; both sides share each pair's tiers
            kn = np.stack([ctx[:, c + 1] > 0 for c in cols], 1)
            v = ctx[:, cols][kn]
            edges = np.quantile(v, np.linspace(0, 1, a.tiers + 1)[1:-1])
            means = np.array([v[np.searchsorted(edges, v) == t].mean() for t in range(a.tiers)], np.float32)
            for j, c in enumerate(cols):
                ctx[kn[:, j], c] = means[np.searchsorted(edges, ctx[kn[:, j], c])]
            print(f'cols {cols}: tier edges {np.round(edges, 3).tolist()}, tier means {np.round(means, 3).tolist()}')
    np.save(os.path.join(d, f'context_t{a.tiers}.npy' if a.tiers else 'context.npy'), ctx)
    np.save(os.path.join(d, 'scene.npy'), scene)
    vg = version_groups(a.cache, gid)
    np.save(os.path.join(d, 'era.npy'), era); np.save(os.path.join(d, 'version_group.npy'), vg)
    print(f'era {era.min():.2f}..{era.max():.2f} years since {ERA0}; version groups:',
          dict(zip(VERSION_GROUPS, np.bincount(vg, minlength=len(VERSION_GROUPS)).tolist())))
    json.dump(dict(cols=CTX_COLS, scenes=vocab, counts={s: cnt[s] for s in vocab}, other=int((scene == 0).sum()),
                   min_games=a.min_games), open(os.path.join(a.cache, 'scenes.json'), 'w'), indent=1)
    kn = ctx[:, [1, 5]]
    print(f'{n} games; no date {int(sum(1 for x in day if not isinstance(x, str) or x == "NaT"))}; '
          f'queen rated {kn.mean():.1%} of sides; drone share mean {ctx[:, [3, 7]].mean():.2f} '
          f'(corpus-filled sides {filled}); queen mu (rated) mean {ctx[:, [0, 4]][kn > 0].mean():+.3f} '
          f'sd {ctx[:, [0, 4]][kn > 0].std():.3f}; drone mu sd {ctx[:, [2, 6]][ctx[:, [3, 7]] > 0].std():.3f}')
    print(f'{len(vocab)} scenes with >= {a.min_games} games; other {int((scene == 0).sum())}:',
          ', '.join(f'{s} {cnt[s]}' for s in list(vocab)[:25]))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Berry-hole preference of high- vs low-skill drones on Twilight and Dusk, with game-level
bootstrap intervals, using KQTrueSkill pregame drone ratings.

    python berry_slot_analysis/pref_skill.py --bin /path/to/quality_filtered/encoded/all_games.kqg \
        --kqtrueskill /path/to/kqtrueskill

1. Replays KQTrueSkill's production Weng-Lin rater (as player_ratings/kqtrueskill_pregame.py
   does) but records one row per (game, user) with the rating *before* the game updates it:
   {game_id, user_id, role, mu, sigma, n_games}; n_games = earlier games in that role.
   Cached as a parquet (--ratings-cache).
2. Joins each berryDeposit decision (berry_slots.collect) to the depositing drone's pregame
   drone rating via HiveMind usergame (game_id, position_id = codec pid, user_id). The codec
   stores the berryDeposit event's raw position id in the low nibble, so pid == position_id;
   the script also checks this against data/hivemind_slim/seat_roles.parquet berry counts.
3. Among rated drones with n_games >= --min-games, splits decisions into the top and bottom
   quartile of mu (quartile cut points per map, over decisions) and computes the preference
   index per hole (chosen / expected-under-uniform-among-open) for each group, for all
   decisions and for choice-rich ones (n_open >= 6). Intervals are a game-level Poisson
   bootstrap (B=500, seed 7), as in uncertainty.py; the top-minus-bottom difference is
   bootstrapped with the same weights.

Writes uncertainty_results/pref_skill.json ({rows, meta}) and prints the tables.
"""
import argparse
import json
import math
import os
import re
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np
import pandas as pd

import berry_slots as bs
import event_codec as ec

MAPS = ['map_twilight', 'map_dusk']
B = 500
SUBSETS = {'all': None, 'n_open>=6': 6}


def build_ratings(kqts: str) -> pd.DataFrame:
    """Per-user pregame ratings for every non-legacy game in KQTrueSkill's rating stream."""
    sys.path.insert(0, os.path.abspath(kqts))
    os.environ.setdefault('KQ_CORPUS', '1')
    from kqtrueskill.data import seats
    from kqtrueskill.grids import production_params
    from kqtrueskill.raters import WengLin
    from kqtrueskill.stream import load_stream
    from kqtrueskill.tournament import ANON_BASE

    games, _ = load_stream()
    rater = WengLin(**production_params())
    n_games: dict[tuple[int, str], int] = defaultdict(int)
    cols = defaultdict(list)
    for g in games:
        if g.source != 'legacy':
            day = rater._day(g)
            for team in (g.blue, g.gold):
                for m in seats(g, team, rater.legacy_queen_p):
                    if m[0] <= ANON_BASE:
                        continue
                    mu, v = rater._prior(m, day)
                    for k, x in (('game_id', g.id), ('user_id', m[0]), ('role', m[1]), ('mu', mu),
                                 ('sigma', math.sqrt(v)), ('n_games', n_games[m]), ('source', g.source)):
                        cols[k].append(x)
        for team in (g.blue, g.gold):
            for m in seats(g, team, rater.legacy_queen_p):
                n_games[m] += 1
        rater.update(g)
    return pd.DataFrame(cols)


def usergame(kqts: str) -> pd.DataFrame:
    sys.path.insert(0, os.path.abspath(kqts))
    from kqtrueskill.data import read_hivemind  # applies account merges, like the stream
    return read_hivemind('usergame.csv', usecols=['game_id', 'position_id', 'user_id'])


def check_pid(dec: pd.DataFrame, kqts: str) -> dict:
    """Codec pid vs HiveMind position_id: per-seat deposit counts vs seat_roles.berries."""
    sr = pd.read_parquet(os.path.join(kqts, 'data/hivemind_slim/seat_roles.parquet'),
                         columns=['game_id', 'position_id', 'berries'])
    sr = sr[sr.game_id.isin(dec.game_id.unique())]
    cnt = dec.groupby(['game_id', 'pid']).size().rename('deps').reset_index()
    full = sr.merge(cnt, left_on=['game_id', 'position_id'], right_on=['game_id', 'pid'], how='left')
    full['deps'] = full['deps'].fillna(0).astype(int)
    # the same comparison with the pid swapped to the other team's same seat (pid +/- 1)
    swp = cnt.assign(pid=cnt.pid + np.where(cnt.pid % 2 == 1, 1, -1))
    alt = sr.merge(swp, left_on=['game_id', 'position_id'], right_on=['game_id', 'pid'], how='left')
    alt['deps'] = alt['deps'].fillna(0).astype(int)
    return {'games': int(full.game_id.nunique()), 'seats': int(len(full)),
            'exact_match': round(float((full.deps == full.berries).mean()), 4),
            'exact_match_if_teams_swapped': round(float((alt.deps == alt.berries).mean()), 4),
            'queen_seat_deposits': int(dec.pid.isin([1, 2]).sum()),
            'decisions_total': int(len(dec))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bin', required=True)
    ap.add_argument('--kqtrueskill', default='/home/user/rrenaud/kqtrueskill')
    ap.add_argument('--ratings-cache', default=None, help='parquet to reuse/write the replayed ratings')
    ap.add_argument('--min-games', type=int, default=20)
    ap.add_argument('--jobs', type=int, default=os.cpu_count())
    ap.add_argument('--out-dir', default=os.path.join(HERE, 'uncertainty_results'))
    args = ap.parse_args()

    if args.ratings_cache and os.path.exists(args.ratings_cache):
        R = pd.read_parquet(args.ratings_cache)
    else:
        R = build_ratings(args.kqtrueskill)
        if args.ratings_cache:
            R.to_parquet(args.ratings_cache, index=False)
    print(f'ratings: {len(R)} (game, user) rows over {R.game_id.nunique()} games', file=sys.stderr)

    keep = {ec.MAP_NAMES.index(m) for m in MAPS}
    entries = ((g, d) for g, d in ec.read_packed_games(args.bin) if ((d[0] >> 1) & 0x3) in keep)
    games, _, _, dec = bs.collect(entries, jobs=args.jobs)
    pid_check = check_pid(dec, args.kqtrueskill)
    print('pid check', pid_check, file=sys.stderr)

    # depositing drone -> user -> pregame drone rating
    ug = usergame(args.kqtrueskill)
    ug = ug[ug.game_id.isin(games.game_id)].drop_duplicates(['game_id', 'position_id'])
    Rd = R[R.role == 'drone'].drop_duplicates(['game_id', 'user_id'])
    D = dec.merge(ug, left_on=['game_id', 'pid'], right_on=['game_id', 'position_id'], how='left')
    D = D.merge(Rd[['game_id', 'user_id', 'mu', 'sigma', 'n_games']], on=['game_id', 'user_id'], how='left')
    # a rated drone seat whose user is listed as queen in the stream would be a position mismatch
    Rq = R[R.role == 'queen'][['game_id', 'user_id']].assign(as_queen=1)
    D = D.merge(Rq, on=['game_id', 'user_id'], how='left')
    mismatch = int(D.as_queen.notna().sum())

    coverage = []
    for m in MAPS:
        Dm = D[D['map'] == m]
        for lab, msk in (('all', np.ones(len(Dm), bool)), ('logged_in', Dm.user_id.notna()),
                         ('rated', Dm.mu.notna()), (f'rated_n>={args.min_games}', Dm.n_games >= args.min_games)):
            coverage.append({'map': m, 'level': lab, 'decisions': int(msk.sum()),
                             'games': int(Dm[msk].game_id.nunique())})
    cov = pd.DataFrame(coverage)
    print(cov.to_string(), file=sys.stderr)
    print(f'deposits by a user the stream lists as queen that game: {mismatch}', file=sys.stderr)

    page = open(os.path.join(HERE, 'berry_slots.html')).read()
    pdata = json.loads(re.search(r'const DATA = (\{.*?\});\n', page, re.S).group(1))

    rng = np.random.default_rng(7)
    rows, qrows = [], []
    for m in MAPS:
        Dm = D[(D['map'] == m) & (D.n_games >= args.min_games)].copy()
        q25, q75 = Dm.mu.quantile([0.25, 0.75])
        Dm['group'] = np.where(Dm.mu >= q75, 'top25', np.where(Dm.mu <= q25, 'bottom25', 'mid'))
        qrows.append({'map': m, 'mu_q25': round(float(q25), 4), 'mu_q75': round(float(q75), 4),
                      'drones_top': int(Dm[Dm.group == 'top25'].user_id.nunique()),
                      'drones_bottom': int(Dm[Dm.group == 'bottom25'].user_id.nunique())})
        G = games[games['map'] == m].reset_index(drop=True)
        gidx = pd.Series(np.arange(len(G)), index=G.game_id)
        n = len(G)
        W = rng.poisson(1.0, size=(B, n)).astype(float)
        Dm['g'] = gidx.loc[Dm.game_id].to_numpy()

        def chosen_expected(df):
            ch, ex = np.zeros((n, 12)), np.zeros((n, 12))
            g = df['g'].to_numpy()
            np.add.at(ch, (g, df['slot'].to_numpy()), 1.0)
            masks = df['mask'].to_numpy(np.int64)
            inv = 1.0 / np.maximum(df['n_open'].to_numpy(float), 1)
            for s in range(12):
                np.add.at(ex[:, s], g, ((masks >> s) & 1) * inv)
            return ch, ex

        for sub, min_open in SUBSETS.items():
            Ds = Dm if min_open is None else Dm[Dm.n_open >= min_open]
            reps = {}
            for grp in ('top25', 'bottom25'):
                Dg = Ds[Ds.group == grp]
                ch, ex = chosen_expected(Dg)
                pt = ch.sum(0) / np.maximum(ex.sum(0), 1e-12)
                rep = (W @ ch) / np.maximum(W @ ex, 1e-12)
                reps[grp] = (pt, rep)
                lo, hi = np.percentile(rep, [2.5, 97.5], axis=0)
                for s in range(12):
                    rows.append({'map': m, 'subset': sub, 'slot': s, 'label': pdata[m]['slots'][s]['label'],
                                 'group': grp, 'pref': round(float(pt[s]), 4), 'pref_lo': round(float(lo[s]), 4),
                                 'pref_hi': round(float(hi[s]), 4), 'n_decisions': int(ch[:, s].sum()),
                                 'n_open_decisions': int((((Dg['mask'].to_numpy(np.int64) >> s) & 1)).sum()),
                                 'games': int(Dg.game_id.nunique())})
            dpt = reps['top25'][0] - reps['bottom25'][0]
            drep = reps['top25'][1] - reps['bottom25'][1]
            lo, hi = np.percentile(drep, [2.5, 97.5], axis=0)
            for s in range(12):
                rows.append({'map': m, 'subset': sub, 'slot': s, 'label': pdata[m]['slots'][s]['label'],
                             'group': 'top_minus_bottom', 'pref': round(float(dpt[s]), 4),
                             'pref_lo': round(float(lo[s]), 4), 'pref_hi': round(float(hi[s]), 4),
                             'n_decisions': None, 'n_open_decisions': None, 'games': None})

    out = pd.DataFrame(rows)
    os.makedirs(args.out_dir, exist_ok=True)
    code = open(os.path.abspath(__file__)).read()
    meta = [{'label': 'pref_skill.py', 'value': code, 'type': 'code', 'lang': 'python'},
            {'label': 'Input', 'value': 'quality_filtered all_games.kqg (Twilight and Dusk games); KQTrueSkill '
                                        'production rater replayed over its checked-in corpus; HiveMind usergame '
                                        'for (game, position) -> user; hole labels from berry_slots.html'},
            {'label': 'Skill groups', 'value': f'depositing drone pregame drone mu, n_games >= {args.min_games}; '
                                               'top/bottom 25% of mu, cut points per map over decisions'},
            {'label': 'Bootstrap', 'value': f'game-level Poisson bootstrap, B={B}, seed 7'},
            {'label': 'Coverage', 'value': cov.to_dict('records')},
            {'label': 'Quartiles', 'value': qrows},
            {'label': 'pid check', 'value': {**pid_check, 'rated_drone_seat_user_is_queen': mismatch}}]
    recs = [{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()} for r in rows]
    with open(os.path.join(args.out_dir, 'pref_skill.json'), 'w') as f:
        json.dump({'rows': recs, 'meta': meta}, f, separators=(',', ':'))

    pd.set_option('display.width', 200)
    print(pd.DataFrame(qrows).to_string())
    for m in MAPS:
        for sub in SUBSETS:
            t = out[(out['map'] == m) & (out.subset == sub)]
            wide = t.pivot(index=['slot', 'label'], columns='group', values=['pref', 'pref_lo', 'pref_hi'])
            print(f'\n{m} {sub}')
            for (s, lab), r in wide.iterrows():
                cells = [f"{r[('pref', g)]:.3f} [{r[('pref_lo', g)]:.3f}, {r[('pref_hi', g)]:.3f}]"
                         for g in ('top25', 'bottom25', 'top_minus_bottom')]
                nd = t[(t.slot == s) & (t.group != 'top_minus_bottom')].n_decisions.tolist()
                print(f'{s:2d} {lab:6s} ' + '  '.join(cells) + f'  n={nd}')


if __name__ == '__main__':
    main()

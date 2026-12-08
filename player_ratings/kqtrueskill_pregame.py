#!/usr/bin/env python3
"""Pregame player ratings from KQTrueSkill, one row per rated game.

Replays KQTrueSkill's production Weng-Lin rater (queen/drone split ratings, see
kqtrueskill/grids.py PRODUCTION) over its rating stream in time order and records,
for every game *before* the game updates the ratings:

  - each seat's mu and sigma (queen + 4 drones per team)
  - how many earlier games each seat has in that role
  - the rater's skill-only pregame P(blue wins) logit

The rater's team-roles term (b_wtime) is deliberately left out of the logit: it is
computed from the game's own event log (time spent not as a warrior), so it would
leak the in-game outcome into a "pregame" feature.

Usage:
    python player_ratings/kqtrueskill_pregame.py \
        --kqtrueskill ../rrenaud/kqtrueskill --out player_ratings/pregame_ratings.parquet

KQTrueSkill reads its checked-in corpus (data/corpus/) when the HiveMind export and
tournament sheets are not on disk, so a plain clone of it is enough.
"""

import argparse
import math
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd


def setup_kqtrueskill(path: str) -> None:
    """Make a KQTrueSkill checkout importable; it reads its checked-in corpus by default."""
    sys.path.insert(0, os.path.abspath(path))
    os.environ.setdefault('KQ_CORPUS', '1')


def replay(games: list, params: dict, predict_only: frozenset[int] = frozenset()) -> pd.DataFrame:
    """Run a Weng-Lin rater with `params` over `games` (time order) and return one row per
    non-legacy game with the ratings as they stood before that game. Games whose id is in
    `predict_only` get a row but don't update the ratings."""
    from kqtrueskill.data import seats
    from kqtrueskill.raters import WengLin
    from kqtrueskill.tournament import ANON_BASE

    rater = WengLin(**params)
    n_games: dict[tuple[int, str], int] = defaultdict(int)
    rows = []
    for g in games:
        if g.source != 'legacy':
            day = rater._day(g)
            row: dict[str, object] = {'game_id': g.id, 'source': g.source, 'start': g.start,
                                      'blue_won': int(g.blue_won)}
            team_mv = {}
            for side, team in (('blue', g.blue), ('gold', g.gold)):
                ms = seats(g, team, rater.legacy_queen_p)
                _, _, mean, var = rater._team(g, team, day)
                team_mv[side] = (mean, var)
                for i, m in enumerate(ms):
                    mu, v = rater._prior(m, day)
                    slot = 'queen' if i == 0 else f'drone{i}'
                    row[f'{side}_{slot}_mu'] = mu
                    row[f'{side}_{slot}_sigma'] = math.sqrt(v)
                    row[f'{side}_{slot}_games'] = n_games[m]
                    row[f'{side}_{slot}_anon'] = int(m[0] <= ANON_BASE)
            (mb, vb), (mg, vg) = team_mv['blue'], team_mv['gold']
            c = math.sqrt(vb + vg + 2 * rater.BETA ** 2)
            row['skill_logit_blue'] = (mb - mg) / c
            row['side_logit_blue'] = rater.side(g)
            rows.append(row)
        if g.id in predict_only:
            continue
        for team in (g.blue, g.gold):
            for m in seats(g, team, rater.legacy_queen_p):
                n_games[m] += 1
        rater.update(g)
    return pd.DataFrame(rows)


def report(df: pd.DataFrame) -> None:
    print(df['source'].value_counts().to_string())
    p = 1 / (1 + np.exp(-(df['skill_logit_blue'] + df['side_logit_blue'])))
    for src, d in df.assign(p=p).groupby('source'):
        y, q = d['blue_won'].to_numpy(), d['p'].clip(1e-6, 1 - 1e-6).to_numpy()
        ll = -np.mean(y * np.log2(q) + (1 - y) * np.log2(1 - q))
        print(f'  {src:10s} pregame log loss {ll:.4f} bits, acc {np.mean((q > 0.5) == y):.3f}')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--kqtrueskill', default='../KQTrueSkill', help='path to a KQTrueSkill checkout')
    ap.add_argument('--out', default='player_ratings/pregame_ratings.parquet')
    args = ap.parse_args()

    setup_kqtrueskill(args.kqtrueskill)
    from kqtrueskill.grids import production_params
    from kqtrueskill.stream import load_stream

    games, _ = load_stream()
    df = replay(games, production_params())
    df.to_parquet(args.out, index=False)
    print(f'wrote {len(df)} games to {args.out}')
    report(df)


if __name__ == '__main__':
    main()

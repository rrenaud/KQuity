#!/usr/bin/env python3
"""Build the state-selection benchmark: tournament games plus high-login games.

The 693-game late-tournament holdout alone gives CIs of about +/-0.004 on
event-weighted log loss deltas. This benchmark adds:

  tourn_2026   the 2026 late-tournament set (wide rule: tournaments with > 7
               teams, last 10 matches; late_tournament_games_2026/), which is
               not in the old holdout but IS in the quality-filtered pool;
  high_login   a random --login-frac of games with >= --min-logins logged-in
               players (login count is the dominant skill/quality signal; player
               ratings add nothing beyond it, see rating_based_quality_experiments.md).

Every benchmark game must be excluded from training (run_scaling.py does this
when given --benchmark). Writes:
  OUT/all_games.kqg         the benchmark games
  OUT/components.csv        game_id,component  (tourn_old, tourn_2026, high_login)

Usage:
  python model_experiments/state_selection/build_benchmark.py \
      --hivemind ../KQ_hivemind_data --out ../KQ_hivemind_data/selection_benchmark/encoded
"""

from __future__ import annotations

import argparse
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import pandas as pd  # noqa: E402

from packed_games import read_packed_games, write_packed_games  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--hivemind', required=True, help='KQ_hivemind_data checkout')
    ap.add_argument('--out', required=True)
    ap.add_argument('--min-logins', type=int, default=9)
    ap.add_argument('--login-frac', type=float, default=0.5)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    H = args.hivemind

    comp: dict[int, str] = {}
    games: dict[int, object] = {}

    def take(path: str, name: str, keep: set[int] | None = None) -> None:
        n = 0
        for gid, data in read_packed_games(path):
            if gid in comp or (keep is not None and gid not in keep):
                continue
            comp[gid], games[gid] = name, data
            n += 1
        print(f'  {name}: {n:,} games from {path}')

    take(os.path.join(H, 'late_tournament_games/encoded/all_games.kqg'), 'tourn_old')
    take(os.path.join(H, 'late_tournament_games_2026/encoded/wide_gt7teams_last10.kqg'),
         'tourn_2026')

    ug = pd.read_csv(os.path.join(H, 'unfiltered_partitioned/usergame.csv'),
                     usecols=['game_id', 'user_id'])
    logins = ug[ug.user_id.notna()].groupby('game_id').size()
    high = sorted(set(logins[logins >= args.min_logins].index.tolist()) - set(comp))
    random.Random(args.seed).shuffle(high)
    chosen = set(high[:int(round(args.login_frac * len(high)))])
    print(f'  {len(high):,} games with >= {args.min_logins} logins outside the tournament sets; '
          f'sampling {len(chosen):,}')
    take(os.path.join(H, 'logged_in_games/encoded/all_games.kqg'), 'high_login', chosen)

    os.makedirs(args.out, exist_ok=True)
    ids = sorted(games)
    write_packed_games([(g, games[g]) for g in ids], os.path.join(args.out, 'all_games.kqg'))
    pd.DataFrame({'game_id': ids, 'component': [comp[g] for g in ids],
                  'logins': [int(logins.get(g, 0)) for g in ids]}
                 ).to_csv(os.path.join(args.out, 'components.csv'), index=False)
    counts = pd.Series(list(comp.values())).value_counts()
    print(f'Wrote {len(ids):,} games to {args.out}:\n{counts.to_string()}')


if __name__ == '__main__':
    main()

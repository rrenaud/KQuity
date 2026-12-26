#!/usr/bin/env python3
"""eval_wide_*: every fresh (>= 2026-01-16) non-tournament game passing the quality filter (42,873), half the states.
Used by the symmetry/doubling reps, where test games, not seeds, limit the interval at large sizes."""
import sys
from prep import *
if __name__ == '__main__':
    lim = int(sys.argv[1]) if len(sys.argv) > 1 else None
    d = pd.read_parquet(TQ / 'games_feat.parquet', columns=['game_id', 'day', 'tourn', 'pass'])
    need = set(d[(d.day.astype(str) >= CUT) & d['pass'].astype(bool) & ~d.tourn.astype(bool)].game_id.tolist())
    need -= {g for g, _ in read_packed_games(str(TQ / 'eval_time20260116_nohold_tourn.bin'))}
    b = {g: x for g, x in read_packed_games(str(TQ / 'unfiltered_all.bin')) if g in need}
    for p in ('quality_filtered', 'logged_in_games', 'late_tournament_games', 'late_tournament_games_2026'):
        for g, x in read_packed_games(str(HD / p / 'encoded/all_games.kqg')):
            if g in need: b[g] = x
    print(len(need), 'needed', len(b), 'found', flush=True)
    with Pool(16) as pool: mat(pool, 'eval_wide', sorted(b.items())[:lim], 0.5)

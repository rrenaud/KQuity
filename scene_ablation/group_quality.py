#!/usr/bin/env python3
"""Per-scene / per-cabinet game-quality summary, for comparison with ablation results.

No quality scores are saved on disk, but quality_filtered/encoded/all_games.bin is
sorted by quality score descending, so a game's position in it is its quality rank.

Per group (scene or cabinet), over the same date window as the QF pool:
  n_all           games in game.csv
  n_qf            games in the QF training pool (holdout excluded)
  qf_pass_rate    n_qf / n_all
  quality_pct     median quality percentile of the group's QF games (100 = best game in QF)
  top_quartile    share of the group's QF games in the top 25% of QF by quality
  logins_mean     mean logged-in players per QF game (usergame.csv)
  logins_9plus    share of QF games with >= 9 logged-in players
  full_10p        share of QF games with player_count == 10

    python scene_ablation/group_quality.py      # -> scene_ablation/group_quality.csv
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from event_codec import read_packed_games
from leave_one_out import load_game_groups, DEFAULT_MAP

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    groups = load_game_groups('unfiltered_partitioned/game.csv', DEFAULT_MAP)
    games = pd.read_csv('unfiltered_partitioned/game.csv',
                        usecols=['id', 'start_time', 'player_count']).set_index('id')
    games = games[~games.index.duplicated()]
    games['start'] = pd.to_datetime(games['start_time'], format='mixed', utc=True)
    games = games.join(groups)

    hold = {g for g, _ in read_packed_games('late_tournament_games/encoded/all_games.bin')}
    qf_ids = [g for g, _ in read_packed_games('quality_filtered/encoded/all_games.bin') if g not in hold]
    qf = pd.DataFrame({'quality_pct': 100.0 * (1 - np.arange(len(qf_ids)) / len(qf_ids))},
                      index=pd.Index(qf_ids, name='id'))

    ug = pd.read_csv('unfiltered_partitioned/usergame.csv', usecols=['game_id', 'user_id'])
    logins = ug.dropna(subset=['user_id']).groupby('game_id').size()

    qf = qf.join(games[['scene', 'cabinet', 'player_count', 'start']], how='left')
    qf['logins'] = logins.reindex(qf.index).fillna(0).to_numpy()

    lo, hi = qf['start'].min(), qf['start'].max()
    window = games[(games['start'] >= lo) & (games['start'] <= hi) & ~games.index.isin(hold)]
    print(f'QF pool {len(qf):,} games, {lo.date()} .. {hi.date()}; '
          f'{len(window):,} games in game.csv in that window')

    rows = []
    for level in ('scene', 'cabinet'):
        n_all = window.groupby(level).size()
        g = qf.groupby(level)
        df = pd.DataFrame({
            'n_all': n_all,
            'n_qf': g.size(),
            'quality_pct': g['quality_pct'].median(),
            'top_quartile': g['quality_pct'].apply(lambda s: (s >= 75).mean()),
            'logins_mean': g['logins'].mean(),
            'logins_9plus': g['logins'].apply(lambda s: (s >= 9).mean()),
            'full_10p': g['player_count'].apply(lambda s: (s == 10).mean()),
        }).dropna(subset=['n_qf'])
        df['qf_pass_rate'] = df['n_qf'] / df['n_all']
        df.insert(0, 'level', level)
        rows.append(df.rename_axis('group').reset_index())

    out = pd.concat(rows, ignore_index=True)
    out['n_qf'] = out['n_qf'].astype(int)
    out.to_csv(os.path.join(HERE, 'group_quality.csv'), index=False, float_format='%.4f')
    with pd.option_context('display.width', 200, 'display.max_rows', 100):
        print(out[(out.level == 'scene') & (out.n_qf >= 1000)].sort_values('n_qf', ascending=False)
              .to_string(index=False, float_format=lambda v: f'{v:.3f}'))


if __name__ == '__main__':
    main()

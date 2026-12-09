#!/usr/bin/env python3
"""Join per-game quality scores with cabinet, time, logins and tournament flags.

Writes temporal_quality/cache/games.parquet, one row per scored game, sorted by
(cabinet_id, start). Adds session ids: a new session starts on a cabinet when
the gap since the previous game's end exceeds --gap-min minutes.

    python temporal_quality/build_table.py
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scene_ablation'))

import numpy as np
import pandas as pd

from event_codec import read_packed_games
from leave_one_out import load_game_groups, DEFAULT_MAP


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gap-min', type=float, default=20.0)
    ap.add_argument('--qf-rank-from', default=None,
                    help='take qf_rank from this older games.parquet (by game_id) instead of the current QF .bin')
    args = ap.parse_args()

    scores = pd.read_csv(os.path.join(HERE, 'cache/scores.csv')).drop_duplicates('game_id')
    games = pd.read_csv(os.path.join(ROOT, 'unfiltered_partitioned/game.csv'),
                        usecols=['id', 'start_time', 'end_time', 'cabinet_id', 'player_count',
                                 'tournament_match_id', 'win_condition', 'map_name'])
    games = games.drop_duplicates('id').rename(columns={'id': 'game_id'})
    df = scores.merge(games, on='game_id', how='left')
    df['start'] = pd.to_datetime(df['start_time'], format='mixed', utc=True)
    df['end'] = pd.to_datetime(df['end_time'], format='mixed', utc=True)
    df = df.drop(columns=['start_time', 'end_time'])

    groups = load_game_groups(os.path.join(ROOT, 'unfiltered_partitioned/game.csv'), DEFAULT_MAP)
    df = df.join(groups[['scene', 'cabinet']], on='game_id')

    ug = pd.read_csv(os.path.join(ROOT, 'unfiltered_partitioned/usergame.csv'),
                     usecols=['game_id', 'user_id'])
    logins = ug.dropna(subset=['user_id']).groupby('game_id').size()
    df['logins'] = logins.reindex(df['game_id']).fillna(0).to_numpy().astype(np.int16)

    df['tourn'] = df['tournament_match_id'].notna()
    hold = {g for g, _ in read_packed_games(os.path.join(ROOT, 'late_tournament_games/encoded/all_games.bin'))}
    df['holdout'] = df['game_id'].isin(hold)
    qf_ids = [g for g, _ in read_packed_games(os.path.join(ROOT, 'quality_filtered/encoded/all_games.bin'))]
    qf_rank = pd.Series(np.arange(len(qf_ids)), index=qf_ids)
    qf_rank = qf_rank[~qf_rank.index.duplicated()]
    df['qf_rank'] = qf_rank.reindex(df['game_id']).to_numpy()  # NaN = not in current QF set
    if args.qf_rank_from:
        old = pd.read_parquet(args.qf_rank_from, columns=['game_id', 'qf_rank']).set_index('game_id')['qf_rank']
        df['qf_rank'] = old.reindex(df['game_id']).to_numpy()

    df = df.dropna(subset=['start', 'cabinet_id']).sort_values(['cabinet_id', 'start']).reset_index(drop=True)
    prev_end = df.groupby('cabinet_id')['end'].shift(1)
    gap = (df['start'] - prev_end).dt.total_seconds() / 60
    new = gap.isna() | (gap > args.gap_min)
    df['gap_min'] = gap
    df['session'] = new.cumsum()
    df['pos_in_session'] = df.groupby('session').cumcount()
    df['session_len'] = df.groupby('session')['game_id'].transform('size')
    df.to_parquet(os.path.join(HERE, 'cache/games.parquet'), index=False)
    print(df.shape, 'sessions', df['session'].nunique())
    print(df[['quality_score', 'logins', 'tourn', 'holdout', 'session_len']].describe(include='all').T)


if __name__ == '__main__':
    main()

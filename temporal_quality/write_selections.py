#!/usr/bin/env python3
"""Write the chosen training selections as packed games files (cache/sel_<arm>.kqg) for kq train."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, ROOT]
import numpy as np, pandas as pd
from event_codec import read_packed_games, write_packed_games
from selection_experiment import selection_scores

SPECS = sys.argv[1:] or ['own@60000', 'b05tow1@60000', 'b05@120000', 'own@180000', 'qf_old@180000']
df = pd.read_parquet(os.path.join(HERE, 'cache/games_feat.parquet'))
hold = set(df.game_id[df.holdout])
hold_cd = set(map(tuple, df.loc[df.holdout, ['cabinet_id', 'day']].to_numpy()))
bad = np.fromiter((t in hold_cd for t in zip(df.cabinet_id, df.day)), bool, len(df))
entries = dict(read_packed_games(os.path.join(HERE, 'cache/unfiltered_all.kqg')))
elig = df.game_id.isin(entries.keys()).to_numpy() & ~df.holdout.to_numpy() & ~bad
base = selection_scores(df, 5.0, hold)
for spec in SPECS:
    arm, _, n = spec.partition('@')
    sc = np.where(elig, base[arm], -np.inf)
    idx = np.argsort(-sc, kind='stable')[:int(n)]
    idx = idx[np.isfinite(sc[idx])]
    gids = df.game_id.to_numpy()[idx]          # best first, so --max-games prefixes stay meaningful
    out = os.path.join(HERE, f'cache/sel_{arm}_{int(n) // 1000}k.kqg')
    write_packed_games(((int(g), entries[int(g)]) for g in gids), out)
    print(out, len(gids))

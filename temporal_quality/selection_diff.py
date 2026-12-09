#!/usr/bin/env python3
"""How do the candidate selections differ from the current preferred data? -> results_selection_diff.json"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import numpy as np, pandas as pd
from selection_experiment import selection_scores

df = pd.read_parquet(os.path.join(HERE, 'cache/games_feat.parquet'))
hold = set(df.game_id[df.holdout])
hold_cd = set(map(tuple, df.loc[df.holdout, ['cabinet_id', 'day']].to_numpy()))
bad = np.fromiter((t in hold_cd for t in zip(df.cabinet_id, df.day)), bool, len(df))
from event_codec import read_packed_games
enc = {g for g, _ in read_packed_games(os.path.join(HERE, 'cache/unfiltered_all.bin'))}
elig = df.game_id.isin(enc).to_numpy() & ~df.holdout.to_numpy() & ~bad
base = selection_scores(df, 5.0, hold)
arms = {'current (qf_old, ~176K)': ('qf_old', 180000), 'own score, 180K': ('own', 180000),
        'own score, 60K': ('own', 60000), 'own + session ctx, 120K': ('b05', 120000),
        'own + ctx + time-of-week, 60K': ('b05tow1', 60000)}
sel = {}
for label, (a, n) in arms.items():
    sc = np.where(elig, base[a], -np.inf); idx = np.argsort(-sc, kind='stable')[:n]
    sel[label] = idx[np.isfinite(sc[idx])]
df['dur'] = (df.end - df.start).dt.total_seconds()
scenes = df.scene.fillna('?')
top_scenes = scenes[sel['current (qf_old, ~176K)']].value_counts().head(12).index.tolist()
out = {'arms': {}, 'scenes': top_scenes}
cur = set(sel['current (qf_old, ~176K)'])
for label, idx in sel.items():
    d = df.iloc[idx]
    sc = scenes.iloc[idx].value_counts(normalize=True)
    out['arms'][label] = {
        'n': int(len(idx)), 'tourn': float(d.tourn.mean()), 'logins': float(d.logins.mean()),
        'logins9': float((d.logins >= 9).mean()), 'p10': float((d.player_count == 10).mean()),
        'median_dur': float(d.dur.median()), 'own_score_median': float(d.quality_score.median()),
        'own_pass': float(d['pass'].mean()), 'n_cabinets': int(d.cabinet_id.nunique()),
        'overlap_current': float(np.mean([i in cur for i in idx])),
        'scene_share': {s: float(sc.get(s, 0)) for s in top_scenes} | {'other': float(1 - sc.reindex(top_scenes).fillna(0).sum())},
        'evening_league_slot': float((d.tow > d.groupby('cabinet_id').z.transform('mean')).mean()),
    }
# what moved: best 60K arm vs own 60K
a, b = set(sel['own score, 60K']), set(sel['own + ctx + time-of-week, 60K'])
for tag, ids in (('dropped', a - b), ('added', b - a)):
    d = df.iloc[sorted(ids)]
    out[tag] = {'n': len(ids), 'tourn': float(d.tourn.mean()), 'logins': float(d.logins.mean()),
                'p10': float((d.player_count == 10).mean()), 'own_score_median': float(d.quality_score.median()),
                'scenes': {k: float(v) for k, v in scenes.iloc[sorted(ids)].value_counts(normalize=True).head(6).items()},
                'cabinets': {k: int(v) for k, v in d.cabinet.value_counts().head(6).items()}}
json.dump(out, open(os.path.join(HERE, 'results_selection_diff.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))

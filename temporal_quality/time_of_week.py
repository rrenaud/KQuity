#!/usr/bin/env python3
"""Time-of-week quality prior: is a cabinet's (weekday, hour block) slot usually competitive?

For each game, tow = mean logit quality score of games in the same cabinet, local
weekday and 2-hour block, from *other weeks only* (the game's own ISO week is left
out, so the prior can't see the game's own session), shrunk toward the cabinet mean
with a pseudo-count of K games.

Adds columns local_dow, local_hour, tow to cache/games_feat.parquet.

    python temporal_quality/time_of_week.py
"""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
K = 20
BLOCK_H = 2

SCENE_TZ = {
    'atx': 'US/Central', 'bmore': 'US/Eastern', 'bos': 'US/Eastern', 'cbus': 'US/Eastern',
    'cha': 'US/Eastern', 'chi': 'US/Central', 'chs': 'US/Eastern', 'cin': 'US/Eastern',
    'clt': 'US/Eastern', 'dc': 'US/Eastern', 'denver': 'US/Mountain', 'dfw': 'US/Central',
    'fpkql': 'US/Central', 'indy': 'US/Eastern', 'jax': 'US/Eastern', 'kc': 'US/Central',
    'kqabl': 'US/Central', 'kqpdx': 'US/Pacific', 'la': 'US/Pacific', 'mad': 'US/Central',
    'mke': 'US/Central', 'mpls': 'US/Central', 'nyc': 'US/Eastern', 'omaha': 'US/Central',
    'phil': 'US/Eastern', 'phx': 'US/Arizona', 'sea': 'US/Pacific', 'sf': 'US/Pacific',
    'sfl': 'US/Eastern', 'slc': 'US/Mountain', 'stl': 'US/Central',
}
OFFSETS = {'US/Eastern': -5, 'US/Central': -6, 'US/Mountain': -7, 'US/Pacific': -8, 'US/Arizona': -7}


def infer_tz(starts_utc):
    """Unknown scene: pick the US zone whose local 4-10 AM has the fewest games."""
    h = starts_utc.dt.hour.to_numpy()
    best = min(OFFSETS, key=lambda tz: np.isin((h + OFFSETS[tz]) % 24, range(4, 10)).mean())
    return best


def main():
    df = pd.read_parquet(os.path.join(HERE, 'cache/games_feat.parquet'))
    tz_of_cab = {}
    for cab, g in df.groupby('cabinet_id'):
        scene = g['scene'].iloc[0]
        tz_of_cab[cab] = SCENE_TZ.get(scene) or infer_tz(g['start'])
    df['tz'] = df['cabinet_id'].map(tz_of_cab)
    dow = np.empty(len(df), dtype=np.int8); hour = np.empty(len(df), dtype=np.int8)
    week = np.empty(len(df), dtype=np.int64)
    for tz, idx in df.groupby('tz').indices.items():
        loc = df['start'].iloc[idx].dt.tz_convert(tz)
        dow[idx] = loc.dt.dayofweek.to_numpy(); hour[idx] = loc.dt.hour.to_numpy()
        iso = loc.dt.isocalendar()
        week[idx] = (iso['year'] * 100 + iso['week']).to_numpy()
    df['local_dow'], df['local_hour'], df['week'] = dow, hour, week
    df['slot'] = df['local_dow'].astype(int) * 100 + df['local_hour'] // BLOCK_H

    z = df['z']
    slot_keys = ['cabinet_id', 'slot']
    s_all = df.groupby(slot_keys)['z'].transform('sum')
    n_all = df.groupby(slot_keys)['z'].transform('size')
    s_wk = df.groupby(slot_keys + ['week'])['z'].transform('sum')
    n_wk = df.groupby(slot_keys + ['week'])['z'].transform('size')
    cab_z = df.groupby('cabinet_id')['z'].transform('mean')
    df['tow_n'] = n_all - n_wk
    df['tow'] = (s_all - s_wk + K * cab_z) / (df['tow_n'] + K)
    df.drop(columns=['week']).to_parquet(os.path.join(HERE, 'cache/games_feat.parquet'), index=False)

    tot = z.var()
    print('variance of logit score explained (in-sample group means):')
    print(f'  cabinet            {cab_z.var() / tot:.3f}')
    print(f'  cabinet x slot     {df.groupby(slot_keys).z.transform("mean").var() / tot:.3f}')
    print(f'  out-of-week tow    corr(tow, z)^2 = {np.corrcoef(df.tow, z)[0, 1] ** 2:.3f}  '
          f'(cabinet mean alone: {np.corrcoef(cab_z, z)[0, 1] ** 2:.3f})')

    # does tow add information beyond own score + cabinet? residual check on tournament label
    sub = df[~df.holdout]
    y = sub['tourn'].to_numpy()
    print('\nAUC for tournament game (label unused by classifier):')
    for col in ('z', 'cab_pass', 'tow'):
        print(f'  {col:>8}: {roc_auc_score(y, sub[col]):.3f}')
    from sklearn.linear_model import LogisticRegression
    for cols in (['z'], ['z', 'cab_pass'], ['z', 'tow'], ['z', 'tow', 'ses_loo_pass']):
        Xf = sub[cols].fillna(sub[cols].mean()).to_numpy()
        m = LogisticRegression(max_iter=500).fit(Xf[::2], y[::2])
        print(f'  logistic {"+".join(cols):>22}: held-out AUC {roc_auc_score(y[1::2], m.predict_proba(Xf[1::2])[:, 1]):.3f}')

    print('\nSF cabinets: mean pass rate by local weekday x 2h block (evenings), games >= 30')
    sf = df[(df.scene == 'sf') & df.local_hour.between(16, 23)]
    t = sf.pivot_table(index=sf.local_dow, columns=sf.local_hour // 2 * 2, values='pass', aggfunc='mean')
    c = sf.pivot_table(index=sf.local_dow, columns=sf.local_hour // 2 * 2, values='pass', aggfunc='size')
    t.index = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'][:len(t)]
    print(t.where(c.to_numpy() >= 30).round(2))

    print('\nbest/worst slots overall (cabinets with >=3K games, slots with >=300 games):')
    big = df.groupby('cabinet_id').size(); big = big[big >= 3000].index
    g = df[df.cabinet_id.isin(big)].groupby(['cabinet', 'local_dow', df.local_hour // 2 * 2])
    st = g.agg(n=('z', 'size'), pass_rate=('pass', 'mean'), cab=('cab_pass', 'first'))
    st = st[st.n >= 300]
    st['lift'] = st.pass_rate - st.cab
    print(st.sort_values('lift').tail(12).round(2))
    print(st.sort_values('lift').head(8).round(2))


if __name__ == '__main__':
    main()

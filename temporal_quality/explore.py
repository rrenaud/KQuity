#!/usr/bin/env python3
"""Temporal structure of game quality on each cabinet.

    python temporal_quality/explore.py
"""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_parquet(os.path.join(HERE, 'cache/games.parquet'))
THR = 0.45566
s = df['quality_score'].to_numpy()
logit = np.log(np.clip(s, 1e-4, 1 - 1e-4) / (1 - np.clip(s, 1e-4, 1 - 1e-4)))
df['z'] = logit
df['pass'] = s >= THR
print(f'{len(df):,} games, pass rate {df["pass"].mean():.3f}, tournament games {df.tourn.sum():,}')

# ---- 1. variance decomposition of logit score: cabinet / session / game
tot = df['z'].var()
cab_mean = df.groupby('cabinet_id')['z'].transform('mean')
ses_mean = df.groupby('session')['z'].transform('mean')
print('\n== variance of logit score explained ==')
print(f'  by cabinet: {cab_mean.var() / tot:.3f}')
print(f'  by session: {ses_mean.var() / tot:.3f}  (sessions are nested in cabinets)')
df['day'] = df['start'].dt.tz_convert('US/Central').dt.date  # coarse local day
cd_mean = df.groupby(['cabinet_id', 'day'])['z'].transform('mean')
print(f'  by cabinet-day: {cd_mean.var() / tot:.3f}')

# ---- 2. autocorrelation of pass indicator vs lag, within cabinet sequence
print('\n== P(pass at i+k | pass at i) vs P(pass at i+k | fail at i), same cabinet ==')
cab = df['cabinet_id'].to_numpy()
ses = df['session'].to_numpy()
p = df['pass'].to_numpy()
for k in (1, 2, 5, 10, 20, 50, 200):
    same = cab[k:] == cab[:-k]
    same_ses = ses[k:] == ses[:-k]
    a, b = p[:-k][same], p[k:][same]
    r = np.corrcoef(a, b)[0, 1]
    print(f'  k={k:>3}: same-session {same_ses.sum() / same.sum():.2f}  '
          f'P(pass|pass)={b[a].mean():.3f}  P(pass|fail)={b[~a].mean():.3f}  corr={r:.3f}')

# ---- 3. leave-one-out neighborhood features
g = df.groupby('session')
n = df['session_len'].to_numpy()
ses_sum = g['z'].transform('sum').to_numpy()
ses_pass = g['pass'].transform('sum').to_numpy()
df['ses_loo_z'] = np.where(n > 1, (ses_sum - logit) / np.maximum(n - 1, 1), np.nan)
df['ses_loo_pass'] = np.where(n > 1, (ses_pass - p) / np.maximum(n - 1, 1), np.nan)
# local window: +-W games on the cabinet, same session, excluding self
W = 5
zz = pd.Series(logit)
roll = {}
for name, src in (('win_pass', pd.Series(p.astype(float))),):
    acc = np.zeros(len(df)); cnt = np.zeros(len(df))
    for k in range(1, W + 1):
        for sh in (k, -k):
            nb = src.shift(sh).to_numpy()
            ok = (pd.Series(ses).shift(sh).to_numpy() == ses)
            acc += np.where(ok, nb, 0); cnt += ok
    df[name] = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    df[name + '_n'] = cnt

# cabinet prior: pass rate of cabinet over all games (leave-one-out not needed at this scale)
df['cab_pass'] = df.groupby('cabinet_id')['pass'].transform('mean')

print('\n== tournament games (not used to train the classifier) ==')
sub = df[~df.holdout & df.session_len.gt(1)]
y = sub['tourn'].to_numpy()
for col in ('z', 'ses_loo_pass', 'win_pass', 'cab_pass'):
    print(f'  AUC tourn vs not, {col:>13}: {roc_auc_score(y, sub[col].fillna(0)):.3f}')

print('\n== P(game passes) by own score band x session pass rate (excluding self) ==')
df['ses_band'] = pd.cut(df['ses_loo_pass'], [-.01, .1, .3, .5, .7, .9, 1.0])
df['own_band'] = pd.cut(df['quality_score'], [0, .1, .3, THR, .6, .8, 1.0])
tab = df[df.session_len >= 10].pivot_table(index='own_band', columns='ses_band', values='logins',
                                           aggfunc='mean', observed=True)
print('mean logins:'); print(tab.round(2))
tab = df[df.session_len >= 10].pivot_table(index='own_band', columns='ses_band', values='tourn',
                                           aggfunc='mean', observed=True)
print('tournament share:'); print((100 * tab).round(2))
tab = df[df.session_len >= 10].pivot_table(index='own_band', columns='ses_band', values='game_id',
                                           aggfunc='size', observed=True)
print('counts:'); print(tab)

print('\n== failing games inside strong sessions (ses_loo_pass>=0.7, len>=10) ==')
strong = df[(df.ses_loo_pass >= 0.7) & (df.session_len >= 10)]
weak = df[(df.ses_loo_pass <= 0.1) & (df.session_len >= 10)]
dur = lambda d: ((d['end'] - d['start']).dt.total_seconds()).median()
print(f'  strong sessions: {len(strong):,} games, {(~strong["pass"]).mean():.3f} fail; '
      f'failers median dur {dur(strong[~strong["pass"]]):.0f}s vs passers {dur(strong[strong["pass"]]):.0f}s')
print('  win_condition among strong-session failers:', strong[~strong['pass']].win_condition.value_counts(normalize=True).round(3).to_dict())
print('  win_condition among strong-session passers:', strong[strong['pass']].win_condition.value_counts(normalize=True).round(3).to_dict())
print('  player_count among strong-session failers:', strong[~strong['pass']].player_count.value_counts(normalize=True).round(3).head(4).to_dict())
print(f'  weak sessions: {len(weak):,} games, {weak["pass"].mean():.3f} pass; logins of passers {weak[weak["pass"]].logins.mean():.2f}, '
      f'of passers in strong sessions {strong[strong["pass"]].logins.mean():.2f}')

df.drop(columns=['ses_band', 'own_band']).to_parquet(os.path.join(HERE, 'cache/games_feat.parquet'), index=False)

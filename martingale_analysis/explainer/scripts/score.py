import glob, json, sys, os, datetime
import numpy as np
sys.path.insert(0, '/home/user/KQuity')
from packed_games import read_packed_games, read_game_ids
from event_codec import materialize_entries
from win_model import load_win_model
D='/home/user/KQ_hivemind_data'; OUT='/tmp/claude-0/s/583814689878/scratchpad/mg/'
HL='/home/user/rrenaud/kq_stream_highlights/cache/game_events/*.jsonl'
def ts(s): return datetime.datetime.fromisoformat(s).timestamp()
hm={}
for f in sorted(glob.glob(HL)):
    ev=[json.loads(l) for l in open(f)]
    vic=[e for e in ev if e['event_type']=='victory']
    if not vic: continue
    t0=ts(ev[0]['timestamp'])
    pts=[(ts(e['timestamp'])-t0, float(e['win_probability']), e['event_type']) for e in ev if e.get('win_probability') is not None]
    if len(pts)<3: continue
    hm[int(ev[0]['game_id'])]=dict(t=np.array([p[0] for p in pts]),p=np.array([p[1] for p in pts]),et=[p[2] for p in pts],
        y=1.0 if vic[0]['values'][0].lower()=='blue' else 0.0, tend=ts(vic[0]['timestamp'])-t0)
print('hm games',len(hm))
holds=[f'{D}/late_tournament_games/encoded/all_games.kqg',f'{D}/late_tournament_games_2026/encoded/all_games.kqg',f'{D}/late_tournament_games_2026/encoded/wide_gt7teams_last10.kqg']
excl=set()
for h in holds: excl|=set(read_game_ids(h).tolist())
qf=[(g,b) for g,b in read_packed_games(f'{D}/quality_filtered/encoded/all_games.kqg') if g not in excl]
print('qf pool',len(qf))
train=set(g for g,_ in qf[:200_000])
inhm=[(g,b) for g,b in qf if g in hm]
print('hm in qf',len(inhm),'of which trained',sum(g in train for g,_ in inhm))
unseen=[(g,b) for g,b in inhm if g not in train]
m=load_win_model('/home/user/KQuity/models/catboost_berryfix/model.cbm')
def score(entries,name):
    r=materialize_entries(entries,berry_difficulty=True,berry_weights=m.berry_weights)
    X,y,g,t=r[0],r[1],r[2],r[3]
    p=m.predict(X)
    np.savez(OUT+name+'.npz',p=p,y=y,g=g,t=t)
    print(name,len(np.unique(g)),len(p), 't sample',t[:5])
score(unseen,'cb_hm_unseen')
score(inhm,'cb_hm_all')
for i,h in enumerate(holds[:2]): score(list(read_packed_games(h)),f'cb_tourn{i}')
import pickle; pickle.dump(hm,open(OUT+'hm.pkl','wb'))

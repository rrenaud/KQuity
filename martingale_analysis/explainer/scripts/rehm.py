import glob,json,datetime,pickle,numpy as np
def ts(s): return datetime.datetime.fromisoformat(s).timestamp()
hm={}
for f in sorted(glob.glob('/home/user/rrenaud/kq_stream_highlights/cache/game_events/*.jsonl')):
    ev=[json.loads(l) for l in open(f)]
    vic=[e for e in ev if e['event_type']=='victory']; gs=[e for e in ev if e['event_type']=='gamestart']
    if not vic or not gs: continue
    t0=ts(gs[0]['timestamp'])
    pts=[(max(0,ts(e['timestamp'])-t0), float(e['win_probability']), e['event_type']) for e in ev if e.get('win_probability') is not None]
    if len(pts)<3: continue
    hm[int(ev[0]['game_id'])]=dict(t=np.array([p[0] for p in pts]),p=np.array([p[1] for p in pts]),et=[p[2] for p in pts],
        y=1.0 if vic[0]['values'][0].lower()=='blue' else 0.0, tend=ts(vic[0]['timestamp'])-t0)
pickle.dump(hm,open('hm.pkl','wb')); print(len(hm))

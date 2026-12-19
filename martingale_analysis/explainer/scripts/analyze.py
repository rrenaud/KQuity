import pickle, numpy as np, json
OUT='/tmp/claude-0/s/583814689878/scratchpad/mg/'
hm=pickle.load(open(OUT+'hm.pkl','rb'))
def load(name):
    z=np.load(OUT+name+'.npz'); g=z['g']; cut=np.flatnonzero(np.diff(g))+1
    return {int(g[s]):dict(t=z['t'][s:e],p=z['p'][s:e].astype(float),y=float(z['y'][s])) for s,e in zip(np.r_[0,cut],np.r_[cut,len(g)]) if e-s>=2}
res={}
for setname in ['cb_hm_unseen','cb_hm_all']:
    cb=load(setname); ids=[g for g in cb if g in hm]
    def grid(src,g,dt,t0):
        d=src[g]; tend=max(d['t'][-1], t0)
        T=np.arange(t0,tend+1e-9,dt) if dt else d['t'][d['t']>=t0]
        i=np.searchsorted(d['t'],T,side='right')-1
        ok=i>=0
        return np.r_[d['p'][i[ok]], d['y']]
    def stats(paths):
        qv=np.array([np.sum(np.diff(x)**2) for x in paths]); den=np.array([x[0]*(1-x[0]) for x in paths])
        rng=np.random.default_rng(0); idx=rng.integers(0,len(paths),(1000,len(paths)))
        rb=qv[idx].sum(1)/den[idx].sum(1)
        return qv.sum()/den.sum(), np.percentile(rb,2.5), np.percentile(rb,97.5)
    out={}
    for model,src in [('cb54',cb),('hivemind',hm)]:
        row={}
        for dt in [0,1,2,5,10,20]:
            paths=[grid(src,g,dt,6.0) for g in ids]
            row[f'R_dt{dt}']=[round(v,3) for v in stats(paths)]
            if dt==0:
                row['steps_per_game']=round(np.mean([len(x)-1 for x in paths]),1)
                inc=np.concatenate([np.diff(x[:-1]) for x in paths if len(x)>3])
                a=np.concatenate([np.diff(x[:-1])[:-1] for x in paths if len(x)>4]); b=np.concatenate([np.diff(x[:-1])[1:] for x in paths if len(x)>4])
                row['lag1']=round(np.corrcoef(a,b)[0,1],3)
                P=np.concatenate([x[:-1] for x in paths]); Dd=np.concatenate([np.diff(x) for x in paths])
                bins=np.linspace(0,1,11); k=np.clip(np.digitize(P,bins)-1,0,9)
                row['drift_by_decile']=[round(Dd[k==j].mean(),4) for j in range(10)]
                row['kurtosis']=round(((inc-inc.mean())**4).mean()/inc.var()**2,1)
                s=np.sort(inc**2)[::-1]; c=np.cumsum(s)/s.sum(); row['top1pct_share']=round(c[int(.01*len(s))],3)
        # accuracy at common 1s grid
        P=[];Y=[]
        for g in ids:
            x=grid(src,g,1,6.0)[:-1]; P.append(x); Y.append(np.full(len(x),src[g]['y']))
        P=np.clip(np.concatenate(P),1e-4,1-1e-4); Y=np.concatenate(Y)
        row['logloss_1s']=round(-np.mean(Y*np.log(P)+(1-Y)*np.log(1-P)),4); row['brier_1s']=round(np.mean((P-Y)**2),4)
        # calibration
        bins=np.linspace(0,1,11); k=np.clip(np.digitize(P,bins)-1,0,9)
        row['calib']=[(round(P[k==j].mean(),3),round(Y[k==j].mean(),3)) for j in range(10) if (k==j).sum()>50]
        out[model]=row
    out['games']=len(ids); res[setname]=out
# tournament only cb
for name in ['cb_tourn0','cb_tourn1']:
    cb=load(name); paths=[np.r_[d['p'],d['y']] for d in cb.values()]
    qv=sum(np.sum(np.diff(x)**2) for x in paths); den=sum(x[0]*(1-x[0]) for x in paths)
    res[name]=dict(games=len(paths),R=round(qv/den,3))
print(json.dumps(res,indent=1))
json.dump(res,open(OUT+'results.json','w'),indent=1)

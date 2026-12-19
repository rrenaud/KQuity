import pickle, numpy as np
OUT='/tmp/claude-0/s/583814689878/scratchpad/mg/'
hm=pickle.load(open(OUT+'hm.pkl','rb'))
z=np.load(OUT+'cb_hm_all.npz'); g=z['g']; cut=np.flatnonzero(np.diff(g))+1
cb={int(g[s]):dict(t=z['t'][s:e],p=z['p'][s:e].astype(float),y=float(z['y'][s])) for s,e in zip(np.r_[0,cut],np.r_[cut,len(g)])}
for name,src in [('cb54',cb),('hivemind',hm)]:
    for H in [3,10,30]:
        num=den=0
        for gid in cb:
            if gid not in hm: continue
            d=src[gid]; t,p=d['t'],d['p']
            dp=np.diff(p); ti=t[1:]
            j=np.searchsorted(t,ti+H,side='right')-1
            fut=np.where(t[-1]>=ti+H,p[j],d['y'])-p[1:]
            num+=np.sum(dp*fut); den+=np.sum(dp*dp)
        print(name,H,'s  beta',round(num/den,3))

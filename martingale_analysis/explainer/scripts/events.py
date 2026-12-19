import pickle, numpy as np, collections
OUT='/tmp/claude-0/s/583814689878/scratchpad/mg/'
hm=pickle.load(open(OUT+'hm.pkl','rb'))
z=np.load(OUT+'cb_hm_all.npz'); ids=set(np.unique(z['g']).tolist())
S=collections.defaultdict(lambda:[0,0.,0.,0.])  # n, sum dp^2, sum dp*future(10s), sum dp^2 * reverted frac
tot=0
for g,d in hm.items():
    if g not in ids: continue
    t,p=d['t'],d['p']
    for i in range(1,len(p)):
        dp=p[i]-p[i-1]
        if dp==0: continue
        j=np.searchsorted(t,t[i]+10,side='right')-1
        fut=(p[j] if t[-1]>=t[i]+10 else d['y'])-p[i]
        s=S[d['et'][i]]; s[0]+=1; s[1]+=dp*dp; s[2]+=dp*fut
        tot+=dp*dp
print(f"{'event':22s} n  share_of_QV  beta(future10s on dp)")
for k,(n,q,c,_) in sorted(S.items(),key=lambda kv:-kv[1][1])[:14]:
    print(f"{k:22s} {n:7d} {q/tot:6.3f} {c/q:+.3f}")

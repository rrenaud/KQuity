"""Ablations on trainA: which parts of the queen position signal carry the R/gate win."""
import numpy as np, lightgbm as lgb
D='/tmp/pos'
V=np.load(f'{D}/val_states.npy'); y=np.load(f'{D}/val_labels.npy').astype(float); g=np.load(f'{D}/val_game_ids.npy'); t=np.load(f'{D}/val_timestamps.npy')
X=np.load(f'{D}/trainA_states.npy', mmap_mode='r'); ytr=np.load(f'{D}/trainA_labels.npy'); keep=~np.isin(np.load(f'{D}/trainA_game_ids.npy'), np.load(f'{D}/hold_game_ids.npy'))
def q_grid(M, nx, ny, age_edges):
    """queen cols -> grid cell index per queen (NaN stays NaN) + bucketed age"""
    out=[]
    for o in (52,55):
        x=M[:,o]; yy=M[:,o+1]; a=M[:,o+2]
        cx=np.floor((x+0.5)*nx).clip(0,nx-1); cy=np.floor(yy*ny).clip(0,ny-1)
        cell=np.where(np.isnan(x),np.nan,cx*ny+cy)
        out+= [cell, np.digitize(a,age_edges).astype(float)]
    return np.column_stack(out)
def feats(M, v):
    base=np.asarray(M[:,:52])
    if v=='base': return base
    if v=='queen_full': return np.column_stack([base,M[:,52:58]])
    if v=='queen_age_only': return np.column_stack([base,M[:,[54,57]]])
    if v=='queen_xy_only': return np.column_stack([base,M[:,[52,53,55,56]]])
    if v=='grid6x3_age4': return np.column_stack([base,q_grid(M,6,3,[1,3,8])])
    if v=='grid3x2_age2': return np.column_stack([base,q_grid(M,3,2,[2])])
    if v=='age_bucket4': return np.column_stack([base,np.digitize(M[:,[54,57]],[1,3,8]).astype(float)])
same=g[1:]==g[:-1]; first=np.r_[True,~same]; last=np.r_[~same,True]
gi=np.flatnonzero((V[1:,40:45]!=V[:-1,40:45]).any(1)&same)
key=np.cumsum(first)*1e5+t; gend=np.flatnonzero(last)
def stats(p):
    p=np.clip(p,1e-7,1-1e-7); ll=-(y*np.log(p)+(1-y)*np.log(1-p))
    d=np.diff(p)*same; R=((d**2).sum()+((y[last]-p[last])**2).sum())/(p[first]*(1-p[first])).sum()
    j=np.searchsorted(key,key[gi+1]+10); e=gend[np.searchsorted(gend,gi+1)]
    p10=np.where(j<=e,p[np.minimum(j,len(p)-1)],y[gi]); J=p[gi+1]-p[gi]
    return ll, R, np.polyfit(J,p10-p[gi+1],1)[0], np.abs(J).mean()
ug,gidx=np.unique(g,return_inverse=True); cnt=np.bincount(gidx)
W=np.random.default_rng(0).multinomial(len(ug),np.ones(len(ug))/len(ug),size=500)
base_ll=None
for v in ['base','queen_full','queen_age_only','queen_xy_only','age_bucket4','grid6x3_age4','grid3x2_age2']:
    Xt=feats(X,v)[keep]
    b=lgb.train(dict(num_leaves=100,objective='binary',verbose=-1,num_threads=4),lgb.Dataset(Xt,ytr[keep].astype(np.float32)),100); del Xt
    ll,R,s,j=stats(b.predict(feats(V,v)))
    if base_ll is None: base_ll=ll; msg=''
    else:
        dd=np.bincount(gidx,ll-base_ll); est=(W@dd)/(W@cnt); msg=f'dLL={dd.sum()/cnt.sum():+.5f} [{np.percentile(est,2.5):+.5f},{np.percentile(est,97.5):+.5f}]'
    print(f'{v:16s} LL={ll.mean():.5f} {msg:34s} R={R:.3f} gate_revert={s:+.3f} gate|jump|={j:.4f}',flush=True)

"""Split the R change (base vs --positions) by transition type, phase, map; gate reversal by opposing-queen distance.
Usage: python positions_breakdown.py trainA  (needs /tmp/pos from positions_train_for_breakdown.py)"""
import numpy as np, sys
D='/tmp/pos'; tr=sys.argv[1]
V=np.load(f'{D}/val_states.npy'); y=np.load(f'{D}/val_labels.npy').astype(float)
g=np.load(f'{D}/val_game_ids.npy'); t=np.load(f'{D}/val_timestamps.npy')
pb=np.clip(np.load(f'{D}/wpred_{tr}_base.npy'),1e-7,1-1e-7); pp=np.clip(np.load(f'{D}/wpred_{tr}_pos.npy'),1e-7,1-1e-7)
same=g[1:]==g[:-1]; first=np.r_[True,~same]; last=np.r_[~same,True]
A,B=V[:-1],V[1:]
typ=np.full(len(A),'other',dtype=object)
typ[(B[:,50]!=A[:,50])]='snail'
typ[(B[:,1]>A[:,1])|(B[:,21]>A[:,21])]='berry'
typ[((B[:,2]+B[:,3])>(A[:,2]+A[:,3]))|((B[:,22]+B[:,23])>(A[:,22]+A[:,23]))]='upgrade'
typ[(B[:,40:45]!=A[:,40:45]).any(1)]='gate'
typ[((B[:,2]+B[:,3])<(A[:,2]+A[:,3]))|((B[:,22]+B[:,23])<(A[:,22]+A[:,23]))]='warrior death'
typ[(B[:,0]<A[:,0])|(B[:,20]<A[:,20])]='queen death'
basechg=(B[:,:50]!=A[:,:50]).any(1)
typ[(typ=='other')&basechg]='other state change'
typ[(typ=='other')&~basechg]='no base change'
den=(pb[first]*(1-pb[first])).sum()
def qv(p):
    d=np.diff(p)**2*same; return d
db,dp=qv(pb),qv(pp)
# final jump
fb=((y[last]-pb[last])**2).sum(); fp=((y[last]-pp[last])**2).sum()
print(f'R base {(db.sum()+fb)/den:.3f} pos {(dp.sum()+fp)/((pp[first]*(1-pp[first])).sum()):.3f}')
print(f'{"transition":20s} {"per game":>8s} {"QV base":>8s} {"QV pos":>8s} {"change":>8s}  (units of R)')
ng=first.sum()
for k in ['queen death','warrior death','gate','berry','upgrade','snail','other state change','no base change']:
    m=(typ==k)&same
    print(f'{k:20s} {m.sum()/ng:8.1f} {db[m].sum()/den:8.4f} {dp[m].sum()/den:8.4f} {(dp[m].sum()-db[m].sum())/den:+8.4f}')
print(f'{"final jump":20s} {"":8s} {fb/den:8.4f} {fp/den:8.4f} {(fp-fb)/den:+8.4f}')
# gate reversal by other-queen distance to the flipped gate
gi=np.flatnonzero((typ=='gate')&same)
key=np.cumsum(first)*1e5+t; gend=np.flatnonzero(last)
def drift(p):
    j=np.searchsorted(key,key[gi+1]+10); e=gend[np.searchsorted(gend,gi+1)]
    p10=np.where(j<=e,p[np.minimum(j,len(p)-1)],y[gi]); return p[gi+1]-p[gi], p10-p[gi+1]
blue_flip=(B[gi,40:45]-A[gi,40:45]).sum(1)>0
R1=B[gi]  # post-flip row: flipping queen sighted at the gate
fx=np.where(blue_flip,R1[:,52],R1[:,55]); fy=np.where(blue_flip,R1[:,53],R1[:,56])
ox=np.where(blue_flip,R1[:,55],R1[:,52]); oy=np.where(blue_flip,R1[:,56],R1[:,53]); oage=np.where(blue_flip,R1[:,57],R1[:,54])
dx=np.abs(fx-ox); dx=np.minimum(dx,1-dx)*1920; dist=np.hypot(dx,(fy-oy)*1080)
Jb,Db=drift(pb); Jp,Dp=drift(pp)
# did the gate flip back within 10 s?
print('\ngate flips by where the other queen was last seen (distance to the flipped gate, px)')
print(f'{"bin":16s} {"share":>6s} {"flip back<10s":>13s} {"|jump| b":>8s} {"|jump| p":>8s} {"revert b":>8s} {"revert p":>8s}')
# flip back: maiden at that gate returns within 10 s
fb10=np.zeros(len(gi),bool)
for n,i in enumerate(gi):
    col=np.flatnonzero(B[i,40:45]!=A[i,40:45])[0]+40; newv=B[i,col]; j=i+1
    while j<len(g) and g[j]==g[i] and t[j]<t[i+1]+10:
        if V[j,col]!=newv: fb10[n]=True; break
        j+=1
bins=[(0,200),(200,400),(400,700),(700,1000),(1000,5000)]
for lo,hi in bins:
    m=(dist>=lo)&(dist<hi)&(oage<5)
    print(f'{f"{lo}-{hi}, fresh":16s} {m.mean():6.3f} {fb10[m].mean():13.3f} {np.abs(Jb[m]).mean():8.4f} {np.abs(Jp[m]).mean():8.4f} {np.polyfit(Jb[m],Db[m],1)[0]:+8.3f} {np.polyfit(Jp[m],Dp[m],1)[0]:+8.3f}')
m=~(oage<5)|np.isnan(dist)
print(f'{"stale/unknown":16s} {m.mean():6.3f} {fb10[m].mean():13.3f} {np.abs(Jb[m]).mean():8.4f} {np.abs(Jp[m]).mean():8.4f} {np.polyfit(Jb[m],Db[m],1)[0]:+8.3f} {np.polyfit(Jp[m],Dp[m],1)[0]:+8.3f}')
print(f'{"all":16s} {1:6.3f} {fb10.mean():13.3f} {np.abs(Jb).mean():8.4f} {np.abs(Jp).mean():8.4f} {np.polyfit(Jb,Db,1)[0]:+8.3f} {np.polyfit(Jp,Dp,1)[0]:+8.3f}')
# by phase
print('\nQV by game phase (units of R)')
for lo,hi in [(0,30),(30,60),(60,90),(90,120),(120,180),(180,1e9)]:
    m=same&(t[:-1]>=lo)&(t[:-1]<hi)
    print(f'{lo}-{hi}s base {db[m].sum()/den:.4f} pos {dp[m].sum()/den:.4f} change {(dp[m].sum()-db[m].sum())/den:+.4f}')
# by map
print('\nR by map')
mp=V[:,45:49].argmax(1)
for k,name in enumerate(['day','dusk','night','twilight']):
    gm=mp==k; m1=gm[:-1]&same; fm=first&gm; lm=last&gm
    rb=(db[m1].sum()+((y[lm]-pb[lm])**2).sum())/(pb[fm]*(1-pb[fm])).sum()
    rp=(dp[m1].sum()+((y[lm]-pp[lm])**2).sum())/(pp[fm]*(1-pp[fm])).sum()
    print(f'{name:9s} games {fm.sum():5d} R base {rb:.3f} pos {rp:.3f}')

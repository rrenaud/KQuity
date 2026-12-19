import pickle, numpy as np, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT='/tmp/claude-0/s/583814689878/scratchpad/mg/'
CB,HM,INK,MU,GR='#0b4f8a','#c1121f','#10131a','#666666','#e6e6e6'
plt.rcParams.update({"figure.dpi":160,"font.size":11,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":MU,
 "xtick.color":MU,"ytick.color":MU,"axes.grid":True,"grid.color":GR,"grid.linewidth":.8,"lines.linewidth":2,"axes.labelcolor":INK})
hm=pickle.load(open(OUT+'hm.pkl','rb')); res=json.load(open(OUT+'results.json'))
z=np.load(OUT+'cb_hm_all.npz'); g=z['g']; cut=np.flatnonzero(np.diff(g))+1
cb={int(g[s]):dict(t=z['t'][s:e],p=z['p'][s:e].astype(float),y=float(z['y'][s])) for s,e in zip(np.r_[0,cut],np.r_[cut,len(g)])}
# 0 toy
rng=np.random.default_rng(3); n=300
x=np.cumsum(rng.normal(0,.09,n)); m=1/(1+np.exp(-x*np.linspace(1,3,n)))
noisy=np.clip(m+np.convolve(rng.normal(0,.035,n+4),np.ones(5)/np.sqrt(5)/1.0,'valid')[:n],0.01,.99)
fig,ax=plt.subplots(figsize=(8,3.2))
ax.plot(m,color=CB,label='martingale p'); ax.plot(noisy,color=HM,lw=1.2,alpha=.85,label='same p + short-lived noise')
ax.set_ylim(0,1); ax.set_xlabel('event'); ax.set_ylabel('P(blue wins)'); ax.legend(frameon=False,loc='upper left')
ax.text(n-1,.03,'simulated',ha='right',color=MU,fontsize=9); fig.tight_layout(); fig.savefig(OUT+'f0_toy.png'); plt.close()
# 1 example games
ids=[k for k in cb if k in hm]
def qv(d): return np.sum(np.diff(np.r_[d['p'],d['y']])**2)
cand=sorted(ids,key=lambda k:qv(hm[k])-qv(cb[k]))
pick=[cand[int(len(cand)*.6)],cand[int(len(cand)*.85)]]
fig,axs=plt.subplots(2,1,figsize=(9,5.6),sharey=True)
for ax,k in zip(axs,pick):
    ax.step(hm[k]['t'],hm[k]['p'],where='post',color=HM,lw=1.3,label='HiveMind')
    ax.step(cb[k]['t'],cb[k]['p'],where='post',color=CB,lw=1.8,label='cb54')
    ax.set_ylim(0,1); ax.axhline(.5,color=MU,lw=.8,ls='--')
    w='blue' if hm[k]['y']==1 else 'gold'
    ax.set_title(f'game {k}: {w} wins   ΣΔp²: HiveMind {qv(hm[k]):.2f}, cb54 {qv(cb[k]):.2f}',loc='left',fontsize=10,color=INK)
    ax.set_ylabel('P(blue wins)')
axs[0].legend(frameon=False,loc='upper left',ncol=2); axs[1].set_xlabel('seconds'); fig.tight_layout(); fig.savefig(OUT+'f1_games.png'); plt.close()
# 2 R vs dt
dts=[0,1,2,5,10,20]; lab=['every event','1 s','2 s','5 s','10 s','20 s']
fig,ax=plt.subplots(figsize=(8,3.6))
for mname,c,nm in [('cb54',CB,'cb54'),('hivemind',HM,'HiveMind')]:
    r=np.array([res['cb_hm_all'][mname][f'R_dt{d}'] for d in dts])
    ax.fill_between(range(6),r[:,1],r[:,2],color=c,alpha=.18,lw=0); ax.plot(range(6),r[:,0],'o-',color=c,ms=6,mec='white',mew=1.5)
    ax.text(5.12,r[-1,0]+(0.03 if mname=='hivemind' else -0.03),nm,color=c,va='center',fontsize=10)
ax.axhline(1,color=MU,ls='--',lw=1); ax.set_xticks(range(6),lab); ax.set_xlim(-.2,5.8)
ax.set_xlabel('sampling interval'); ax.set_ylabel('R = ΣΔp² / Σ p₀(1−p₀)'); fig.tight_layout(); fig.savefig(OUT+'f2_scale.png'); plt.close()
# 3 drift
x=np.arange(.05,1,.1); fig,ax=plt.subplots(figsize=(8,3.4))
for mname,c,nm in [('cb54',CB,'cb54'),('hivemind',HM,'HiveMind')]:
    ax.plot(x,np.array(res['cb_hm_all'][mname]['drift_by_decile'])*100,'o-',color=c,ms=6,mec='white',mew=1.5,label=nm)
ax.axhline(0,color=MU,ls='--',lw=1); ax.set_xlabel('p before the step'); ax.set_ylabel('mean next step, pp'); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(OUT+'f3_drift.png'); plt.close()

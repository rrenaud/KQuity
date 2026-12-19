#!/usr/bin/env python3
"""Paired cabinet-day bootstrap and state slices for the preselected seed-0 model."""
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from experiment import ROOT,TQ,OUT,mat,game_loss

def main():
    df=pd.read_parquet(TQ/'temporal_quality/cache/games_feat.parquet',columns=['game_id','cabinet_id','day']).drop_duplicates('game_id').set_index('game_id')
    baseline=lgb.Booster(model_file=str(ROOT/'model_experiments/combined_li_qf/qf_200k_symaug_100l_100t.mdl')); model=lgb.Booster(model_file=str(OUT/'candidate_seed0.mdl')); rng=np.random.default_rng(2026); result={}
    for name in ('tourn','competitive','casual'):
        X,y,g=mat(TQ/f'temporal_quality/cache/eval_time20260116_nohold_{name}.bin','diag_'+name,0,0)
        a=baseline.predict(X[:,:52],num_threads=12); b=model.predict(X,num_threads=12); ids,ga=game_loss(a,y,g); ids2,gb=game_loss(b,y,g); assert np.array_equal(ids,ids2)
        d=gb-ga; meta=df.reindex(ids); assert not meta.isna().any().any(); keys=meta.cabinet_id.astype(str)+'|'+meta.day.astype(str); _,inv=np.unique(keys,return_inverse=True); sums=np.bincount(inv,weights=d); counts=np.bincount(inv)
        boots=[]
        for _ in range(2000):
            pick=rng.integers(len(sums),size=len(sums)); boots.append(sums[pick].sum()/counts[pick].sum())
        slices={}
        for n,mask in [('9plus',np.maximum(X[:,1],X[:,21])>=9),('under9',np.maximum(X[:,1],X[:,21])<9)]:
            if mask.any():
                _,sa=game_loss(a[mask],y[mask],g[mask]); _,sb=game_loss(b[mask],y[mask],g[mask]); slices[n]={'delta_game_mean':float((sb-sa).mean()),'games':len(sa),'states':int(mask.sum())}
        result[name]={'delta':float(d.mean()),'cabinet_days':len(sums),'bootstrap_95':list(map(float,np.quantile(boots,[.025,.975]))),'slices':slices}
        print(name,result[name],flush=True)
    (OUT/'diagnostics_seed0.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()

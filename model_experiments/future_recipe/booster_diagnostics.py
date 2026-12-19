#!/usr/bin/env python3
"""Cabinet-day bootstrap for the CatBoost and berry candidates."""
import argparse,json
import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostClassifier
from experiment import ROOT,TQ,OUT,mat,game_loss

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--long',action='store_true');args=ap.parse_args()
    df=pd.read_parquet(TQ/'temporal_quality/cache/games_feat.parquet',columns=['game_id','cabinet_id','day']).drop_duplicates('game_id').set_index('game_id')
    pref=lgb.Booster(model_file=str(ROOT/'model_experiments/combined_li_qf/qf_200k_symaug_100l_100t.mdl')); berry=lgb.Booster(model_file=str(OUT/'candidate_seed0.mdl'));cat=CatBoostClassifier().load_model(str(OUT/('catboost_seed0.cbm' if args.long else 'catboost_600_seed0.cbm')));rng=np.random.default_rng(2027);res={}
    for name in ('tourn','competitive','casual'):
        X,y,g=mat(TQ/f'temporal_quality/cache/eval_time20260116_nohold_{name}.bin','catdiag_'+name,0,0)
        _,p=game_loss(cat.predict_proba(X,thread_count=8)[:,1],y,g);ids,a=game_loss(pref.predict(X[:,:52],num_threads=8),y,g);_,b=game_loss(berry.predict(X,num_threads=8),y,g)
        meta=df.reindex(ids);assert not meta.isna().any().any();keys=meta.cabinet_id.astype(str)+'|'+meta.day.astype(str);_,inv=np.unique(keys,return_inverse=True);n=np.bincount(inv)
        out={}
        for label,delta in [('preferred',p-a),('berry',p-b)]:
            sums=np.bincount(inv,weights=delta);draw=[]
            for _ in range(2000):
                ix=rng.integers(len(sums),size=len(sums));draw.append(sums[ix].sum()/n[ix].sum())
            out[label]={'delta':float(delta.mean()),'bootstrap_95':list(map(float,np.quantile(draw,[.025,.975]))),'cabinet_days':len(sums)}
        res[name]=out;print(name,out,flush=True)
    (OUT/('catboost_long_diagnostics.json' if args.long else 'catboost_600_diagnostics.json')).write_text(json.dumps(res,indent=2)+'\n')
if __name__=='__main__':main()

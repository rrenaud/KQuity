#!/usr/bin/env python3
"""CPU XGBoost/CatBoost comparison on pinned berry experiment; game-held-out tuning."""
import argparse,json,time
import numpy as np
import lightgbm as lgb
from experiment import ROOT,TQ,TMP,OUT,mat,game_loss
from symmetry import SWAP_PERM_54,SWAP_SIGN_54

def main():
    ap=argparse.ArgumentParser();ap.add_argument('engine',choices=['xgboost','catboost']);ap.add_argument('--rounds',type=int,default=600);ap.add_argument('--threads',type=int,default=12);args=ap.parse_args();t=time.time()
    X,y,g=mat(TMP/'train.bin','other_train',.9,0); ids=np.unique(g); valid_ids=ids[np.random.default_rng(42).random(len(ids))<.1]; val=np.isin(g,valid_ids); print('states',len(y),'validation games',len(valid_ids),flush=True)
    def augment(X,y):return np.concatenate([X,X[:,SWAP_PERM_54]*SWAP_SIGN_54]),np.concatenate([y,1-y])
    Xt,yt=augment(X[~val],y[~val]); Xv,yv=augment(X[val],y[val]);del X,y,g,val
    if args.engine=='xgboost':
        import xgboost as xgb
        m=xgb.XGBClassifier(n_estimators=args.rounds,max_depth=7,learning_rate=.05,tree_method='hist',max_bin=255,objective='binary:logistic',n_jobs=args.threads,random_state=0,early_stopping_rounds=40)
        m.fit(Xt,yt,eval_set=[(Xv,yv)],verbose=50); model_path=OUT/'xgboost_seed0.json';m.save_model(model_path); predict=lambda x:m.predict_proba(x)[:,1]
    else:
        from catboost import CatBoostClassifier
        m=CatBoostClassifier(iterations=args.rounds,depth=7,learning_rate=.05,loss_function='Logloss',thread_count=args.threads,random_seed=0,allow_writing_files=False,early_stopping_rounds=40)
        m.fit(Xt,yt,eval_set=(Xv,yv),verbose=50);model_path=OUT/'catboost_seed0.cbm';m.save_model(str(model_path));predict=lambda x:m.predict_proba(x)[:,1]
    del Xt,yt,Xv,yv
    pref=lgb.Booster(model_file=str(ROOT/'model_experiments/combined_li_qf/qf_200k_symaug_100l_100t.mdl')); berry=lgb.Booster(model_file=str(OUT/'candidate_seed0.mdl')); result={'engine':args.engine,'iterations_best':int(m.best_iteration if args.engine=='xgboost' else m.best_iteration_),'train_seconds':time.time()-t,'train_fraction':.9,'seed':0,'results':{}}
    for name in ('tourn','competitive','casual'):
        xe,ye,ge=mat(TQ/f'temporal_quality/cache/eval_time20260116_nohold_{name}.bin','other_'+name,0,0)
        ids,a=game_loss(pref.predict(xe[:,:52],num_threads=args.threads),ye,ge);_,b=game_loss(berry.predict(xe,num_threads=args.threads),ye,ge);_,c=game_loss(predict(xe),ye,ge)
        d=c-a;db=c-b; result['results'][name]={'loss':float(c.mean()),'delta_vs_preferred':float(d.mean()),'se':float(d.std(ddof=1)/np.sqrt(len(d))),'delta_vs_berry_seed0':float(db.mean()),'n':len(d)};print(name,result['results'][name],flush=True)
    (OUT/f'{args.engine}_results.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__': main()

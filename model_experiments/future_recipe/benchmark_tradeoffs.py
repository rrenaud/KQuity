#!/usr/bin/env python3
"""CPU training and prediction benchmark, same features, games, and validation split."""
import json, os, time
from pathlib import Path
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from experiment import ROOT, TQ, TMP, OUT, mat
from symmetry import SWAP_PERM_54, SWAP_SIGN_54

THREADS=8
class Tick:
    def __init__(self): self.start=time.perf_counter(); self.sec600=None
    def after_iteration(self,info):
        if info.iteration==600:self.sec600=time.perf_counter()-self.start
        return True

def main():
    eval_path=TQ/'temporal_quality/cache/eval_time20260116_nohold_tourn.bin'
    X,y,g=mat(eval_path,'benchmark_eval',0,0); X=np.ascontiguousarray(X[:20000]); X52=np.ascontiguousarray(X[:,:52]); del y,g
    models={
      'preferred_lgb':lgb.Booster(model_file=str(ROOT/'model_experiments/combined_li_qf/qf_200k_symaug_100l_100t.mdl')),
      'berry_lgb':lgb.Booster(model_file=str(OUT/'candidate_seed0.mdl')),
      'xgboost':xgb.XGBClassifier(), 'catboost_600':CatBoostClassifier(), 'catboost_1190':CatBoostClassifier()}
    models['xgboost'].load_model(OUT/'xgboost_seed0.json');models['catboost_600'].load_model(str(OUT/'catboost_600_seed0.cbm'));models['catboost_1190'].load_model(str(OUT/'catboost_seed0.cbm'))
    timings={}
    for threads in (1,8):
      for name,m in models.items():
        if name=='xgboost':m.set_params(n_jobs=threads)
        for n,reps in ((1,100),(20000,5)):
          xx=(X52 if name=='preferred_lgb' else X)[:n]
          if 'lgb' in name: predict=lambda:m.predict(xx,num_threads=threads)
          elif name=='xgboost':predict=lambda:m.predict_proba(xx)
          else:predict=lambda:m.predict_proba(xx,thread_count=threads)
          predict(); runs=[]
          for _ in range(reps):
            t=time.perf_counter();predict();runs.append(time.perf_counter()-t)
          timings[f'{name}|{threads}threads|{n}rows']={'median_seconds':float(np.median(runs)),'min_seconds':float(np.min(runs)),'repetitions':reps}
          print(name,threads,n,timings[f'{name}|{threads}threads|{n}rows'],flush=True)
    (OUT/'benchmark_inference.json').write_text(json.dumps(timings,indent=2)+'\n')
    del X,X52,models
    X,y,g=mat(TMP/'train.bin','benchmark_train',.9,0); ids=np.unique(g);valid_ids=ids[np.random.default_rng(42).random(len(ids))<.1];val=np.isin(g,valid_ids)
    def augment(xx,yy):return np.concatenate([xx,xx[:,SWAP_PERM_54]*SWAP_SIGN_54]),np.concatenate([yy,1-yy])
    Xt,yt=augment(X[~val],y[~val]);Xv,yv=augment(X[val],y[val]);del X,y,g,val
    results={'threads':THREADS,'train_rows_augmented':len(yt),'validation_rows_augmented':len(yv),'runs':{}}
    t=time.perf_counter();m=lgb.train({'objective':'binary','verbosity':-1,'num_leaves':100,'num_threads':THREADS,'seed':0},lgb.Dataset(Xt,label=yt),num_boost_round=100);results['runs']['berry_lgb_100']={'fit_seconds':time.perf_counter()-t}
    print('LGB fit',results['runs']['berry_lgb_100'],flush=True);del m
    m=xgb.XGBClassifier(n_estimators=600,max_depth=7,learning_rate=.05,tree_method='hist',max_bin=255,objective='binary:logistic',n_jobs=THREADS,random_state=0,early_stopping_rounds=40)
    t=time.perf_counter();m.fit(Xt,yt,eval_set=[(Xv,yv)],verbose=False);results['runs']['xgboost_600']={'fit_seconds':time.perf_counter()-t,'best_iteration':int(m.best_iteration)}
    print('XGBoost fit',results['runs']['xgboost_600'],flush=True);del m
    m=CatBoostClassifier(iterations=1200,depth=7,learning_rate=.05,loss_function='Logloss',thread_count=THREADS,random_seed=0,allow_writing_files=False,early_stopping_rounds=40)
    tick=Tick();t=time.perf_counter();m.fit(Xt,yt,eval_set=(Xv,yv),verbose=False,callbacks=[tick]);results['runs']['catboost_1190']={'fit_seconds':time.perf_counter()-t,'best_iteration':int(m.best_iteration_),'elapsed_at_600_iterations':tick.sec600}
    print('CatBoost fit',results['runs']['catboost_1190'],flush=True)
    (OUT/'benchmark_training.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()

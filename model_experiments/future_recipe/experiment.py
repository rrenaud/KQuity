#!/usr/bin/env python3
"""Fresh-2026 berry experiment. Requires sibling KQuity-encoding and KQuity-tq checkouts.

Run from KQuity: ~/envs/kquity/bin/python model_experiments/future_recipe/experiment.py
Inputs and checksums are captured in results.json. Rust copy under /tmp is rebuilt
with weights fit strictly before the cutoff. All scores are paired by game.
"""
import hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
ROOT=Path(__file__).resolve().parents[2]; ENC=ROOT.parent/'KQuity-encoding'; TQ=ROOT.parent/'KQuity-tq'; OUT=Path(__file__).resolve().parent; TMP=Path('/tmp/kquity_future')
sys.path[:0]=[str(ENC),str(ENC/'berry_slot_analysis')]
from event_codec import read_packed_games, write_packed_games
import berry_slots as bs
from difficulty_feature import fit_lasthole_weights

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()
def mat(path, name, drop, seed):
    out=TMP/name
    subprocess.run([str(TMP/'kq-rs/target/release/kq'),'materialize','--bin',str(path),'--drop',str(drop),'--seed',str(seed),'--berry-difficulty','--out',str(out)],check=True,stdout=subprocess.DEVNULL)
    a=[np.load(str(out)+'_'+n+'.npy') for n in ('states','labels','game_ids')]
    for n in ('states','labels','game_ids','timestamps'):
        p=Path(str(out)+'_'+n+'.npy')
        if p.exists(): p.unlink()
    return a
def game_loss(p,y,g):
    p=np.clip(p,1e-7,1-1e-7); ll=-(y*np.log(p)+(1-y)*np.log1p(-p)); ids,inv=np.unique(g,return_inverse=True)
    return ids,np.bincount(inv,weights=ll)/np.bincount(inv)
def main():
    t=time.time(); TMP.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ENC/'kq-rs', TMP/'kq-rs', dirs_exist_ok=True, ignore=shutil.ignore_patterns('target'))
    shutil.copy2(ENC/'map_structure_info.json', TMP/'map_structure_info.json')
    table=TQ/'temporal_quality/cache/games_feat.parquet'; source=TQ/'temporal_quality/cache/unfiltered_all.bin'; df=pd.read_parquet(table)
    elig=(df.day.astype(str)<'2026-01-16') & df.qf_rank.notna(); ids=df.loc[elig].sort_values('qf_rank').game_id.to_numpy()[:200000]; idset=set(ids.tolist())
    print('select',len(ids),flush=True); entries={g:d for g,d in read_packed_games(str(source)) if g in idset}; train=[(int(g),entries[int(g)]) for g in ids if int(g) in entries]; n_found=len(train); del entries
    print('weight fit',len(train),flush=True); _,last,_,_=bs.collect(iter(train),jobs=12); weights=fit_lasthole_weights(last); (TMP/'berry_difficulty_weights.json').write_text(json.dumps({k:list(map(float,v)) for k,v in weights.items()})); (OUT/'weights_pre2026.json').write_text(json.dumps({k:list(map(float,v)) for k,v in weights.items()},indent=2)+'\n')
    subprocess.run(['/home/rrenaud/.cargo/bin/cargo','build','--release','--offline','--manifest-path',str(TMP/'kq-rs/Cargo.toml')],check=True)
    trainbin=TMP/'train.bin'; write_packed_games(iter(train),str(trainbin)); del train
    evpaths={k:TQ/f'temporal_quality/cache/eval_time20260116_nohold_{k}.bin' for k in ('tourn','competitive','casual')}; ev={k:mat(p,'eval_'+k,0,0) for k,p in evpaths.items()}
    preferred=lgb.Booster(model_file=str(ROOT/'model_experiments/combined_li_qf/qf_200k_symaug_100l_100t.mdl')); res={'cutoff':'2026-01-16','training_games_selected':len(ids),'training_games_found':n_found,'training_ids_sha256':hashlib.sha256(ids.tobytes()).hexdigest(),'inputs':{str(p):sha(p) for p in [table,source,*evpaths.values(),ROOT/'model_experiments/combined_li_qf/qf_200k_symaug_100l_100t.mdl']},'weights':{k:list(map(float,v)) for k,v in weights.items()},'runs':{}}
    for k,(X,y,g) in ev.items():
        p=preferred.predict(X[:,:52],num_threads=12); _,v=game_loss(p,y,g); res['runs'].setdefault('preferred',{})[k]={'mean':float(v.mean()),'n':len(v)}
    for seed in (0,1,2):
        X,y,g=mat(trainbin,'train',0.9,seed); from symmetry import SWAP_PERM_54, SWAP_SIGN_54
        Xs=X[:,SWAP_PERM_54]*SWAP_SIGN_54; X=np.concatenate([X,Xs]); y=np.concatenate([y,1-y]); del Xs,g
        for cols,name in ((52,'base'),(54,'berry')):
            model=lgb.train({'objective':'binary','verbosity':-1,'num_leaves':100,'num_threads':12,'seed':seed},lgb.Dataset(X[:,:cols],label=y),num_boost_round=100)
            if name=='berry' and seed==0: model.save_model(str(OUT/'candidate_seed0.mdl'))
            results={}
            for k,(Xe,ye,ge) in ev.items():
                ids0,a=game_loss(preferred.predict(Xe[:,:52],num_threads=12),ye,ge); ids1,b=game_loss(model.predict(Xe[:,:cols],num_threads=12),ye,ge); assert np.array_equal(ids0,ids1); d=b-a
                results[k]={'mean':float(b.mean()),'delta_vs_preferred':float(d.mean()),'se':float(d.std(ddof=1)/np.sqrt(len(d))),'n':len(d)}
            res['runs'][f'{name}_{seed}']=results; res['elapsed_seconds']=time.time()-t; (OUT/'results.json').write_text(json.dumps(res,indent=2)+'\n'); print(name,seed,results,flush=True)
if __name__=='__main__': main()

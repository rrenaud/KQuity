"""Train base vs positions (52-64) on trainA/trainB, save full-state predictions on val."""
import numpy as np, lightgbm as lgb, sys
D='/tmp/pos'
V=np.load(f'{D}/val_states.npy', mmap_mode='r'); H=np.load(f'{D}/hold_game_ids.npy')
for tr in ['trainA','trainB']:
    X=np.load(f'{D}/{tr}_states.npy', mmap_mode='r'); y=np.load(f'{D}/{tr}_labels.npy')
    keep=~np.isin(np.load(f'{D}/{tr}_game_ids.npy'), H)
    for name,c in [('base',list(range(52))),('pos',list(range(64)))]:
        b=lgb.train(dict(num_leaves=100,objective='binary',verbose=-1,num_threads=4), lgb.Dataset(np.asarray(X[:,c])[keep], y[keep].astype(np.float32)), 100)
        np.save(f'{D}/wpred_{tr}_{name}.npy', b.predict(np.asarray(V[:,c]))); print(tr,name,flush=True)

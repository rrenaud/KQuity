"""Train baseline vs time-since LightGBM variants on kq-materialized .npy files and score holdouts.

Usage: python train_ablations.py DATA_DIR VARIANTS OUT_JSON [TRAIN_PREFIX]
DATA_DIR holds {train,hold,hold26,val}_{states,labels,game_ids,timestamps}.npy (64 columns,
from `kq materialize --time-since`); see README.md. Writes pred_<prefix>_<holdout>_<variant>.npy.
"""
import sys, json, time, numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
D = sys.argv[1]; variants = sys.argv[2].split(','); out = sys.argv[3]; TR = sys.argv[4] if len(sys.argv) > 4 else 'train'
KINDS = ['queen_death', 'warrior_death', 'drone_death', 'gate_flip', 'snail_push', 'berry']
def cols(v):
    base = list(range(52))
    if v == 'base': return base, False
    if v == 'clock': return base, True
    if v == 'ts': return base + list(range(52, 64)), False
    if v == 'ts_clock': return base + list(range(52, 64)), True
    if v.startswith('only_'):
        k = KINDS.index(v[5:]); return base + [52 + k, 58 + k], False
    if v.startswith('drop_'):
        k = KINDS.index(v[5:]); return base + [c for c in range(52, 64) if c not in (52 + k, 58 + k)], False
    raise ValueError(v)
X = np.load(f'{D}/{TR}_states.npy', mmap_mode='r'); y = np.load(f'{D}/{TR}_labels.npy')
g = np.load(f'{D}/{TR}_game_ids.npy'); t = np.load(f'{D}/{TR}_timestamps.npy')
holds = {}
for h in ['hold', 'hold26', 'val']:
    holds[h] = (np.load(f'{D}/{h}_states.npy'), np.load(f'{D}/{h}_labels.npy'), np.load(f'{D}/{h}_timestamps.npy'), np.load(f'{D}/{h}_game_ids.npy'))
excl = np.unique(np.concatenate([holds[h][3] for h in holds]))
keep = ~np.isin(g, excl); print('excluded train rows', (~keep).sum(), flush=True)
res = {}
try: res = json.load(open(out))
except FileNotFoundError: pass
for v in variants:
    c, clock = cols(v); t0 = time.time()
    Xt = np.asarray(X[:, c])[keep]
    if clock: Xt = np.column_stack([Xt, t[keep]])
    ds = lgb.Dataset(Xt, y[keep].astype(np.float32), free_raw_data=True)
    b = lgb.train(dict(num_leaves=100, objective='binary', verbose=-1, num_threads=4), ds, 100)
    del Xt, ds
    r = {}
    for h, (Xh, yh, th, gh) in holds.items():
        xh = Xh[:, c]
        if clock: xh = np.column_stack([xh, th])
        p = np.clip(b.predict(xh), 1e-7, 1 - 1e-7)
        ll = -(yh * np.log(p) + (1 - yh) * np.log(1 - p))
        r[h] = dict(log_loss=float(ll.mean()), brier=float(((p - yh) ** 2).mean()), auc=float(roc_auc_score(yh, p)),
                    ll_by_phase={f'{a}-{z}': float(ll[(th >= a) & (th < z)].mean()) for a, z in [(0, 30), (30, 60), (60, 90), (90, 120), (120, 180), (180, 1e9)]})
        np.save(f'{D}/pred_{TR}_{h}_{v}.npy', p)
    r['gain'] = dict(zip([str(i) for i in c] + (['clock'] if clock else []), b.feature_importance('gain').round(1).tolist()))
    res[v] = r; json.dump(res, open(out, 'w'), indent=1)
    print(v, f"{time.time()-t0:.0f}s", {h: (round(r[h]['log_loss'], 5), round(r[h]['auc'], 4)) for h in holds}, flush=True)

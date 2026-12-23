#!/usr/bin/env python3
"""What does the GRU know that the CatBoost-60 (Nl90) model does not?

Residual r = (2e GRU logit, mean over seeds) - nl90_logit_oof on val: the GRU's correction to the held-out
Nl90 base it was trained on (train_rnn arm 2e). LightGBM regressions of r on half of the val games, R^2 on
the other half, with growing feature sets on top of the 60 Nl90 inputs (features60):
  R60   the 60 inputs only (a residual the base's own inputs explain is GRU error or Nl90 underfit)
  +clk  + clock (ts_{t-1}, log dt, events so far)
  +ev   + event-history counts / 30 s windows / since-last
  +lag  + lagged state (15 s, 30 s)
  +all  + combat windows, upgrade EMAs, gate ratios and net-upgrade features (every history_gbm column)
Top gains are over the non-base columns, i.e. the candidates for the next history_cv ablation.

usage: python state_seq/residual60.py [--gru-tag ne_n200000_step2_2e] [--gru-arm 2e-ne]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, REPO)
from build_data import load_split  # noqa: E402


def main():
    import lightgbm as lgb
    import history_gbm as HG
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default=os.path.join(HERE, 'cache_scale', 'n200000'))
    ap.add_argument('--gru-tag', default='ne_n200000_step2_2e')
    ap.add_argument('--gru-arm', default='2e-ne')
    ap.add_argument('--split', default='val')
    ap.add_argument('--threads', type=int, default=24)
    a = ap.parse_args()
    os.chdir(REPO)
    run = os.path.join(HERE, 'runs', a.gru_tag)
    summ = json.load(open(os.path.join(run, 'summary.json')))
    d = load_split(a.split, ['game_offsets', 'features60', 'nl90_logit_oof', 'labels'], out=a.cache)
    gru = np.mean([np.load(os.path.join(run, f'{x}.npz'))[a.split] for x in summ[a.gru_arm]['runs']], 0)
    base = np.asarray(d['nl90_logit_oof'], np.float64)
    r = gru - base
    off = np.asarray(d['game_offsets'])
    g = np.repeat(np.arange(len(off) - 1), np.diff(off))
    half = (np.random.default_rng(3).random(len(off) - 1) < 0.5)[g]
    X60 = np.asarray(d['features60'], np.float32)
    H, names, _, _, groups = HG.history_features(a.cache, a.split)
    hist6 = {'uplost_ema90_b', 'uplost_ema90_g', 'since_kill_soldier_c_b', 'since_kill_soldier_c_g',
             'since_kill_queen_c_b', 'since_kill_queen_c_g'}
    sets = {'R60': [], '+clk': ['clock'], '+ev': ['clock', 'events'], '+lag': ['clock', 'events', 'lagged'],
            '+all': ['clock', 'events', 'lagged', 'combat', 'ema', 'ratio']}
    out = dict(gru=f'{a.gru_tag}/{a.gru_arm}', split=a.split, residual_sd=float(np.std(r)),
               residual_mean=float(np.mean(r)), arms={})
    print(f'residual {a.gru_tag}/{a.gru_arm} - nl90_oof on {a.split}: mean {np.mean(r):+.4f}, SD {np.std(r):.4f} '
          f'logits; {len(off) - 1} games, fit on {int(half.sum())} states', flush=True)
    for arm, gs in sets.items():
        cols = [c for k in gs for c in groups[k] if names[c] not in hist6]
        X = np.hstack([X60, H[:, cols]])
        fn = [f'f{i}' for i in range(54)] + ['f54_uplost90_b', 'f55_uplost90_g', 'f56_sinceW_b', 'f57_sinceW_g', 'f58_sinceQ_b', 'f59_sinceQ_g'] + \
             [names[c] for c in cols]
        b = lgb.train(dict(objective='regression', num_leaves=63, learning_rate=0.05, num_threads=a.threads,
                           verbose=-1, min_data_in_leaf=200), lgb.Dataset(X[half], r[half], feature_name=fn),
                      num_boost_round=500)
        p = b.predict(X[~half])
        r2 = 1 - np.mean((r[~half] - p) ** 2) / np.var(r[~half])
        imp = b.feature_importance('gain'); imp = imp / imp.sum()
        order = np.argsort(-imp)
        top = [(fn[i], float(imp[i])) for i in order[:20]]
        top_new = [(fn[i], float(imp[i])) for i in order if i >= 60][:15]
        out['arms'][arm] = dict(r2=float(r2), n_features=len(fn), new_gain=float(imp[60:].sum()),
                                top=top, top_new=top_new)
        print(f'{arm:5s} R^2 {r2:.3f} ({len(fn)} features, non-base gain {imp[60:].sum():.1%}); top: '
              + ', '.join(f'{n} {v:.1%}' for n, v in top[:10]), flush=True)
        if top_new:
            print('      top non-base: ' + ', '.join(f'{n} {v:.1%}' for n, v in top_new[:12]), flush=True)
    json.dump(out, open(os.path.join(run, f'residual60_{a.split}.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()

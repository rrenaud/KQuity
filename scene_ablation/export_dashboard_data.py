#!/usr/bin/env python3
"""Export scene-ablation results as JSON files ({rows, meta}) for the results dashboard.

    python scene_ablation/export_dashboard_data.py OUT_DIR

Writes scenes.json, scene_seeds.json, random_drop.json, baselines.json, fpkql_cabinets.json.
All deltas are milli-nats (log loss x 1000), paired by seed: negative = removing the
group lowers late-tournament holdout log loss, i.e. its data hurts.
"""

import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from report import random_curve, expected_random, subset_ll

HERE = os.path.dirname(os.path.abspath(__file__))
K = 1000.0
CODE = open(os.path.abspath(__file__)).read()


def r3(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 3)


def load(name):
    res = json.load(open(os.path.join(HERE, name)))
    runs = list(res['runs'].values())
    base_runs = {r['seed']: r for r in runs if r['kind'] == 'baseline'}
    base = {s: r['log_loss'] for s, r in base_runs.items()}
    hold_ids = [str(g) for g in res['holdout_game_ids']]
    hold_scene = np.array([res['holdout_game_scene'].get(g, '<unknown>') for g in hold_ids])
    per = collections.defaultdict(list)
    for r in runs:
        if r['kind'] == 'drop_group' and r['seed'] in base:
            per[r['name']].append(r)
    return res, runs, base_runs, base, hold_scene, per


def group_rows(res, runs, base_runs, base, hold_scene, per, scene_of):
    xs, means, _ = random_curve(runs, base)
    out = {}
    for g, rs in per.items():
        d = np.array([r['log_loss'] - base[r['seed']] for r in rs]) * K
        in_mask = hold_scene == scene_of(g)
        d_in = [subset_ll(r, in_mask) - subset_ll(base_runs[r['seed']], in_mask) for r in rs]
        d_out = [subset_ll(r, ~in_mask) - subset_ll(base_runs[r['seed']], ~in_mask) for r in rs]
        rand = expected_random(rs[0]['n_games_removed'], xs, means) * K
        out[g] = {
            'train_games': rs[0]['n_games_removed'],
            'holdout_games': int(in_mask.sum()),
            'seeds': len(rs),
            'delta': r3(d.mean()),
            'se': r3(d.std(ddof=1) / np.sqrt(len(d))),
            'rand_delta': r3(rand),
            'excess': r3(d.mean() - rand),
            'd_in': r3(np.mean(d_in) * K) if in_mask.any() else None,
            'd_out': r3(np.mean(d_out) * K),
            'seed_deltas': {r['seed']: r3(v) for r, v in zip(rs, d)},
        }
    return out


def write(out_dir, name, rows, inputs):
    meta = [{'label': 'export_dashboard_data.py', 'value': CODE, 'type': 'code', 'lang': 'python'},
            {'label': 'Input', 'value': ', '.join(inputs)}]
    with open(os.path.join(out_dir, name), 'w') as f:
        json.dump({'rows': rows, 'meta': meta}, f, indent=1)
    print(f'{name}: {len(rows)} rows')


def main():
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)

    # --- scenes ---
    loaded = load('results_scene.json')
    res, runs, base_runs, base, hold_scene, per = loaded
    sc = group_rows(*loaded, scene_of=lambda g: g)
    q = pd.read_csv(os.path.join(HERE, 'group_quality.csv'))
    q = q[q.level == 'scene'].set_index('group')
    scenes = []
    for g, r in sorted(sc.items(), key=lambda kv: kv[1]['excess']):
        row = {'scene': g, **{k: v for k, v in r.items() if k != 'seed_deltas'}}
        for m in ('n_all', 'qf_pass_rate', 'quality_pct', 'logins_mean', 'full_10p'):
            row[m] = r3(q.loc[g, m]) if g in q.index else None
        row['n_all'] = int(row['n_all']) if row['n_all'] is not None else None
        scenes.append(row)
    write(out_dir, 'scenes.json', scenes, ['results_scene.json', 'group_quality.csv'])

    seeds = [{'scene': g, 'seed': int(s), 'delta': v}
             for g, r in sc.items() for s, v in sorted(r['seed_deltas'].items())]
    write(out_dir, 'scene_seeds.json', seeds, ['results_scene.json'])

    by_n = collections.defaultdict(list)
    for r in runs:
        if r['kind'] == 'drop_random' and r['seed'] in base:
            by_n[r['n_games_removed']].append((r['log_loss'] - base[r['seed']]) * K)
    rand = [{'games_dropped': 0, 'mean_delta': 0.0, 'std_delta': 0.0, 'seeds': len(base)}] + [
        {'games_dropped': n, 'mean_delta': r3(np.mean(v)), 'std_delta': r3(np.std(v, ddof=1)),
         'seeds': len(v)} for n, v in sorted(by_n.items())]
    write(out_dir, 'random_drop.json', rand, ['results_scene.json'])

    write(out_dir, 'baselines.json',
          [{'seed': int(s), 'log_loss': round(v, 5), 'train_games': res['n_train_games'],
            'holdout_games': len(res['holdout_game_ids'])} for s, v in sorted(base.items())],
          ['results_scene.json'])

    # --- fpkql by cabinet ---
    loaded = load('results_cabinet_fpkql.json')
    cr = group_rows(*loaded, scene_of=lambda g: g.split('/')[0])
    members = {c for c in loaded[0]['train_counts'] if c.startswith('fpkql/')}
    cabs = []
    for g, r in cr.items():
        parts = set(g.split('+'))
        if parts == members:
            label, kind = 'All of fpkql', 'all'
        elif len(parts) > 1:
            label, kind = 'All except ' + (members - parts).pop().split('/')[1], 'all but one'
        else:
            label, kind = g.split('/')[1] + ' only', 'one cabinet'
        cabs.append({'label': label, 'kind': kind,
                     **{k: v for k, v in r.items() if k not in ('seed_deltas', 'rand_delta', 'excess')}})
    order = {'all': 0, 'all but one': 1, 'one cabinet': 2}
    cabs.sort(key=lambda c: (order[c['kind']], c['delta']))
    write(out_dir, 'fpkql_cabinets.json', cabs, ['results_cabinet_fpkql.json'])


if __name__ == '__main__':
    main()

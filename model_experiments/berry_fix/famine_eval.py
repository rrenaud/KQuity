#!/usr/bin/env python3
"""Evaluate the win-probability models on famine states (berries_avail == 0, i.e. the map is dry).

Two stages, each run from the root of the code tree it needs:
  --stage new     (fixed code)   fixed features; predicts with the previous model, the rebuilt model and
                                 the A/B fixed / fixed_ver seed-0 models; saves rows + the tail game list
  --stage legacy  (pre-fix code) legacy features on the same rows; predicts with the legacy seed-0 model
Rows are all states with rel_ts > 5 s (no dropping) of
  - the three tournament holdouts (both team orientations, as in ab_train.py)
  - the "tail": union-pool games ranked below the training cut of every model (union top 200k, QF top
    200k), holdouts excluded.  Out of sample for the rebuilt model and the A/B arms; the previous
    model's training set is unknown, so it may have seen some tail games.
"""
import argparse
import os
import sys

sys.path.insert(0, os.getcwd())

import numpy as np
import lightgbm as lgb

from event_codec import read_packed_games, materialize_entries, fast_materialize_from_codec
from symmetry import swap_teams
from data_pool import interleave_dedup

D = os.path.expanduser('~/KQ_hivemind_data')
QF = f'{D}/quality_filtered/encoded/all_games.kqg'
LI = f'{D}/logged_in_games/encoded/all_games.kqg'
HOLDOUTS = {
    'tourn_old': f'{D}/late_tournament_games/encoded/all_games.kqg',
    'tourn2026': f'{D}/late_tournament_games_2026/encoded/all_games.kqg',
    'wide2026': f'{D}/late_tournament_games_2026/encoded/wide_gt7teams_last10.kqg',
}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'famine')
AB = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ab')
PREVIOUS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'combined_li_qf/qf_200k_symaug_100l_100t.mdl')
REBUILT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'combined_li_qf/qf_200k_symaug_100l_100t_berryfix.mdl')


def tail_entries(ex: set[int]):
    qf, li = list(read_packed_games(QF)), list(read_packed_games(LI))
    pool = interleave_dedup(qf, li)
    union_top = {g for g, _ in [e for e in pool if e[0] not in ex][:200_000]}
    qf_top = {g for g, _ in [e for e in qf if e[0] not in ex][:200_000]}
    return [e for e in pool if e[0] not in ex and e[0] not in union_top and e[0] not in qf_top], qf


def holdout_rows(name: str, path: str):
    X, y, g, ts = fast_materialize_from_codec(path)
    sx, sy = swap_teams(X, y)
    vid = {gid: d[0] >> 3 for gid, d in read_packed_games(path)}
    g2 = np.concatenate([g, g])
    return (np.concatenate([X, sx]), np.concatenate([y, sy]), g2, np.concatenate([ts, ts]),
            np.array([vid[int(x)] for x in g2], np.uint8))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['new', 'legacy'], required=True)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rows = {n: holdout_rows(n, p) for n, p in HOLDOUTS.items()}
    ex = {int(g) for r in rows.values() for g in np.unique(r[2])}
    tail, qf = tail_entries(ex)
    print(f'{len(tail):,} tail games', flush=True)
    vid = {g: d[0] >> 3 for g, d in tail}
    Xt, yt, gt, tst = materialize_entries(tail, drop_state_probability=0.0)
    rows['tail'] = (Xt, yt, gt, tst, np.array([vid[int(x)] for x in gt], np.uint8))
    for n, r in rows.items():
        print(f'  {n}: {len(r[1]):,} states, {int((r[0][:, 51] == 0).sum()):,} with berries_avail == 0', flush=True)

    out: dict[str, np.ndarray] = {}
    for n, (X, y, g, ts, v) in rows.items():
        out[f'{n}/y'], out[f'{n}/g'], out[f'{n}/ts'], out[f'{n}/vid'] = y, g, ts, v
        out[f'{n}/berries'] = np.rint(X[:, 51] * 70).astype(np.int16)
    if a.stage == 'new':
        models = {'previous': lgb.Booster(model_file=PREVIOUS), 'rebuilt': lgb.Booster(model_file=REBUILT),
                  'fixed': lgb.Booster(model_file=f'{AB}/fixed_seed0.mdl'),
                  'fixed_ver': lgb.Booster(model_file=f'{AB}/fixed_ver_seed0.mdl')}
        for n, (X, y, g, ts, v) in rows.items():
            for arm, m in models.items():
                Xi = np.column_stack([X, v.astype(np.float32)]) if arm == 'fixed_ver' else X
                out[f'{n}/pred/{arm}'] = m.predict(Xi, num_threads=24).astype(np.float32)
            fam = X[:, 51] == 0
            # probe: does the rebuilt model use the feature?  famine rows with the feature set to 35/70
            Xp = X[fam].copy(); Xp[:, 51] = 0.5
            out[f'{n}/probe/rebuilt'] = models['rebuilt'].predict(Xp).astype(np.float32)
            out[f'{n}/probe/previous'] = models['previous'].predict(Xp).astype(np.float32)
        # how much famine did the rebuilt model see in training?
        qf_el = [e for e in qf if e[0] not in ex][:200_000]
        Xtr, _, gtr, _ = materialize_entries(qf_el, drop_state_probability=0.9, seed=42)
        out['train/famine_states'] = np.array([int((Xtr[:, 51] == 0).sum()), len(Xtr)])
        out['train/famine_games'] = np.array([len(np.unique(gtr[Xtr[:, 51] == 0])), len(np.unique(gtr))])
    else:
        m = lgb.Booster(model_file=f'{AB}/legacy_seed0.mdl')
        for n, (X, y, g, ts, v) in rows.items():
            out[f'{n}/pred/legacy'] = m.predict(X, num_threads=24).astype(np.float32)
    np.savez_compressed(os.path.join(OUT, f'{a.stage}.npz'), **out)
    print('done')


if __name__ == '__main__':
    main()

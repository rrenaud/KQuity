#!/usr/bin/env python3
"""Retrain the preferred win-probability model with the fixed berries_avail feature.

Recipe of combined_li_qf/combined_scaling_experiment.py --mode union --source qf --max-games 200000
--drop-prob 0.9 --sym-aug (seed 42, 100 leaves / 100 trees), on the current quality_filtered pool,
excluding every tournament holdout game.  Compares against the previous model evaluated on the
same (fixed) features.  Usage: python rebuild_preferred.py OUT.mdl RESULTS.json
"""
import json
import os
import sys
import time

sys.path.insert(0, os.getcwd())

import numpy as np
import lightgbm as lgb

from event_codec import read_packed_games, materialize_entries, fast_materialize_from_codec
from eval_metrics import compute_standard_metrics, compute_calibration_metrics, compute_kq_metrics
from symmetry import swap_teams

D = os.path.expanduser('~/KQ_hivemind_data')
QF = f'{D}/quality_filtered/encoded/all_games.kqg'
HOLDOUTS = {
    'tourn_old': f'{D}/late_tournament_games/encoded/all_games.kqg',
    'tourn2026': f'{D}/late_tournament_games_2026/encoded/all_games.kqg',
    'wide2026': f'{D}/late_tournament_games_2026/encoded/wide_gt7teams_last10.kqg',
}
OLD_MODEL = 'model_experiments/combined_li_qf/qf_200k_symaug_100l_100t.mdl'
PARAM = dict(num_leaves=100, objective='binary', metric='binary_logloss', boosting='gbdt', verbose=-1, num_threads=24)


def main() -> None:
    out_mdl, out_json = sys.argv[1:3]
    ho = {}
    for name, path in HOLDOUTS.items():
        X, y, g, ts = fast_materialize_from_codec(path)
        sx, sy = swap_teams(X, y)
        ho[name] = (np.concatenate([X, sx]), np.concatenate([y, sy]), np.concatenate([g, g]))
    exclude = {int(g) for _, _, gg in ho.values() for g in np.unique(gg)}
    qf = [(g, d) for g, d in read_packed_games(QF) if g not in exclude][:200_000]
    t0 = time.time()
    X, y, gids, _ = materialize_entries(qf, drop_state_probability=0.9, seed=42)
    sx, sy = swap_teams(X, y)
    X, y = np.concatenate([X, sx]), np.concatenate([y, sy])
    print(f'{len(np.unique(gids)):,} games, {len(y):,} sym-augmented states, materialized in {time.time() - t0:.0f}s', flush=True)
    t0 = time.time()
    model = lgb.train(PARAM, lgb.Dataset(X, y), num_boost_round=100)
    model.save_model(out_mdl)
    print(f'trained in {time.time() - t0:.0f}s -> {out_mdl}', flush=True)
    old = lgb.Booster(model_file=OLD_MODEL)
    res: dict = {'n_games': int(len(np.unique(gids))), 'n_train_states': int(len(y))}
    for name, (Xh, yh, _) in ho.items():
        res[name] = {}
        for label, m in (('previous model, fixed features', old), ('rebuilt model', model)):
            p = m.predict(Xh)
            res[name][label] = {'standard': compute_standard_metrics(p, yh.astype(np.float64)),
                                'ece': compute_calibration_metrics(p, yh.astype(np.float64))['ece'],
                                'kq': compute_kq_metrics(m, Xh, yh.astype(np.float64))}
            s = res[name][label]['standard']
            print(f'{name:10s} {label:32s} logloss {s["log_loss"]:.4f} acc {s["accuracy"]:.4f} auc {s["auc_roc"]:.4f} '
                  f'ece {res[name][label]["ece"]:.4f} egg_inv {res[name][label]["kq"]["egg_inversion_rate"]:.4f} '
                  f'sym_dev {res[name][label]["kq"]["symmetry_deviation"]:.4f}', flush=True)
    json.dump(res, open(out_json, 'w'), indent=1)


if __name__ == '__main__':
    main()

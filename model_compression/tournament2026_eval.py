#!/usr/bin/env python3
"""Ren-pruned students vs the teacher on all 2026 tournament games after the teacher's cutoff.

Extends holdout_eval.py (same students, same scoring, same game-level paired bootstrap) with
larger tournament holdouts built from game.csv: every game with a tournament_match_id and
game id > CUTOFF (1,718,882, the teacher's newest training game; 2026-01-15), split at
2026-07-01 into H1 and H2. Games must be in the quality-filtered .kqg to have encoded events
(~96% are; the rest failed the quality filter or encoding), and seed-0 Ren fit games are
excluded.

    python model_compression/tournament2026_eval.py holdout
    python model_compression/tournament2026_eval.py analyze

Writes model_compression/tournament2026_game_ids_{h1,h2}.txt and
model_compression/results_tournament2026_eval.json.
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model_compression import forest_codec as fc  # noqa: E402
from model_compression import harness as H  # noqa: E402
from model_compression import holdout_eval as HE  # noqa: E402

GAME_CSV = os.path.join(os.environ.get('KQ_DATA', '/home/user/KQ_hivemind_data'), 'unfiltered_partitioned/game.csv')
SPLIT = '2026-07-01'
NAMES = ('tour2026_h1', 'tour2026_h2')


def ids_file(h: str) -> str:
    return os.path.join(HE.HERE, f'tournament2026_game_ids_{h}.txt')


def select(seed: int) -> dict[str, np.ndarray]:
    from packed_games import read_game_ids
    g = pd.read_csv(GAME_CSV, usecols=['id', 'start_time', 'tournament_match_id'])
    g = g[g.tournament_match_id.notna() & (g.id > HE.CUTOFF)]
    t = pd.to_datetime(g.start_time, utc=True, format='mixed')
    qf = read_game_ids(H.QF)
    fit = np.unique(np.load(os.path.join(HE.CACHE, f'data_seed{seed}_g6000_s1000000.npz'))['fit_g'])
    out = {}
    for h, mask in (('h1', t < pd.Timestamp(SPLIT, tz='UTC')), ('h2', t >= pd.Timestamp(SPLIT, tz='UTC'))):
        ids = g.id.values[mask.values]
        keep = np.sort(ids[np.isin(ids, qf) & ~np.isin(ids, fit)])
        print(f'{h}: {len(ids)} tournament games; {int(np.isin(ids, qf).sum())} encoded; '
              f'{int(np.isin(ids, fit).sum())} in fit set; holdout {len(keep)}')
        np.savetxt(ids_file(h), keep, fmt='%d')
        out[f'tour2026_{h}'] = keep
    return out


def holdout(seed: int) -> None:
    import lightgbm as lgb
    from event_codec import read_packed_games
    sets = select(seed)
    want = {int(x): k for k, v in sets.items() for x in v}
    bst = lgb.Booster(model_file=H.MODEL)
    trees = fc.parse_lgb_model(H.MODEL)
    nl = np.array([len(t.leaf_value) for t in trees])
    offset = np.concatenate([[0], np.cumsum(nl)[:-1]])
    models = HE.load_models()
    bufs = {k: [] for k in sets}
    parts = {k: [] for k in sets}
    stats = {k: [0, 0.0] for k in sets}
    t0 = time.time()

    def flush(k):
        if bufs[k]:
            d, nv, e = HE.score_chunk(bst, offset, models, bufs[k], 0.0, seed + len(parts[k]), 1)
            parts[k].append(d); stats[k][0] += nv; stats[k][1] = max(stats[k][1], e)
            bufs[k].clear()
    for gid, data in read_packed_games(H.QF):
        k = want.get(gid)
        if k is None:
            continue
        bufs[k].append((gid, data))
        if len(bufs[k]) >= 2000:
            flush(k)
            print(f'  {k}: {sum(len(np.unique(p["g"])) for p in parts[k])} games ({time.time() - t0:.0f}s)')
    for k in sets:
        flush(k)
        out = {c: np.concatenate([p[c] for p in parts[k]]) for c in parts[k][0]}
        print(f'{k}: {len(np.unique(out["g"]))} games, {len(out["y"]):,} sym-aug states; decoded-bytes check '
              f'on {stats[k][0]:,} rows x {len(models)} students, max |dz| = {stats[k][1]:.1e}')
        np.savez(os.path.join(HE.CACHE, f'holdout_{k}.npz'), n_verified=stats[k][0], max_err=stats[k][1], **out)
    # combined H1+H2
    d1, d2 = (np.load(os.path.join(HE.CACHE, f'holdout_{k}.npz')) for k in NAMES)
    comb = {c: np.concatenate([d1[c], d2[c]]) for c in d1.files if c not in ('n_verified', 'max_err')}
    np.savez(os.path.join(HE.CACHE, 'holdout_tour2026_all.npz'), n_verified=int(d1['n_verified'] + d2['n_verified']),
             max_err=max(float(d1['max_err']), float(d2['max_err'])), **comb)


def analyze(n_boot: int, seed: int, auc_states: int) -> None:
    # Reuse holdout_eval.analyze on our holdouts; it writes results_holdout_eval.json into HE.HERE,
    # so point that at a temp dir and move the file.
    tmp = tempfile.mkdtemp()
    here, hold = HE.HERE, HE.HOLDOUTS
    HE.HERE, HE.HOLDOUTS = tmp, ['tour2026_h2', 'tour2026_all']
    try:
        HE.analyze(n_boot, seed, auc_states)
    finally:
        HE.HERE, HE.HOLDOUTS = here, hold
    dst = os.path.join(here, 'results_tournament2026_eval.json')
    shutil.move(os.path.join(tmp, 'results_holdout_eval.json'), dst)
    res = json.load(open(dst))
    res['split_date'] = SPLIT
    json.dump(res, open(dst, 'w'), indent=1)
    print('wrote', dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['holdout', 'analyze'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--auc-states', type=int, default=2_000_000)
    a = ap.parse_args()
    holdout(a.seed) if a.cmd == 'holdout' else analyze(a.n_boot, a.seed, a.auc_states)


if __name__ == '__main__':
    main()

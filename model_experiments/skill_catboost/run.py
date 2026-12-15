#!/usr/bin/env python3
"""Skill-augmented CatBoost-54 win model + martingale checks. Self-contained: runs in a fresh clone
(Claude Code web) from the data bundle fetched by fetch_data.sh. See IMPLEMENTATION.md.

    bash model_experiments/skill_catboost/fetch_data.sh
    python model_experiments/skill_catboost/run.py --check          # parity: pref599 reproduces 0.508112
    python model_experiments/skill_catboost/run.py --models cb54,cb56,cb58

Recipe = models/catboost_599: the 182,447 pre-2026-01-16 quality-ranked games, 10% of states,
54 berry features with catboost_599's frozen weights, team-swap augmentation, 10% of games (rng 42)
held out for early stopping, CatBoost depth 7, lr .05, <=600 trees. Pregame skill features come from
KQTrueSkill's production pregame replay (pregame_ratings.parquet, player ids removed); all of a
model's skill features are NaN on a random --dropout share of training games (rng 7) and on unrated
games, so the model also works without ratings.

Outputs in --out: <model>_seed<seed>.cbm, preds_<set>.npz, results.json.
"""
from __future__ import annotations

import argparse, json, multiprocessing as mp, os, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import fast_materialize  # noqa: E402
from event_codec import materialize_entries  # noqa: E402
from packed_games import read_packed_games  # noqa: E402
from symmetry import SWAP_PERM_54, SWAP_SIGN_54  # noqa: E402

PREF = ROOT / 'models/catboost_599'
# catboost_599 needs the exact weights it was trained with, not the repo's berry_difficulty_weights.json.
fast_materialize.BERRY_DIFFICULTY_WEIGHTS[:] = fast_materialize._load_berry_difficulty(str(PREF / 'berry_weights.json'))

DATA = Path(os.environ.get('KQ_SKILL_DATA', ROOT / 'data/skill_catboost'))
EVALS = ['tourn', 'competitive', 'casual', 'late_tourn26_wide']
SLOTS = [f'{s}_{r}' for s in ('blue', 'gold') for r in ('queen', 'drone1', 'drone2', 'drone3', 'drone4')]

# Pregame features: name -> how a blue/gold team swap transforms it ('neg', 'same', or the partner column).
SWAP = {'skill_logit_blue': 'neg', 'known_seats': 'same', 'lobby_mu': 'same', 'lobby_sigma': 'same',
        'blue_mu': 'gold_mu', 'gold_mu': 'blue_mu', 'side_logit_blue': 'neg'}
MODELS = {
    'cb54': [],
    'cb56': ['skill_logit_blue', 'known_seats'],
    'cb58': ['skill_logit_blue', 'known_seats', 'lobby_mu', 'lobby_sigma'],
    'cb58t': ['skill_logit_blue', 'known_seats', 'blue_mu', 'gold_mu'],
}


def progress(step, total, msg):
    p = os.environ.get('CW_JOB_PROGRESS')
    if p:
        with open(p, 'a') as f:
            f.write(json.dumps({'t': time.time(), 'step': step, 'total': total, 'msg': msg}) + '\n')
    print(f'[{step}/{total}] {msg}', flush=True)


def ratings_table() -> pd.DataFrame:
    rt = pd.read_parquet(DATA / 'pregame_ratings.parquet').set_index('game_id')
    anon = rt[[f'{s}_anon' for s in SLOTS]].to_numpy(bool)
    mu = rt[[f'{s}_mu' for s in SLOTS]].to_numpy(float)
    sig = rt[[f'{s}_sigma' for s in SLOTS]].to_numpy(float)
    known_mu = np.where(anon, np.nan, mu)
    rt['known_seats'] = 10 - anon.sum(1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)  # all-NaN rows: no known seat
        rt['lobby_mu'] = np.nanmean(known_mu, 1)          # NaN when no seat is known
        rt['blue_mu'] = np.nanmean(known_mu[:, :5], 1)
        rt['gold_mu'] = np.nanmean(known_mu[:, 5:], 1)
    rt['lobby_sigma'] = sig.mean(1)
    return rt


def _mat_chunk(args):
    chunk, drop, seed = args
    X, y, g, _ = materialize_entries(chunk, drop_state_probability=drop, seed=seed, berry_difficulty=True)
    return X, y, g


def materialize(path: Path, drop: float, seed: int, limit: int | None = None, procs: int | None = None):
    """54-feature states (Python path, catboost_599 weights), parallel over game chunks."""
    entries = list(read_packed_games(str(path)))[:limit]
    n = max(1, min(procs or os.cpu_count() or 1, len(entries)))
    size = -(-len(entries) // (n * 4))
    chunks = [(entries[i:i + size], drop, seed * 100003 + i) for i in range(0, len(entries), size)]
    with mp.get_context('fork').Pool(n) as pool:
        parts = pool.map(_mat_chunk, chunks)
    X, y, g = (np.concatenate([p[k] for p in parts]) for k in range(3))
    return X, y.astype(np.float32), g


def game_loss(p, y, g):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    ll = -(y * np.log(p) + (1 - y) * np.log1p(-p))
    ids, inv = np.unique(g, return_inverse=True)
    return ids, np.bincount(inv, weights=ll) / np.bincount(inv)


def games_of(p, y, g):
    """[(gid, p_path, outcome)]: a game's states are contiguous and in time order."""
    starts = np.r_[0, np.flatnonzero(np.diff(g)) + 1, len(g)]
    return [(g[a], p[a:b], y[a]) for a, b in zip(starts[:-1], starts[1:])]


def martingale(games, B=1000):
    """R = sum (dp)^2 / sum p0(1-p0) (last step to the outcome; 1 = martingale) with a game bootstrap
    CI, binned drift E[dp | p], linear drift slope on p - .5 (negative = reversion to 50%), lag-1 corr."""
    qv = np.array([np.sum(np.diff(np.r_[p, y]) ** 2) for _, p, y in games])
    den = np.array([p[0] * (1 - p[0]) for _, p, _ in games])
    idx = np.random.default_rng(0).integers(0, len(games), (B, len(games)))
    rb = qv[idx].sum(1) / den[idx].sum(1)
    P = np.concatenate([np.r_[p, y][:-1] for _, p, y in games])
    D = np.concatenate([np.diff(np.r_[p, y]) for _, p, y in games])
    bins = np.linspace(0, 1, 21)
    k = np.clip(np.digitize(P, bins) - 1, 0, 19)
    drift = [(float((bins[i] + bins[i + 1]) / 2), float(D[k == i].mean()), float(D[k == i].std() / np.sqrt((k == i).sum())), int((k == i).sum()))
             for i in range(20) if (k == i).sum() >= 2000]
    worst = max(drift, key=lambda t: abs(t[1])) if drift else (np.nan, np.nan, np.nan, 0)
    a = np.concatenate([np.diff(p)[:-1] for _, p, _ in games if len(p) > 2])
    b = np.concatenate([np.diff(p)[1:] for _, p, _ in games if len(p) > 2])
    return {'R': float(qv.sum() / den.sum()), 'R_lo': float(np.percentile(rb, 2.5)), 'R_hi': float(np.percentile(rb, 97.5)),
            'max_abs_drift': worst[1], 'max_drift_p': worst[0], 'max_drift_z': worst[1] / worst[2],
            'drift_slope': float(np.polyfit(P - .5, D, 1)[0]), 'lag1_corr': float(np.corrcoef(a, b)[0, 1]),
            'drift_bins': drift, 'games': len(games)}


def pregame(rt, g, feats):
    return rt.reindex(g)[feats].to_numpy(np.float32) if feats else np.zeros((len(g), 0), np.float32)


def augment(X, y, S, feats):
    S2 = S.copy()
    for j, f in enumerate(feats):
        rule = SWAP[f]
        if rule == 'neg':
            S2[:, j] = -S[:, j]
        elif rule != 'same':
            S2[:, j] = S[:, feats.index(rule)]
    return np.concatenate([X, X[:, SWAP_PERM_54] * SWAP_SIGN_54]), np.concatenate([y, 1 - y]), np.concatenate([S, S2])


def check(limit):
    """pref599 scored on the fresh tournament holdout through this file's Python materialization."""
    from catboost import CatBoostClassifier
    X, y, g = materialize(DATA / 'eval2026_tourn.kqg', 0, 0, limit)
    m = CatBoostClassifier().load_model(str(PREF / 'model.cbm'))
    _, l = game_loss(m.predict_proba(X)[:, 1], y, g)
    ref = json.loads((PREF / 'evaluation.json').read_text())['results']['tourn']['loss']
    print(f'pref599 tourn per-game loss {l.mean():.6f} on {len(l):,} games (recorded {ref:.6f} on 10,168 with the Rust materializer)')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--models', default='cb54,cb56', help=f'comma list of {sorted(MODELS)}')
    ap.add_argument('--seed', type=int, default=0, help='state sampling + CatBoost seed')
    ap.add_argument('--rounds', type=int, default=600)
    ap.add_argument('--threads', type=int, default=os.cpu_count())
    ap.add_argument('--dropout', type=float, default=.5)
    ap.add_argument('--limit', type=int, help='first N games of every file (smoke test)')
    ap.add_argument('--check', action='store_true', help='only the pref599 parity check')
    ap.add_argument('--out', default=str(HERE / 'out'))
    a = ap.parse_args()
    if a.check:
        return check(a.limit)
    from catboost import CatBoostClassifier
    names = a.models.split(',')
    OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
    T = len(names) + 3; t0 = time.time()
    rt = ratings_table()

    progress(0, T, 'materializing training states')
    X, y, g = materialize(DATA / 'train_pre2026.kqg', .9, a.seed, a.limit)
    ids = np.unique(g)
    val = np.isin(g, ids[np.random.default_rng(42).random(len(ids)) < .1])
    hide = np.isin(g, ids[np.random.default_rng(7).random(len(ids)) < a.dropout])
    print(f'{len(y):,} states, {len(ids):,} games, rated games {np.isin(ids, rt.index).mean():.3f} ({time.time() - t0:.0f}s)', flush=True)

    models, res = {}, {'args': vars(a), 'iters': {}, 'importance': {}, 'sets': {}}
    for i, name in enumerate(names):
        feats = MODELS[name]
        S = pregame(rt, g, feats); S[hide] = np.nan
        Xt, yt, St = augment(X[~val], y[~val], S[~val], feats)
        Xv, yv, Sv = augment(X[val], y[val], S[val], feats)
        progress(1 + i, T, f'training {name} ({54 + len(feats)} features) on {len(yt):,} states')
        m = CatBoostClassifier(iterations=a.rounds, depth=7, learning_rate=.05, loss_function='Logloss', thread_count=a.threads,
                               random_seed=a.seed, allow_writing_files=False, early_stopping_rounds=40)
        m.fit(np.hstack([Xt, St]), yt, eval_set=(np.hstack([Xv, Sv]), yv), verbose=100)
        m.save_model(str(OUT / f'{name}_seed{a.seed}.cbm'))
        models[name] = m
        res['iters'][name] = int(m.best_iteration_)
        res['importance'][name] = dict(zip(feats, map(float, m.get_feature_importance()[54:])))
        del Xt, yt, St, Xv, yv, Sv
    del X, y, g
    models['pref599'] = CatBoostClassifier().load_model(str(PREF / 'model.cbm'))

    progress(T - 2, T, 'scoring holdouts')
    for set_name in EVALS:
        xe, ye, ge = materialize(DATA / f'eval2026_{set_name}.kqg', 0, 0, a.limit)
        preds = {}
        for name, m in models.items():
            feats = MODELS.get(name, [])
            preds[name] = m.predict_proba(np.hstack([xe, pregame(rt, ge, feats)]))[:, 1]
            if feats:
                preds[name + '_hidden'] = m.predict_proba(np.hstack([xe, np.full((len(ge), len(feats)), np.nan, np.float32)]))[:, 1]
        np.savez_compressed(OUT / f'preds_{set_name}.npz', y=ye, g=ge, **preds)
        gid, base = game_loss(preds['pref599'], ye, ge)
        rated = np.isin(gid, rt.index)
        lob = rt.reindex(gid)['lobby_mu'].to_numpy()
        terc = np.nanpercentile(lob, [33.3, 66.7]) if np.isfinite(lob).sum() > 300 else None
        r = {'games': int(len(gid)), 'rated_games': int(rated.sum()), 'models': {}}
        for name, p in preds.items():
            _, l = game_loss(p, ye, ge); d = l - base
            row = {'loss': float(l.mean())}
            for sl, mask in (('all', np.ones_like(rated)), ('rated', rated), ('unrated', ~rated)):
                if mask.sum() > 1:
                    row[f'd_{sl}'] = float(d[mask].mean()); row[f'se_{sl}'] = float(d[mask].std(ddof=1) / np.sqrt(mask.sum()))
            games = games_of(p, ye, ge)
            row['mart_all'] = martingale(games)
            if rated.sum() > 200:
                row['mart_rated'] = martingale([x for x, k in zip(games, rated) if k])
            if terc is not None:  # R by lobby level among rated games: does volatility mismatch track lobby skill?
                for t, (lo, hi) in enumerate([(-np.inf, terc[0]), (terc[0], terc[1]), (terc[1], np.inf)]):
                    sel = [x for x, v in zip(games, lob) if lo <= v < hi]
                    if len(sel) > 200:
                        row[f'mart_lobby_t{t}'] = {k: v for k, v in martingale(sel).items() if k != 'drift_bins'}
            r['models'][name] = row
            mm = row['mart_all']
            print(f"{set_name:18s} {name:14s} loss {row['loss']:.6f} d {row['d_all']:+.6f}±{row['se_all']:.6f} "
                  f"d_rated {row.get('d_rated', np.nan):+.6f} R {mm['R']:.3f} [{mm['R_lo']:.3f},{mm['R_hi']:.3f}] "
                  f"slope {mm['drift_slope']:+.5f} lag1 {mm['lag1_corr']:+.4f} "
                  + ' '.join(f"R_t{t} {row[f'mart_lobby_t{t}']['R']:.3f}" for t in range(3) if f'mart_lobby_t{t}' in row), flush=True)
        res['sets'][set_name] = r
        (OUT / 'results.json').write_text(json.dumps(res, indent=1) + '\n')
    progress(T, T, f'done ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()

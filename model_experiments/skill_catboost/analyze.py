#!/usr/bin/env python3
"""Cross-seed summary of run.py outputs, plus binned drift by lobby-skill tercile (IMPLEMENTATION.md Tasks 2-4).

    python model_experiments/skill_catboost/analyze.py out/seed0 out/seed1 out/seed2 > summary.md

Reads each seed directory's results.json and preds_<set>.npz, and pregame_ratings.parquet.
- Delta log loss vs pref599 and paired vs cb56 (per-game, game-level SE), mean and spread over seeds.
- R by lobby_mu tercile among rated games (from results.json), mean over seeds.
- Binned drift E[dp | p] near 50% (p in .40-.50 and .50-.60) and drift slope per tercile, from the preds.
"""
from __future__ import annotations

import json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import DATA, EVALS, game_loss, games_of, ratings_table  # noqa: E402

SETS = EVALS
NAMES = ['cb54', 'cb56', 'cb58', 'cb58t', 'cb56_hidden', 'cb58_hidden', 'cb58t_hidden']


def per_game(npz):
    d = np.load(npz)
    y, g = d['y'], d['g']
    out = {}
    for k in d.files:
        if k in ('y', 'g'):
            continue
        gid, l = game_loss(d[k], y, g)
        out[k] = l
    return gid, out, d


def tercile_drift(p, y, g, lob):
    """Per tercile of lobby_mu (rated games): drift in the .40-.50 / .50-.60 bins (x1e-4), slope, step counts."""
    games = games_of(p, y, g)
    finite = np.isfinite(lob)
    terc = np.nanpercentile(lob, [33.3, 66.7])
    res = []
    for lo, hi in [(-np.inf, terc[0]), (terc[0], terc[1]), (terc[1], np.inf)]:
        sel = [x for x, v, f in zip(games, lob, finite) if f and lo <= v < hi]
        P = np.concatenate([np.r_[pp, yy][:-1] for _, pp, yy in sel])
        D = np.concatenate([np.diff(np.r_[pp, yy]) for _, pp, yy in sel])
        a, b = (P >= .4) & (P < .5), (P >= .5) & (P < .6)
        se = lambda m: D[m].std() / np.sqrt(m.sum())
        res.append({'games': len(sel), 'lo_bin': 1e4 * D[a].mean(), 'lo_se': 1e4 * se(a), 'hi_bin': 1e4 * D[b].mean(),
                    'hi_se': 1e4 * se(b), 'slope': float(np.polyfit(P - .5, D, 1)[0])})
    return res


def fmt(xs, nd=4, scale=1.0):
    xs = np.asarray(xs) * scale
    return f'{xs.mean():+.{nd}f} ({xs.min():+.{nd}f}..{xs.max():+.{nd}f})'


def main():
    dirs = [Path(x) for x in sys.argv[1:]]
    rt = ratings_table()
    R = [json.loads((d / 'results.json').read_text()) for d in dirs]
    print(f'# Cross-seed summary ({len(dirs)} seeds: {", ".join(d.name for d in dirs)})\n')
    print('best iterations:', {n: [r['iters'].get(n) for r in R] for n in R[0]['iters']}, '\n')
    print('importance (pregame features):', {n: {f: round(float(np.mean([r['importance'][n][f] for r in R])), 2) for f in R[0]['importance'][n]}
                                            for n in R[0]['importance'] if R[0]['importance'][n]}, '\n')

    for s in SETS:
        loaded = [per_game(d / f'preds_{s}.npz') for d in dirs]
        gid = loaded[0][0]
        rated = np.isin(gid, rt.index)
        lob = rt.reindex(gid)['lobby_mu'].to_numpy()
        base = loaded[0][1]['pref599']
        print(f'## {s}: {len(gid):,} games, {rated.sum():,} rated; pref599 loss {base.mean():.6f}\n')
        print('| model | Δ vs pref599 all: mean (min..max) | SE | Δ rated | SE rated | Δ vs cb56 all | SE | Δ vs cb56 rated | SE |')
        print('|---|---|---:|---|---:|---|---:|---|---:|')
        for n in NAMES:
            if n not in loaded[0][1]:
                continue
            da = [L[n] - base for _, L, _ in loaded]
            dc = [L[n] - L['cb56'] for _, L, _ in loaded]
            se = lambda d, m: np.mean([x[m].std(ddof=1) / np.sqrt(m.sum()) for x in d])
            al = np.ones_like(rated)
            row = [n, fmt([x.mean() for x in da]), f'{se(da, al):.4f}', fmt([x[rated].mean() for x in da]), f'{se(da, rated):.4f}']
            if n == 'cb56':
                row += ['', '', '', '']
            else:
                row += [fmt([x.mean() for x in dc]), f'{se(dc, al):.4f}', fmt([x[rated].mean() for x in dc]), f'{se(dc, rated):.4f}']
            print('| ' + ' | '.join(row) + ' |')
        print()
        # martingale summary
        print('| model | R all | R rated | R t0 (low lobby) | R t1 | R t2 (high lobby) | slope | lag1 |')
        print('|---|---|---|---|---|---|---|---|')
        for n in ['pref599'] + NAMES:
            rows = [r['sets'][s]['models'].get(n) for r in R]
            if rows[0] is None:
                continue
            g = lambda k, sub='R': np.mean([x[k][sub] for x in rows]) if k in rows[0] else np.nan
            cells = [f"{g('mart_all'):.3f} [{rows[0]['mart_all']['R_lo']:.3f},{rows[0]['mart_all']['R_hi']:.3f}]", f"{g('mart_rated'):.3f}"]
            for t in range(3):
                k = f'mart_lobby_t{t}'
                cells.append(f"{g(k):.3f} [{rows[0][k]['R_lo']:.3f},{rows[0][k]['R_hi']:.3f}]" if k in rows[0] else '')
            cells += [f"{g('mart_all', 'drift_slope'):+.5f}", f"{g('mart_all', 'lag1_corr'):+.4f}"]
            print(f'| {n} | ' + ' | '.join(cells) + ' |')
        print('\n(R means over seeds; CIs are seed 0\'s game bootstrap.)\n')
        if rated.sum() > 300:
            print('Binned drift by lobby_mu tercile (rated games, x1e-4, seed-mean; SE from seed 0):\n')
            print('| model | tercile | games | drift p .40-.50 | drift p .50-.60 | slope |')
            print('|---|---|---:|---|---|---|')
            for n in ['pref599', 'cb54', 'cb56', 'cb58', 'cb58t']:
                if n not in loaded[0][2].files:
                    continue
                src = loaded[:1] if n == 'pref599' else loaded  # pref599 is the same model in every seed dir
                per = [tercile_drift(L[2][n], L[2]['y'], L[2]['g'], lob) for L in src]
                for t in range(3):
                    v = lambda k: np.mean([x[t][k] for x in per])
                    print(f"| {n} | t{t} | {per[0][t]['games']} | {v('lo_bin'):+.1f} ± {per[0][t]['lo_se']:.1f} | "
                          f"{v('hi_bin'):+.1f} ± {per[0][t]['hi_se']:.1f} | {v('slope'):+.5f} |")
            print()


if __name__ == '__main__':
    main()

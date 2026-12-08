#!/usr/bin/env python3
"""Progressive (rolling-origin) KQTrueSkill pregame ratings: no hindsight in the rater's settings.

kqtrueskill_pregame.py uses KQTrueSkill's fixed production settings, which were chosen
looking at 2023+ results. Here, as in KQTrueSkill's scripts/progressive.py, each half-year
uses the Weng-Lin settings with the lowest log loss over the preceding --tune-days, so a
game's pregame rating depends only on earlier games and on settings chosen from earlier games.

Grid: KQTrueSkill's "Weng-Lin, queen/drone split" grid (kqtrueskill/grids.py FULL) plus
partial_weight in {0.5, 1}. The team-roles terms (b_wtime etc.) stay at 0: they are computed
from the game's own event log, which would leak the result into a pregame feature.

Needs KQTrueSkill's Rust kernel (kqfast) for the grid search: `pip wheel fast/` in the checkout,
then install the wheel.

    python player_ratings/kqtrueskill_progressive.py --kqtrueskill ../KQTrueSkill
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kqtrueskill_pregame import replay, report, setup_kqtrueskill  # noqa: E402

FIRST_PERIOD = '2021-01-01'
LAST_PERIOD = '2027-01-01'


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--kqtrueskill', default='../KQTrueSkill')
    ap.add_argument('--tune-days', type=int, default=365)
    ap.add_argument('--out', default='player_ratings/pregame_ratings_progressive.parquet')
    args = ap.parse_args()

    setup_kqtrueskill(args.kqtrueskill)
    from kqtrueskill import fast
    from kqtrueskill.grids import FULL
    from kqtrueskill.harness import expand_grid, log_loss, run_configs
    from kqtrueskill.stream import load_stream
    if not fast.available('WengLin'):
        sys.exit('KQTrueSkill Rust kernel (kqfast) is not built; see the docstring')

    t0 = time.time()
    games, _ = load_stream()
    grid = dict(next(g for label, _, g in FULL if label == 'Weng-Lin, queen/drone split'))
    grid['partial_weight'] = [0.5, 1.0]
    configs = expand_grid(grid)
    print(f'{len(games):,} games, {len(configs):,} configs')

    (_, preds), = run_configs([('WengLin', configs, games)])
    y = np.array([g.blue_won for g in games], float)
    t = pd.DatetimeIndex([g.start for g in games])
    hm_era = np.array([g.source != 'legacy' for g in games])
    losses = np.stack([log_loss(row, y) for row in preds])
    del preds
    print(f'grid ran in {time.time() - t0:.0f}s')

    starts = pd.date_range(FIRST_PERIOD, LAST_PERIOD, freq='6MS', tz='UTC')
    periods = []
    for start, end in zip(starts[:-1], starts[1:]):
        tune = (t >= start - pd.Timedelta(days=args.tune_days)) & (t < start) & hm_era
        label = f'{start.year}H{1 if start.month < 7 else 2}'
        if not tune.any():
            if periods:  # nothing to tune on (2021H2: no games in the COVID year): keep the last choice
                periods.append((label, start, end, periods[-1][3]))
                print(f'  {label}: no games to tune on, keeping {periods[-2][0]} settings')
            continue
        k = int(np.argmin(losses[:, tune].mean(1)))
        periods.append((label, start, end, configs[k]))
        print(f'  {label}: tuned on {tune.sum():,} games, LL {losses[k, tune].mean():.4f} bits: {configs[k]}')
    # Games before the first tuned period use its settings (there are only a few hundred).
    periods[0] = (periods[0][0], pd.Timestamp('1970-01-01', tz='UTC'), periods[0][2], periods[0][3])

    replays = {}
    for _, _, _, cfg in periods:
        key = json.dumps(cfg, sort_keys=True)
        if key not in replays:
            replays[key] = replay(games, cfg).set_index('game_id')
    print(f'{len(replays)} distinct settings replayed ({time.time() - t0:.0f}s)')

    parts = []
    for label, start, end, cfg in periods:
        df = replays[json.dumps(cfg, sort_keys=True)]
        part = df[(df['start'] >= start) & (df['start'] < end)].copy()
        part['period'] = label
        part['params'] = json.dumps(cfg, sort_keys=True)
        parts.append(part)
    out = pd.concat(parts).reset_index()
    out.to_parquet(args.out, index=False)
    print(f'wrote {len(out):,} games to {args.out}')
    report(out)


if __name__ == '__main__':
    main()

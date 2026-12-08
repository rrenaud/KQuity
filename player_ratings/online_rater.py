#!/usr/bin/env python3
"""A self-contained online player rater for KQuity, learned on the fly from HiveMind logins.

No external rating pipeline: one pass over every game with at least one logged-in seat, in
time order. Each game is first predicted from the current ratings (that pregame logit is the
feature the win-probability model sees), then the ratings are updated from the result.

Model (Elo as online logistic regression, natural-log units, like KQTrueSkill's Elo):
    logit P(blue wins) = sum(blue seat ratings) - sum(gold seat ratings)
    after the game, each seat's rating += sign * k_seat * w_game * (blue_won - p)

  - Ratings are per (user, role), role = queen or drone (positions 1/2 are the queens).
  - A seat nobody logged in to is its cabinet's unknown player for that role, one rating
    per (cabinet, role), learning at anon_mult times the normal rate.
  - w_game = (logged-in seats / 10) ** login_power: games with fewer known seats say less
    about each known player.

The settings are themselves chosen on the fly: every config of a small grid runs in the same
pass (ratings are a [keys x configs] matrix), and each half-year uses the config with the
lowest log loss over the preceding --tune-days. So a game's feature depends only on earlier games.

Inputs: unfiltered_partitioned/usergame.csv (seat logins) and unfiltered_partitioned/game.csv
(start time, winner, cabinet).

    python player_ratings/online_rater.py
"""

import argparse
import itertools
import json
import time

import numpy as np
import pandas as pd

GRID = {
    'k_queen': [0.05, 0.1, 0.2, 0.3],
    'k_drone': [0.02, 0.035, 0.05, 0.08],
    'anon_mult': [0.0, 0.5, 1.0],
    'login_power': [0.0, 1.0],
}
FIRST_PERIOD = '2021-01-01'
LAST_PERIOD = '2026-07-01'


def load_games(game_csv: str, usergame_csv: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Games with >= 1 login in time order, and their seat keys.

    Returns (games, seat_key[n_games, 10], seat_is_queen_anon[n_games, 10, 2]) where seat
    columns are positions 1..10 (odd = gold, even = blue; 1, 2 = queens)."""
    ug = pd.read_csv(usergame_csv, usecols=['game_id', 'position_id', 'user_id'])
    g = pd.read_csv(game_csv, usecols=['id', 'start_time', 'winning_team', 'cabinet_id'])
    g = g[g['id'].isin(ug['game_id']) & g['winning_team'].isin(['blue', 'gold'])].copy()
    g['start'] = pd.to_datetime(g['start_time'], utc=True, format='ISO8601')
    g = g.sort_values(['start', 'id']).reset_index(drop=True)
    row_of = pd.Series(np.arange(len(g)), index=g['id'])

    users = np.full((len(g), 10), -1, dtype=np.int64)
    ug = ug[ug['game_id'].isin(row_of.index)]
    users[row_of[ug['game_id']].to_numpy(), ug['position_id'].to_numpy() - 1] = ug['user_id'].to_numpy()

    pos = np.arange(1, 11)
    is_queen = np.broadcast_to(pos <= 2, users.shape)
    is_anon = users < 0
    # Key strings -> dense ints: ('u', user, role) or ('c', cabinet, role)
    cab = np.broadcast_to(g['cabinet_id'].to_numpy()[:, None], users.shape)
    ident = np.where(is_anon, -1 - cab, users)  # cabinets as negative ids
    raw = ident * 2 + is_queen
    _, seat_key = np.unique(raw, return_inverse=True)
    seat_key = seat_key.reshape(users.shape)
    g['n_logins'] = (~is_anon).sum(1)
    g['blue_won'] = (g['winning_team'] == 'blue').astype(np.int8)
    return g, seat_key, np.stack([is_queen, is_anon], axis=-1)


def run_grid(games: pd.DataFrame, seat_key: np.ndarray, flags: np.ndarray,
             configs: list[dict]) -> np.ndarray:
    """Pregame logit P(blue) for every game and config: [n_games, n_configs]."""
    C = len(configs)
    col = {k: np.array([c[k] for c in configs]) for k in configs[0]}
    # per seat type (queen?, anon?) learning rates, [2, 2, C]
    k = np.empty((2, 2, C))
    for q in (0, 1):
        base = col['k_queen'] if q else col['k_drone']
        k[q, 0] = base
        k[q, 1] = base * col['anon_mult']
    R = np.zeros((seat_key.max() + 1, C))
    out = np.empty((len(games), C), dtype=np.float32)
    y = games['blue_won'].to_numpy()
    wgame = (games['n_logins'].to_numpy()[:, None] / 10.0) ** col['login_power'][None, :]
    sign = np.where(np.arange(10) % 2 == 1, 1.0, -1.0)  # index 1,3,.. = even positions = blue
    for i in range(len(games)):
        keys = seat_key[i]
        d = sign @ R[keys]
        out[i] = d
        resid = (y[i] - 1.0 / (1.0 + np.exp(-d))) * wgame[i]
        for s in range(10):
            R[keys[s]] += sign[s] * k[flags[i, s, 0], flags[i, s, 1]] * resid
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--game-csv', default='unfiltered_partitioned/game.csv')
    ap.add_argument('--usergame-csv', default='unfiltered_partitioned/usergame.csv')
    ap.add_argument('--tune-days', type=int, default=365)
    ap.add_argument('--out', default='player_ratings/online_ratings.parquet')
    args = ap.parse_args()

    t0 = time.time()
    games, seat_key, flags = load_games(args.game_csv, args.usergame_csv)
    configs = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    print(f'{len(games):,} games with logins, {seat_key.max() + 1:,} rating keys, '
          f'{len(configs)} configs ({time.time() - t0:.0f}s)')
    logits = run_grid(games, seat_key, flags.astype(np.int64), configs)
    print(f'grid ran in {time.time() - t0:.0f}s')

    y = games['blue_won'].to_numpy()[:, None]
    p = np.clip(1 / (1 + np.exp(-logits.astype(np.float64))), 1e-7, 1 - 1e-7)
    loss = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    t = pd.DatetimeIndex(games['start'])

    chosen = np.full(len(games), np.nan)
    period = np.empty(len(games), dtype=object)
    params = np.empty(len(games), dtype=object)
    starts = pd.date_range(FIRST_PERIOD, LAST_PERIOD, freq='6MS', tz='UTC')
    k_prev = None
    for i, (start, end) in enumerate(zip(starts[:-1], starts[1:])):
        tune = (t >= start - pd.Timedelta(days=args.tune_days)) & (t < start)
        label = f'{start.year}H{1 if start.month < 7 else 2}'
        k_best = int(np.argmin(loss[tune].mean(0))) if tune.any() else k_prev
        if k_best is None:
            k_best = 0
        k_prev = k_best
        m = (t >= start) & (t < end) if i else (t < end)  # the first period also takes earlier games
        chosen[m], period[m], params[m] = logits[m, k_best], label, json.dumps(configs[k_best])
        print(f'  {label}: {m.sum():,} games, tuned on {tune.sum():,}: {configs[k_best]}')

    out = games[['id', 'start', 'cabinet_id', 'n_logins', 'blue_won']].rename(columns={'id': 'game_id'})
    out['online_logit_blue'] = chosen
    out['period'] = period
    out['params'] = params
    out.to_parquet(args.out, index=False)
    print(f'wrote {len(out):,} games to {args.out} ({time.time() - t0:.0f}s)')
    q = np.clip(1 / (1 + np.exp(-chosen)), 1e-7, 1 - 1e-7)
    ll = -(out['blue_won'] * np.log2(q) + (1 - out['blue_won']) * np.log2(1 - q))
    acc = (q > 0.5) == out['blue_won']
    for lo, hi in ((1, 4), (5, 9), (10, 10)):
        m = out['n_logins'].between(lo, hi) & (out['start'] >= '2023-01-01')
        print(f'  2023+, {lo}-{hi} logins: {m.sum():,} games, pregame LL {ll[m].mean():.4f} bits, acc {acc[m].mean():.3f}')


if __name__ == '__main__':
    main()

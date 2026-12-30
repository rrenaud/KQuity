"""Helpers for Military_Piece_Values.ipynb: load the per-kill records of compute.py and turn them
into piece values two ways (combat strength from kill counts, and win probability lost on death)."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from numpy.linalg import lstsq
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, '_cache')
GAME_CSV = os.path.expanduser('~/KQ_hivemind_data/unfiltered_partitioned/game.csv')

PIECES = ['queen', 'speed_warrior', 'vanilla_warrior', 'speed_drone', 'drone']
LABEL = {'queen': 'Queen', 'speed_warrior': 'Speed warrior', 'vanilla_warrior': 'Vanilla warrior',
         'speed_drone': 'Speed drone', 'drone': 'Drone'}
MILITARY = ['queen', 'speed_warrior', 'vanilla_warrior']
MAPS = ['day', 'night', 'dusk', 'twilight']


def load_kills(name: str = 'kills') -> pd.DataFrame:
    """Per-kill records (see compute.py), plus game start date, player count and dwp."""
    z = np.load(os.path.join(CACHE, f'{name}.npz'))
    df = pd.DataFrame({k: z[k] for k in z.files if k != 'n_games'})
    games = pd.read_csv(GAME_CSV, usecols=['id', 'start_time', 'player_count'])
    games = games.rename(columns={'id': 'game_id'})
    games['year'] = games.start_time.str[:4].astype(int)
    games['date'] = games.start_time.str[:10]
    df = df.merge(games[['game_id', 'year', 'date', 'player_count']], on='game_id', how='left')
    df['dwp'] = df.wp_before - df.wp_after  # win probability the victim's team lost
    df['piece'] = pd.Categorical(np.array(PIECES)[df.victim], PIECES)
    return df


# ---------------------------------------------------------------- 2023 method (kept verbatim)

def old_categories(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Killer / victim classes of the 2023 notebook (preprocess.compute_kill_matrix):
    0 queen, 1 speed (any worker with speed), 2 vanilla; victims only queens and warriors."""
    k = np.select([df.killer == 0, df.killer.isin([1, 3]), df.killer.isin([2, 4])], [0, 1, 2], -1)
    v = np.select([df.victim == 0, df.victim == 1, df.victim == 2], [0, 1, 2], -1)
    return k, v


def count_matrix(killer: np.ndarray, victim: np.ndarray, mask=None) -> np.ndarray:
    ok = (killer >= 0) & (victim >= 0)
    if mask is not None:
        ok &= np.asarray(mask)
    c = np.zeros((3, 3), dtype=np.int64)
    np.add.at(c, (killer[ok], victim[ok]), 1)
    return c


def old_solve(c: np.ndarray) -> np.ndarray:
    """The 2023 notebook's solver: least squares on v_i - (c_ij / c_ji) v_j = 0, scaled to vanilla = 1."""
    m = np.zeros((4, 3))
    m[0, 0] = 1; m[0, 1] = -c[0, 1] / c[1, 0]
    m[1, 0] = 1; m[1, 2] = -c[0, 2] / c[2, 0]
    m[2, 1] = 1; m[2, 2] = -c[1, 2] / c[2, 1]
    m[3, 2] = 1
    x = lstsq(m, [0, 0, 0, 1], rcond=None)[0]
    return x / x[2]


# ---------------------------------------------------------------- Bradley-Terry

def bt_fit(c: np.ndarray) -> np.ndarray:
    """Bradley-Terry strengths s (vanilla = 1) maximizing sum c_ij log(s_i / (s_i + s_j)), i != j."""
    def nll(t):
        th = np.r_[t, 0.0]
        d = th[:, None] - th[None, :]
        off = ~np.eye(3, dtype=bool)
        return -(c[off] * -np.logaddexp(0.0, -d[off])).sum()
    t = minimize(nll, np.zeros(2), method='BFGS').x
    return np.exp(np.r_[t, 0.0])


def bt_bootstrap(df: pd.DataFrame, n_boot: int = 200, seed: int = 0, mask=None) -> pd.DataFrame:
    """BT strengths of queen / speed warrior / vanilla warrior with 95% intervals from resampling games.
    Killers are the three striking pieces only (drones that 'kill' are attribution noise)."""
    k = np.select([df.killer == 0, df.killer == 1, df.killer == 2], [0, 1, 2], -1)
    v = np.select([df.victim == 0, df.victim == 1, df.victim == 2], [0, 1, 2], -1)
    ok = (k >= 0) & (v >= 0)
    if mask is not None:
        ok &= np.asarray(mask)
    gid, gidx = np.unique(df.game_id.values[ok], return_inverse=True)
    cell = k[ok] * 3 + v[ok]
    per_game = np.zeros((len(gid), 9))
    np.add.at(per_game, (gidx, cell), 1)
    point = bt_fit(per_game.sum(0).reshape(3, 3))
    rng = np.random.default_rng(seed)
    boots = np.array([bt_fit((rng.poisson(1.0, len(gid)) @ per_game).reshape(3, 3))
                      for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return pd.DataFrame({'strength': point, 'lo': lo, 'hi': hi, 'kills': [
        int(per_game.sum(0).reshape(3, 3)[i].sum() + per_game.sum(0).reshape(3, 3)[:, i].sum()
            - per_game.sum(0).reshape(3, 3)[i, i]) for i in range(3)]},
        index=[LABEL[p] for p in MILITARY])


# ---------------------------------------------------------------- win-probability value

def value_table(df: pd.DataFrame, by: str = 'piece', n_boot: int = 200, seed: int = 0,
                ref: str = 'vanilla_warrior') -> pd.DataFrame:
    """Mean win probability lost when a piece dies, per group of `by`, in percentage points and
    relative to the reference piece. 95% intervals from resampling games."""
    gid, gidx = np.unique(df.game_id.values, return_inverse=True)
    groups = df[by].astype('category')
    cats = list(groups.cat.categories)
    gi = groups.cat.codes.values
    s = np.zeros((len(gid), len(cats))); n = np.zeros((len(gid), len(cats)))
    np.add.at(s, (gidx, gi), df.dwp.values)
    np.add.at(n, (gidx, gi), 1)
    ref_mask = (df.piece == ref).values
    rs = np.bincount(gidx[ref_mask], df.dwp.values[ref_mask], len(gid))
    rn = np.bincount(gidx[ref_mask], minlength=len(gid)).astype(float)
    rng = np.random.default_rng(seed)
    pts, rels = [], []
    for _ in range(n_boot):
        w = rng.poisson(1.0, len(gid))
        m = (w @ s) / (w @ n)
        pts.append(m); rels.append(m / ((w @ rs) / (w @ rn)))
    mean = s.sum(0) / n.sum(0)
    out = pd.DataFrame({
        'kills': n.sum(0).astype(int),
        'wp_lost_pp': 100 * mean,
        'pp_lo': 100 * np.percentile(pts, 2.5, axis=0), 'pp_hi': 100 * np.percentile(pts, 97.5, axis=0),
        'vs_vanilla': mean / (rs.sum() / rn.sum()),
        'rel_lo': np.percentile(rels, 2.5, axis=0), 'rel_hi': np.percentile(rels, 97.5, axis=0)},
        index=pd.Index(cats, name=by))
    return out[out.kills > 0]


# ---------------------------------------------------------------- travel tournaments

CLUSTERING = os.path.expanduser('~/KQ_hivemind_data/late_tournament_games_2026/tournament_clustering.json')


def travel_tournaments(min_teams: int = 16) -> pd.DataFrame:
    """Weekend tournament clusters with at least `min_teams` teams (the multi-scene 'travel' events),
    from the clustering of tournament matches into events (late_tournament_games/)."""
    import json
    c = json.load(open(CLUSTERING))
    t = pd.DataFrame(c['tournaments'])
    return t[(t.num_teams >= min_teams) & t.is_weekend].copy()


def travel_game_ids(min_teams: int = 16) -> pd.DataFrame:
    """game_id -> travel tournament (id, start date, primary cabinet, team count)."""
    import json
    c = json.load(open(CLUSTERING))
    m2t = {float(k): v for k, v in c['match_to_tournament'].items()}
    g = pd.read_csv(GAME_CSV, usecols=['id', 'tournament_match_id']).rename(columns={'id': 'game_id'})
    g['tournament_id'] = g.tournament_match_id.map(m2t)
    t = travel_tournaments(min_teams)
    t['event'] = t.start_time.str[:10] + ' ' + t.primary_cabinet
    return g.merge(t[['tournament_id', 'event', 'num_teams']], on='tournament_id')[
        ['game_id', 'tournament_id', 'event', 'num_teams']]

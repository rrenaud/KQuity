"""Build per-game leaf-occupancy embeddings from the preferred win-probability model.

For every state of a game, LightGBM's pred_leaf gives the leaf it lands in for each
of the 100 trees. A game's embedding is the weighted occupancy of those 100x100
leaves, under three weightings of its states:

    uniform  every state counts 1/n
    time     a state counts for the seconds until the next event (fraction of game time)
    fisher   time weight x p(1-p): the state's share of the Hessian the game would add
             to each leaf if its outcome were labeled (the Laplace / EPIG view)

Baselines written alongside:
    raw      time-weighted mean, std and final value of the 52 state features + duration
    traj     summary of the model's own win-probability trajectory
    rand     same occupancy (time weights) but from a RandomTreesEmbedding with the
             same tree count and leaf budget: unsupervised trees, a control for whether
             the win-probability supervision matters

Writes WORK/{meta.parquet, leaf_*.npz, raw.npy, traj.npy, rand.npz, leaf_hessian.npy}.
"""

import argparse
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from event_codec import materialize_entries  # noqa: E402
from packed_games import read_game_ids, read_packed_games  # noqa: E402

N_TREES, N_LEAVES = 100, 100


def aggregate(game_idx, cols, w, n_games, n_cols):
    """Sparse games x leaves matrix: sum of w over (game, leaf) pairs."""
    m = sp.coo_matrix((w, (game_idx, cols)), shape=(n_games, n_cols)).tocsr()
    m.sum_duplicates()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.join(os.path.dirname(REPO), 'KQ_hivemind_data'))
    ap.add_argument('--model', default=os.path.join(REPO, 'current_preferred_model.mdl'))
    ap.add_argument('--work', default=os.path.join(REPO, 'leaf_embedding', 'work'))
    ap.add_argument('--n-random', type=int, default=24000)
    ap.add_argument('--n-tourn', type=int, default=8000)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    qf = os.path.join(a.data, 'quality_filtered/encoded/all_games.kqg')
    qf_ids = read_game_ids(qf)
    rank = pd.Series(np.arange(len(qf_ids)) / len(qf_ids), index=qf_ids)  # 0 = best quality

    games = pd.read_csv(os.path.join(a.data, 'unfiltered_partitioned/game.csv'))
    games = games.set_index('id')
    ug = pd.read_csv(os.path.join(a.data, 'unfiltered_partitioned/usergame.csv'),
                     usecols=['game_id', 'user_id'])
    users = ug.groupby('game_id')['user_id'].apply(lambda s: sorted(set(s)))

    in_meta = np.isin(qf_ids, games.index.values)
    pool = qf_ids[in_meta]
    is_t = games.loc[pool, 'tournament_match_id'].notna().values
    t_pool, r_pool = pool[is_t], pool[~is_t]
    pick = set(rng.choice(r_pool, min(a.n_random, len(r_pool)), replace=False).tolist())
    pick |= set(rng.choice(t_pool, min(a.n_tourn, len(t_pool)), replace=False).tolist())
    print(f'qf games {len(qf_ids):,}, with metadata {len(pool):,}, tournament {len(t_pool):,}; sampled {len(pick):,}',
          flush=True)

    entries = [(g, b) for g, b in read_packed_games(qf) if g in pick]
    states, labels, gids, ts = materialize_entries(entries)
    print(f'states {len(states):,}', flush=True)

    ugid, gidx = np.unique(gids, return_inverse=True)
    n = len(ugid)
    # time weights: seconds until the next event in the same game (last state: 0)
    dt = np.zeros(len(ts), np.float64)
    same = gidx[1:] == gidx[:-1]
    dt[:-1][same] = np.maximum(ts[1:] - ts[:-1], 0)[same]
    dur = np.bincount(gidx, dt, n)
    cnt = np.bincount(gidx, minlength=n)

    booster = lgb.Booster(model_file=a.model)
    w_uniform = 1.0 / cnt[gidx]
    w_time = dt / np.maximum(dur[gidx], 1e-9)
    p = np.empty(len(states), np.float32)
    n_cols = N_TREES * N_LEAVES
    mats = {k: sp.csr_matrix((n, n_cols)) for k in ('uniform', 'time', 'fisher')}
    hess = np.zeros(n_cols)
    state_count = np.zeros(n_cols, np.int64)
    offs = np.arange(N_TREES, dtype=np.int32) * N_LEAVES
    C = 200_000
    for i in range(0, len(states), C):
        sl = slice(i, i + C)
        lv = booster.predict(states[sl], pred_leaf=True).astype(np.int32)
        assert lv.max() < N_LEAVES
        p[sl] = booster.predict(states[sl])
        cols = (lv + offs).ravel()
        rows = np.repeat(gidx[sl], N_TREES)
        pq = p[sl] * (1 - p[sl])
        for k, w in (('uniform', w_uniform[sl]), ('time', w_time[sl]), ('fisher', dt[sl] * pq)):
            mats[k] = mats[k] + aggregate(rows, cols, np.repeat(w, N_TREES), n, n_cols)
        hess += np.bincount(cols, np.repeat(pq, N_TREES), n_cols)
        state_count += np.bincount(cols, minlength=n_cols)
    for k, m in mats.items():
        sp.save_npz(os.path.join(a.work, f'leaf_{k}.npz'), m)
        print(k, m.shape, m.nnz / n, 'nnz/game', flush=True)
    # Reference Hessian per leaf over every sampled state (one row per state, as in training).
    np.save(os.path.join(a.work, 'leaf_hessian.npy'), hess)
    np.save(os.path.join(a.work, 'state_count_per_leaf.npy'), state_count)

    # raw-feature baseline
    wt = w_time[:, None]
    mean = np.zeros((n, states.shape[1]))
    np.add.at(mean, gidx, states * wt)
    sq = np.zeros_like(mean)
    np.add.at(sq, gidx, (states.astype(np.float64) ** 2) * wt)
    std = np.sqrt(np.maximum(sq - mean ** 2, 0))
    # games are contiguous runs in file order (not sorted by id), so locate each run
    starts = np.flatnonzero(np.r_[True, gidx[1:] != gidx[:-1]])
    ends = np.r_[starts[1:], len(gidx)] - 1
    first = np.empty(n, np.int64); last = np.empty(n, np.int64)
    first[gidx[starts]] = starts; last[gidx[starts]] = ends
    raw = np.hstack([mean, std, states[last], dur[:, None], cnt[:, None]])
    np.save(os.path.join(a.work, 'raw.npy'), raw.astype(np.float32))

    # win-probability trajectory baseline
    pm = np.bincount(gidx, p * w_time, n)
    ps = np.sqrt(np.maximum(np.bincount(gidx, p ** 2 * w_time, n) - pm ** 2, 0))
    lo = np.full(n, 1.0); hi = np.zeros(n)
    np.minimum.at(lo, gidx, p); np.maximum.at(hi, gidx, p)
    cross = np.zeros(n)
    flip = (np.sign(p[1:] - .5) != np.sign(p[:-1] - .5)) & same
    np.add.at(cross, gidx[1:][flip], 1)
    tv = np.zeros(n)
    np.add.at(tv, gidx[1:][same], np.abs(np.diff(p))[same])
    traj = np.stack([pm, ps, lo, hi, p[last], p[first], cross, tv,
                     np.bincount(gidx, np.abs(p - .5) * w_time, n), dur, cnt], 1)
    np.save(os.path.join(a.work, 'traj.npy'), traj.astype(np.float32))

    # unsupervised control: random trees, same budget, fitted on a state subsample
    from sklearn.ensemble import RandomTreesEmbedding
    sub = rng.choice(len(states), min(400_000, len(states)), replace=False)
    rte = RandomTreesEmbedding(n_estimators=N_TREES, max_leaf_nodes=N_LEAVES, random_state=a.seed,
                               n_jobs=-1).fit(states[sub])
    blocks = []
    for i in range(0, len(states), 500_000):
        e = rte.transform(states[i:i + 500_000]).tocoo()
        blocks.append(sp.csr_matrix((w_time[i:i + 500_000][e.row], (gidx[i:i + 500_000][e.row], e.col)),
                                    shape=(n, e.shape[1])))
    sp.save_npz(os.path.join(a.work, 'rand.npz'), sum(blocks).tocsr())

    meta = games.loc[ugid, ['start_time', 'win_condition', 'winning_team', 'map_name', 'cabinet_name',
                            'tournament_id', 'tournament_match_id', 'blue_team', 'gold_team']].copy()
    meta['game_id'] = ugid
    meta['qf_rank'] = rank.loc[ugid].values
    meta['users'] = [users.get(g, []) for g in ugid]
    meta['n_logins'] = meta['users'].map(len)
    meta['duration'] = dur
    meta['n_states'] = cnt
    meta['label_blue_wins'] = np.bincount(gidx, labels, n) / cnt
    meta.reset_index(drop=True).to_parquet(os.path.join(a.work, 'meta.parquet'))
    print('done', n, 'games', flush=True)


if __name__ == '__main__':
    main()

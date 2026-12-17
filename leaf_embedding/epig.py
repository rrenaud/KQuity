"""Leaf-count EPIG for whole games, under a diagonal Laplace posterior over leaf values.

Model: the preferred GBM as a linear model in leaf indicators, f(x) = sum_t w[l_t(x)],
tree structure frozen. Each leaf value gets a Gaussian posterior with precision
Pi_l = prior + H_l, H_l the summed p(1-p) of training rows in the leaf (estimated from
the build.py sample, scaled up to the training-set size).

Labeling game g adds h_{g,l} = sum over its states in leaf l of p(1-p): one row per
state, as training does. That is the "change in leaf counts" a label would make.

For a target state x* with q* = p*(1-p*), BALD at x* is ~ q* Var f(x*) / 2 nats
(small-variance expansion), so the expected information gain about target labels is

    EPIG(g) ~ 1/2 * mean_{x*} sum_t q* [1/Pi_l - 1/(Pi_l + h_{g,l})],   l = l_t(x*)
            = 1/2 * sum_l a_l [1/Pi_l - 1/(Pi_l + h_{g,l})],   a_l = mean_x* q* 1[x* in l]

and the game's own BALD (what it would teach about its own states) is the same sum with
the game's own occupancy in place of a. Target: late_tournament_games (never trained on).
Candidates: the build.py sample (quality-filtered) plus logged-in games that failed the
quality filter.
"""
import json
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

WORK = os.path.join(REPO, 'leaf_embedding', 'work')
DATA = os.path.join(os.path.dirname(REPO), 'KQ_hivemind_data')
NC = 10000
TRAIN_GAMES = 200_000 * 2  # preferred model: 200k games, symmetry-augmented
PRIOR = 1.0

booster = lgb.Booster(model_file=os.path.join(REPO, 'current_preferred_model.mdl'))
offs = np.arange(100, dtype=np.int32) * 100


def game_hessians(entries):
    """Per-game sparse h_{g,l} (sum of p(1-p) over the game's states in leaf l) and state counts."""
    states, labels, gids, ts = materialize_entries(entries)
    ugid, gidx = np.unique(gids, return_inverse=True)
    m = sp.csr_matrix((len(ugid), NC))
    occ = sp.csr_matrix((len(ugid), NC))
    for i in range(0, len(states), 200_000):
        X = states[i:i + 200_000]
        lv = booster.predict(X, pred_leaf=True).astype(np.int32)
        p = booster.predict(X)
        r, c = np.repeat(gidx[i:i + 200_000], 100), (lv + offs).ravel()
        m = m + sp.csr_matrix((np.repeat(p * (1 - p), 100), (r, c)), shape=m.shape)
        occ = occ + sp.csr_matrix((np.ones(len(r)), (r, c)), shape=m.shape)
    cnt = np.bincount(gidx, minlength=len(ugid))
    return ugid, m.tocsr(), occ.tocsr(), cnt


def gain(h, a, Pi):
    """sum_l a_l (1/Pi_l - 1/(Pi_l + h_l)) for each row of sparse h."""
    h = h.tocoo()
    d = a[h.col] * (1 / Pi[h.col] - 1 / (Pi[h.col] + h.data))
    return 0.5 * np.bincount(h.row, d, h.shape[0])


def main():
    meta = pd.read_parquet(os.path.join(WORK, 'meta.parquet'))
    H = np.load(os.path.join(WORK, 'leaf_hessian.npy')) * (TRAIN_GAMES / len(meta))
    Pi = PRIOR + H

    tourn = os.path.join(DATA, 'late_tournament_games/encoded/all_games.kqg')
    _, hT, occT, cntT = game_hessians(list(read_packed_games(tourn)))
    # a_l = mean over target states of q* 1[x* in l]: hT already sums q* per leaf
    a = np.asarray(hT.sum(0)).ravel() / cntT.sum()

    qf = os.path.join(DATA, 'quality_filtered/encoded/all_games.kqg')
    want = set(meta.game_id.tolist())
    ugid, hG, occG, cntG = game_hessians([(g, b) for g, b in read_packed_games(qf) if g in want])
    assert (ugid == meta.game_id.values).all()

    # Logged-in games that the quality filter rejected: a lower-quality candidate pool.
    qf_ids = set(read_game_ids(qf).tolist())
    li = os.path.join(DATA, 'logged_in_games/encoded/all_games.kqg')
    rng = np.random.default_rng(0)
    li_ids = [g for g in read_game_ids(li).tolist() if g not in qf_ids]
    pick = set(rng.choice(li_ids, min(6000, len(li_ids)), replace=False).tolist())
    rid, hR, occR, cntR = game_hessians([(g, b) for g, b in read_packed_games(li) if g in pick])

    def scores(h, occ, cnt):
        epig = gain(h, a, Pi)
        own_a = sp.diags(1 / cnt) @ h  # the game's own mean q-weighted occupancy
        # own BALD: 1/2 * mean over own states of q * Var f = 1/2 sum_l own_a_l / Pi_l
        bald = 0.5 * np.asarray(own_a.multiply(1 / Pi[None, :]).sum(1)).ravel()
        return epig, bald

    eG, bG = scores(hG, occG, cntG)
    eR, bR = scores(hR, occR, cntR)
    out = pd.DataFrame({
        'game_id': np.r_[ugid, rid],
        'pool': ['quality_filtered'] * len(ugid) + ['rejected_logged_in'] * len(rid),
        'epig': np.r_[eG, eR], 'bald': np.r_[bG, bR], 'n_states': np.r_[cntG, cntR],
    })
    g = pd.read_csv(os.path.join(DATA, 'unfiltered_partitioned/game.csv'),
                    usecols=['id', 'cabinet_name', 'map_name', 'tournament_match_id', 'player_count']).set_index('id')
    out = out.join(g, on='game_id')
    out['tournament'] = out.tournament_match_id.notna()
    out.drop(columns='tournament_match_id').to_parquet(os.path.join(WORK, 'epig_scores.parquet'))

    from scipy.stats import spearmanr
    summ = {
        'spearman_epig_bald': float(spearmanr(out.epig, out.bald)[0]),
        'pool_median': out.groupby('pool')[['epig', 'bald']].median().to_dict(),
        'tournament_median': out[out.pool == 'quality_filtered'].groupby('tournament')[['epig', 'bald']].median().to_dict(),
        'top_decile_share_rejected': {
            k: float((out.nlargest(len(out) // 10, k).pool == 'rejected_logged_in').mean()) for k in ('epig', 'bald')},
        'share_rejected_overall': float((out.pool == 'rejected_logged_in').mean()),
        'n_target_states': int(cntT.sum()), 'n_target_games': int(len(cntT)),
        'quantiles_epig': out.epig.quantile([.1, .25, .5, .75, .9, .99]).to_dict(),
    }
    json.dump(summ, open(os.path.join(WORK, 'epig_summary.json'), 'w'), indent=1, default=str)
    print(json.dumps(summ, indent=1, default=str))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Interpret the first components of the sqrt-SVD leaf features (all 100 trees, linear decay to 0).

Same SVD as the best variant in sweep_trees_floor.py (fit on the classifier's 32K training games, random_state=0).
For each of the first K components:
  game level  -- variance share, AUC for logged-in vs unfiltered, Spearman correlation with the 69 hand
                 features, the trajectory summaries and the map;
  state level -- each state's loading sum (sum over trees of the component's loading on the leaf the state
                 lands in), correlated with readable state quantities, from re-materialized sample shards;
  extremes    -- summary stats of the 300 highest- and lowest-scoring training games.

usage: python leaf_game_rep/interp_svd.py [K]
"""
import glob
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import scipy.sparse as sp
import scipy.stats
import sklearn.metrics
from sklearn.decomposition import TruncatedSVD

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO); sys.path.insert(0, HERE)
from fast_materialize import fast_materialize  # noqa: E402
from game_quality_classifier.game_quality_features import FEATURE_COLUMNS  # noqa: E402
from ebm_model import FEATURE_NAMES  # noqa: E402
from extract import leaf_offsets, drop_unknown_map_games  # noqa: E402
from experiment import N  # noqa: E402

K = int(sys.argv[1]) if len(sys.argv) > 1 else 5
TRAJ = ['tw_abs_logit', 'tw_decisiveness', 'tw_uncertainty', 'lead_changes', 'lead_change_rate', 'p_std',
        'max_jump', 'total_variation', 'tw_blue_favored', 'frac_near_50', 'n_states', 'distinct_leaves_per_tree']
FI = {n: i for i, n in enumerate(FEATURE_NAMES)}


def load(name):
    g, Q, T, L, W = [], [], [], [], []
    for f in sorted(glob.glob(os.path.join(HERE, 'cache', name, '*.npz'))):
        m = np.load(f); z = np.load(os.path.join(HERE, 'cache_early', name, os.path.basename(f)))
        g.append(m['game_ids']); Q.append(m['Q']); T.append(m['traj']); W.append(m['labels'])
        L.append(sp.csr_matrix((z['lin_data'], z['lin_indices'], z['lin_indptr']), shape=tuple(z['shape'])))
    return np.concatenate(g), np.vstack(Q), np.vstack(T), sp.vstack(L).tocsr(), np.concatenate(W)


def state_quantities(X, t):
    """Readable, mostly team-symmetric quantities of each 52-feature state."""
    f = lambda n: X[:, FI[n]]
    W = lambda team, a: sum(X[:, FI[f'{team}_w{i}_{a}']] for i in range(1, 5))
    warriors = f('blue_n_warriors') + f('blue_n_speed_warriors') + \
        f('gold_n_warriors') + f('gold_n_speed_warriors')
    return {
        'time (s)': t,
        'warriors on map (both teams)': warriors,
        'speed warriors (both)': f('blue_n_speed_warriors') + f('gold_n_speed_warriors'),
        'warrior gap |blue-gold|': np.abs(f('blue_n_warriors') + f('blue_n_speed_warriors')
                                          - f('gold_n_warriors') - f('gold_n_speed_warriors')),
        'speed upgrades held (both)': W('blue', 'speed') + W('gold', 'speed'),
        'berries carried (both)': W('blue', 'food') + W('gold', 'food'),
        'bots (both)': W('blue', 'bot') + W('gold', 'bot'),
        'berries in hives (both)': f('blue_berries') + f('gold_berries'),
        'berry gap |blue-gold|': np.abs(f('blue_berries') - f('gold_berries')),
        'max hive fill': np.maximum(f('blue_berries'), f('gold_berries')),
        'queen lives left (both)': f('blue_eggs') + f('gold_eggs'),
        'queen-life gap |blue-gold|': np.abs(f('blue_eggs') - f('gold_eggs')),
        'min queen lives': np.minimum(f('blue_eggs'), f('gold_eggs')),
        'gates neutral': sum((X[:, FI[f'maiden_{i}']] == 0) for i in range(5)).astype(float),
        'snail distance from center': np.abs(f('snail_pos')),
        'snail moving': (f('snail_vel') != 0).astype(float),
        'berries left on map': f('berries_available'),
        # signed (gold minus blue): which side is ahead
        'gold-blue queen lives': f('gold_eggs') - f('blue_eggs'),
        'gold-blue hive berries': f('gold_berries') - f('blue_berries'),
        'gold-blue warriors': f('gold_n_warriors') + f('gold_n_speed_warriors')
                              - f('blue_n_warriors') - f('blue_n_speed_warriors'),
        'snail position (signed)': f('snail_pos'),
        'gold-held gates': sum((X[:, FI[f'maiden_{i}']] == -1) for i in range(5)).astype(float)
                           - sum((X[:, FI[f'maiden_{i}']] == 1) for i in range(5)).astype(float),
    }


def spearman_cols(scores, M, names, top=8):
    out = []
    for j, n in enumerate(names):
        col = M[:, j]
        if np.std(col) == 0:
            continue
        r = scipy.stats.spearmanr(scores, col).statistic
        if np.isfinite(r):
            out.append((n, float(r)))
    return sorted(out, key=lambda x: -abs(x[1]))[:top]


def main():
    os.chdir(REPO)
    tour = np.load(os.path.join(HERE, 'cache', 'tournament', 'late_tournament_game_events.npz'))['game_ids']
    sets = {}
    for n in ['unf_train', 'logged_in']:
        g, Q, T, L, W = load(n)
        keep = np.flatnonzero(~np.isin(g, tour))[:N]
        sets[n] = (g[keep], Q[keep], T[keep], L[keep], W[keep])
    g = np.r_[sets['unf_train'][0], sets['logged_in'][0]]
    Q = np.vstack([sets['unf_train'][1], sets['logged_in'][1]])
    T = np.vstack([sets['unf_train'][2], sets['logged_in'][2]])
    L = sp.vstack([sets['unf_train'][3], sets['logged_in'][3]]).sqrt()
    T = np.c_[T, np.diff(L.indptr) / 100.0]  # distinct leaves visited per tree
    win = np.r_[sets['unf_train'][4], sets['logged_in'][4]]  # fast_materialize label per game
    y = np.r_[np.zeros(N), np.ones(N)]
    svd = TruncatedSVD(32, random_state=0).fit(L)
    S = svd.transform(L)
    print('variance share of first components:', np.round(svd.explained_variance_ratio_[:K], 3))

    # state-level sample: first 4 shards of each training pool
    b = lgb.Booster(model_file=os.path.join(REPO, 'current_preferred_model.mdl'))
    offs = leaf_offsets(b)
    Xs, ts = [], []
    for p in ['unfiltered_partitioned/gameevents_00%d.csv.gz' % i for i in range(2)] + \
             ['logged_in_games/gameevents_00%d.csv.gz' % i for i in range(2)]:
        X, _, _, t = fast_materialize(drop_unknown_map_games(p, 'interp'))
        Xs.append(X); ts.append(t)
    X, t = np.vstack(Xs), np.concatenate(ts)
    cols = b.predict(X, pred_leaf=True).astype(np.int64) + offs[:-1][None, :]
    SQ = state_quantities(X, t.astype(float))
    SQ['P(blue wins), win-prob model'] = b.predict(X)  # fast_materialize label 1 = blue wins
    sq_names = list(SQ); sq_mat = np.column_stack([SQ[n] for n in sq_names])

    report = {}
    for k in range(K):
        s = S[:, k]
        auc = sklearn.metrics.roc_auc_score(y, s)
        sign = 1 if auc >= 0.5 else -1  # orient: + = more like logged-in games
        s = s * sign
        load_k = svd.components_[k] * sign
        print(f'\n=== component {k + 1} (oriented: + = logged-in-like) ===')
        print(f'variance share {svd.explained_variance_ratio_[k]:.3f}; AUC logged-in vs unfiltered {max(auc, 1 - auc):.3f}')
        print(f'mean score: unfiltered {s[y == 0].mean():+.3f}, logged-in {s[y == 1].mean():+.3f}')
        hand = spearman_cols(s, Q, FEATURE_COLUMNS)
        traj = spearman_cols(s, T, TRAJ, top=4)
        print('game-level Spearman with hand features:')
        for n, r in hand:
            print(f'   {r:+.2f}  {n}')
        print('game-level Spearman with trajectory summaries:')
        for n, r in traj:
            print(f'   {r:+.2f}  {n}')
        st = load_k[cols].sum(axis=1)
        stq = spearman_cols(st, sq_mat, sq_names, top=8)
        print('state-level: loading sum vs state quantities (Spearman):')
        for n, r in stq:
            print(f'   {r:+.2f}  {n}')
        # extremes
        o = np.argsort(s)
        ext = {}
        for lab, idx in (('top', o[-300:]), ('bottom', o[:300])):
            qi = lambda n: Q[idx, FEATURE_COLUMNS.index(n)]
            ext[lab] = {
                'logged-in share': float(y[idx].mean()),
                'median duration s': float(np.median(qi('duration_seconds'))),
                'military / econ / snail %': [float(qi(v).mean() * 100) for v in ('vc_military', 'vc_economic', 'vc_snail')],
                'median kills': float(np.median(qi('total_kills'))),
                'median deposits': float(np.median(qi('total_berry_deposits'))),
                'median gate uses': float(np.median(qi('total_use_maiden'))),
                'median snail mounts': float(np.median(qi('total_get_on_snail'))),
                'mean bots': float(qi('bot_count').mean()),
                'median active players': float(np.median(qi('active_player_count'))),
                'median lead changes': float(np.median(T[idx, TRAJ.index('lead_changes')])),
                'blue win share': float(win[idx].mean()),
                'mean time blue favored': float(T[idx, TRAJ.index('tw_blue_favored')].mean()),
            }
        for lab in ('top', 'bottom'):
            print(f'{lab:>6} 300: ' + '; '.join(f'{a} {np.round(v, 1) if isinstance(v, list) else round(v, 2)}'
                                               for a, v in ext[lab].items()))
        report[k + 1] = {'variance_share': float(svd.explained_variance_ratio_[k]), 'auc': float(max(auc, 1 - auc)),
                         'hand': hand, 'traj': traj, 'state': stq, 'extremes': ext}
    json.dump(report, open(os.path.join(HERE, 'results_interp_svd.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()

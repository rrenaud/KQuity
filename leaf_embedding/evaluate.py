"""Is a game's leaf occupancy a useful representation of the whole game?

Probes each representation from build.py on tasks the win-probability model was
never trained for, and writes WORK/results.json for the write-up.

    cabinet      which of the 12 busiest cabinets a casual game was played on (macro-F1)
    quality      top vs bottom quintile of the quality classifier's ranking (AUC)
    logins       >= 9 vs <= 4 logged-in players (AUC)
    wincon       win condition, 3 classes (accuracy): a sanity check, should be easy
    players      do nearest neighbours (same cabinet, a different day) share players?
    match        do nearest neighbours in a tournament come from the same match / team?
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler, normalize

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(REPO, 'leaf_embedding', 'work')
SEEDS = [0, 1, 2]


def load():
    meta = pd.read_parquet(os.path.join(WORK, 'meta.parquet'))
    for c in ('cabinet_name', 'win_condition', 'map_name', 'blue_team', 'gold_team', 'start_time'):
        meta[c] = meta[c].astype(object)
    meta['day'] = pd.to_datetime(meta.start_time, format='ISO8601', utc=True).dt.floor('D')
    reps = {}
    for k in ('uniform', 'time', 'fisher'):
        reps[f'leaf_{k}'] = sp.load_npz(os.path.join(WORK, f'leaf_{k}.npz')).tocsr()
    reps['rand_trees'] = sp.load_npz(os.path.join(WORK, 'rand.npz')).tocsr()
    raw = np.load(os.path.join(WORK, 'raw.npy'))
    traj = np.load(os.path.join(WORK, 'traj.npy'))
    reps['raw_stats'] = raw
    reps['traj'] = traj
    reps['raw+traj'] = np.hstack([raw, traj])
    swap_path = os.path.join(WORK, 'leaf_time_swap.npz')
    swap = sp.load_npz(swap_path).tocsr() if os.path.exists(swap_path) else None
    return meta, reps, swap


def prep(X):
    """Sparse occupancy: Hellinger (sqrt) then L2, so cosine = Bhattacharyya overlap. Dense: standardize."""
    if sp.issparse(X):
        X = X.copy()
        X.data = np.sqrt(np.maximum(X.data, 0))
        return normalize(X)
    X = np.nan_to_num(X.astype(np.float64))
    return StandardScaler().fit_transform(X)


def clf_scores(X, y, idx, kind):
    out = []
    for seed in SEEDS:
        C = 4.0 if sp.issparse(X) else 1.0
        m = LogisticRegression(C=C, max_iter=2000)
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        Xi = X[idx]
        if kind == 'auc':
            pr = cross_val_predict(m, Xi, y, cv=cv, method='predict_proba')[:, 1]
            out.append(roc_auc_score(y, pr))
        else:
            pr = cross_val_predict(m, Xi, y, cv=cv)
            out.append(f1_score(y, pr, average='macro') if kind == 'f1' else accuracy_score(y, pr))
    return float(np.mean(out)), float(np.std(out))


def embed_for_knn(X):
    """Cosine geometry for neighbour search: L2 rows of the prepped matrix, 128-d SVD for sparse ones."""
    Xp = prep(X)
    if sp.issparse(Xp):
        Xp = TruncatedSVD(128, random_state=0).fit_transform(Xp)
    return normalize(Xp)


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(len(a | b), 1)


def player_retrieval(E, meta, rng, k=5):
    """Same cabinet, different day: mean player Jaccard of top-k neighbours vs random games."""
    sel = meta.index[(meta.n_logins >= 6) & meta.tournament_match_id.isna()].values
    got, base = [], []
    for cab, grp in meta.loc[sel].groupby('cabinet_name'):
        ids = grp.index.values
        if len(ids) < 50:
            continue
        S = E[ids] @ E[ids].T
        day = grp.day.values
        for i in range(len(ids)):
            ok = day != day[i]
            if ok.sum() < k:
                continue
            cand = np.where(ok)[0]
            top = cand[np.argsort(-S[i, cand])[:k]]
            rnd = rng.choice(cand, k, replace=False)
            u = meta.users.iat[ids[i]]
            got.append(np.mean([jaccard(u, meta.users.iat[ids[j]]) for j in top]))
            base.append(np.mean([jaccard(u, meta.users.iat[ids[j]]) for j in rnd]))
    return float(np.mean(got)), float(np.mean(base)), len(got)


def match_retrieval(E, meta, rng, Eswap=None, same_map=False):
    """Within a tournament: is the nearest neighbour from the same match? Same team (either side)?"""
    t = meta[meta.tournament_match_id.notna() & meta.tournament_id.notna()]
    hit_m = hit_t = base_m = base_t = 0
    n = 0
    for _, grp in t.groupby('tournament_id'):
        ids = grp.index.values
        if len(ids) < 20:
            continue
        S = E[ids] @ E[ids].T
        if Eswap is not None:
            S = np.maximum(S, E[ids] @ Eswap[ids].T)
        np.fill_diagonal(S, -np.inf)
        mid = grp.tournament_match_id.values
        teams = [{a, b} - {None} for a, b in zip(grp.blue_team.values, grp.gold_team.values)]
        maps = grp.map_name.values
        for i in range(len(ids)):
            cand = np.arange(len(ids)) != i
            if same_map:
                cand &= maps == maps[i]
            cand = np.where(cand)[0]
            if len(cand) < 5:
                continue
            j = cand[np.argmax(S[i, cand])]
            r = rng.choice(cand)
            hit_m += mid[j] == mid[i]
            base_m += mid[r] == mid[i]
            hit_t += bool(teams[i] & teams[j])
            base_t += bool(teams[i] & teams[r])
            n += 1
    return dict(same_match=hit_m / n, same_match_random=base_m / n,
                shares_team=hit_t / n, shares_team_random=base_t / n, n=n)


def main():
    meta, reps, swap = load()
    rng = np.random.default_rng(0)
    casual = meta.tournament_match_id.isna()
    res = {'n_games': len(meta), 'n_tournament': int((~casual).sum()), 'tasks': {}}

    top_cabs = meta[casual].cabinet_name.value_counts().index[:12]
    cab_idx = []
    for c in top_cabs:
        ii = meta.index[casual & (meta.cabinet_name == c)].values
        cab_idx += list(rng.choice(ii, min(600, len(ii)), replace=False))
    cab_idx = np.array(cab_idx)
    q = meta.qf_rank
    qi = meta.index[casual & ((q <= q[casual].quantile(.2)) | (q >= q[casual].quantile(.8)))].values
    li = meta.index[casual & ((meta.n_logins >= 9) | (meta.n_logins <= 4))].values
    wi = rng.choice(len(meta), 8000, replace=False)
    tasks = {
        'cabinet': (cab_idx, meta.cabinet_name.values[cab_idx], 'f1'),
        'cabinet_day_map': None,
        'quality': (qi, (q.values[qi] <= q[casual].quantile(.2)).astype(int), 'auc'),
        'logins': (li, (meta.n_logins.values[li] >= 9).astype(int), 'auc'),
        'wincon': (wi, meta.win_condition.values[wi], 'acc'),
    }
    day_cab = cab_idx[meta.map_name.values[cab_idx] == 'map_day']
    tasks['cabinet_day_map'] = (day_cab, meta.cabinet_name.values[day_cab], 'f1')
    res['task_sizes'] = {k: int(len(v[0])) for k, v in tasks.items()}
    res['base_rates'] = {
        'quality': 0.5, 'logins': 0.5,
        'cabinet': 1 / 12,
        'wincon': float(pd.Series(meta.win_condition.values[wi]).value_counts(normalize=True).max()),
    }

    for name, X in reps.items():
        Xp = prep(X)
        r = {}
        for t, (idx, y, kind) in tasks.items():
            r[t] = clf_scores(Xp, y, idx, kind)
            print(name, t, r[t], flush=True)
        E = embed_for_knn(X)
        r['players'] = player_retrieval(E, meta, np.random.default_rng(1))
        r['match'] = match_retrieval(E, meta, np.random.default_rng(2))
        r['match_same_map'] = match_retrieval(E, meta, np.random.default_rng(2), same_map=True)
        print(name, 'players', r['players'], 'match', r['match'], r['match_same_map'], flush=True)
        res['tasks'][name] = r

    if swap is not None:
        full = sp.vstack([reps['leaf_time'], swap]).tocsr()
        Eall = embed_for_knn(full)
        E, Es = Eall[:len(meta)], Eall[len(meta):]
        res['tasks']['leaf_time']['match_side_invariant'] = match_retrieval(E, meta, np.random.default_rng(2), Eswap=Es)
        res['tasks']['leaf_time']['match_side_invariant_same_map'] = match_retrieval(
            E, meta, np.random.default_rng(2), Eswap=Es, same_map=True)
        print('side-invariant', res['tasks']['leaf_time']['match_side_invariant'],
              res['tasks']['leaf_time']['match_side_invariant_same_map'])

    json.dump(res, open(os.path.join(WORK, 'results.json'), 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()

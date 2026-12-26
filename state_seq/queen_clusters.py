#!/usr/bin/env python3
"""Look inside a queen embedding map (queen_style.py emb*_f-1.npz): how much of it is skill or scene, and what
styles it groups.

For queens with >= --min-games side-games in the fit:
  skill   Spearman of each principal axis with the queen's KQTrueSkill queen rating (results/ratings.json, current),
          and the 10-fold CV R^2 of a ridge from the whole embedding to the rating.
  scene   5-fold CV accuracy of a logistic regression from the embedding to the queen's home scene (scenes with
          >= 6 such queens), against the same with shuffled scenes.
  styles  k-means on the centred embeddings (silhouette for k = 2..8), each cluster described by what its queens
          actually do: per-game counts of each queen action in the cache (an action counted where the queen's next
          action changes, so repeats in a row count once), as the cluster's mean z-score over queens, both raw and
          after regressing out the queen rating (style beyond skill). Per-game counts of nearly every action rise
          with rating, so actions are described by their share of the queen's actions (her action mix).

usage: python state_seq/queen_clusters.py --emb state_seq/runs/queens_all_ctx/emb_ids_ctx_f-1.npz [--k 5]
"""
import argparse
import collections
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import build_intents as BI  # noqa: E402

QUEEN_ACTS = ('kick_own', 'kick_opp', 'kill_queen', 'kill_soldier', 'kill_worker', 'die',
              'tag_speed_own', 'tag_speed_opp', 'tag_war_own', 'tag_war_mid', 'tag_war_opp')


def action_profiles(cache, intents='intents'):
    """{user_id: (games, per-game count of each action as the queen)} over the whole cache."""
    d = os.path.join(cache, 'all')
    off = np.load(os.path.join(d, 'game_offsets.npy'))
    qb, qg = np.load(os.path.join(d, 'queen_blue.npy')), np.load(os.path.join(d, 'queen_gold.npy'))
    nx = np.load(os.path.join(d, intents, 'int_next.npy'), mmap_mode='r')
    ACTIONS = BI.ACTION_SETS[intents][0]
    acc = collections.defaultdict(lambda: np.zeros(len(ACTIONS)))
    games = collections.Counter()
    for side, slot, q in ((0, 0, qb), (1, 5, qg)):
        a = np.asarray(nx[:, slot]).astype(np.int64)
        last = np.zeros(len(a), bool); last[off[1:] - 1] = True
        occ = last | np.r_[a[1:] != a[:-1], True]           # the action happens after this state
        gi = np.searchsorted(off, np.flatnonzero(occ), side='right') - 1
        cnt = np.zeros((len(off) - 1, len(ACTIONS)))
        np.add.at(cnt, (gi, a[occ]), 1)
        for u in np.unique(q[q >= 0]):
            m = q == u
            acc[int(u)] += cnt[m].sum(0); games[int(u)] += int(m.sum())
    return {u: (games[u], acc[u] / games[u]) for u in acc}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--emb', required=True)
    ap.add_argument('--cache', default=os.path.join(HERE, 'cache_scale', 'queens'))
    ap.add_argument('--kqts', default='/home/rrenaud/KQTrueSkill')
    ap.add_argument('--min-games', type=int, default=200)
    ap.add_argument('--k', type=int, default=5)
    ap.add_argument('--intents', default='intents', choices=tuple(BI.ACTION_SETS),
                    help='intents_sk: describe clusters with speed-warrior and speed-worker kills split out; '
                         'intents_skd: also deaths by killer')
    ap.add_argument('--out', help='results file stem (default: results_<run>_<emb>_clusters)')
    a = ap.parse_args(argv)
    from scipy.stats import spearmanr
    from sklearn.cluster import KMeans
    from sklearn.linear_model import LogisticRegression, RidgeCV
    from sklearn.metrics import silhouette_score
    from sklearn.model_selection import cross_val_predict, cross_val_score

    z = np.load(a.emb)
    R = json.load(open(os.path.join(a.kqts, 'results', 'ratings.json')))['players']
    rq = {p['id']: p for p in R if p['role'] == 'queen'}
    names = pd.read_csv(os.path.join(a.kqts, 'data', 'corpus', 'players.csv')).set_index('id')['name'].to_dict()
    qn = pd.read_csv(os.path.join(a.cache, 'queens.csv')).set_index('user_id')['name'].to_dict()
    name = lambda u: qn[u] if isinstance(qn.get(u), str) else names.get(u, str(u))
    m = (z['games'] >= a.min_games) & (z['user_id'] >= 0)
    E, U, G = z['emb'][m], z['user_id'][m], z['games'][m]
    X = E - E.mean(0)
    _, S, Vt = np.linalg.svd(X, full_matrices=False)
    P = X @ Vt.T; var = S ** 2 / (S ** 2).sum()
    has = np.array([u in rq for u in U])
    mu = np.array([rq[u]['mu'] if u in rq else np.nan for u in U])
    scene = np.array([rq[u].get('scene') or '' if u in rq else '' for u in U], object)
    L = [f'{a.emb}: {len(U)} queens with >= {a.min_games} side-games (of {int((z["user_id"] >= 0).sum())}), '
         f'{int(has.sum())} with a queen rating', '']
    out = dict(emb=a.emb, n=len(U))

    # skill
    rho = [float(spearmanr(P[has, c], mu[has])[0]) for c in range(P.shape[1])]
    pr = cross_val_predict(RidgeCV(alphas=np.logspace(-3, 3, 13)), X[has], mu[has], cv=10)
    r2 = float(1 - ((pr - mu[has]) ** 2).sum() / ((mu[has] - mu[has].mean()) ** 2).sum())
    out.update(var=var.tolist(), rho_skill=rho, r2_skill=r2)
    L.append('skill: ' + ', '.join(f'PC{c + 1} ({var[c]:.0%}) rho {rho[c]:+.2f}' for c in range(min(6, len(rho)))))
    L.append(f'       CV R^2 of queen rating from the embedding: {r2:.2f}')

    # scene
    cnt = collections.Counter(scene[has]); top = [s for s, c in cnt.items() if c >= 6 and s]
    k_ = np.isin(scene, top)
    if len(top) >= 2:
        acc = float(cross_val_score(LogisticRegression(max_iter=3000), X[k_], scene[k_].astype(str), cv=5).mean())
        rng = np.random.default_rng(0)
        sh = [cross_val_score(LogisticRegression(max_iter=3000), X[k_], rng.permutation(scene[k_].astype(str)), cv=5).mean()
              for _ in range(20)]
        out.update(scene_acc=acc, scene_shuffled=float(np.mean(sh)), scenes={s: cnt[s] for s in top})
        L.append(f'scene: CV accuracy {acc:.2f} vs shuffled {np.mean(sh):.2f} (95th pct {np.percentile(sh, 95):.2f}); '
                 f'{len(top)} scenes, {int(k_.sum())} queens')

    # styles
    sil = {k: float(silhouette_score(X, KMeans(k, n_init=20, random_state=0).fit(X).labels_)) for k in range(2, 9)}
    out['silhouette'] = sil
    L.append('k-means silhouette: ' + ', '.join(f'k={k} {v:.3f}' for k, v in sil.items()))
    global QUEEN_ACTS
    ACTIONS = BI.ACTION_SETS[a.intents][0]
    if a.intents in ('intents_sk', 'intents_skd'):
        QUEEN_ACTS = QUEEN_ACTS + ('kill_speed_soldier', 'kill_speed_worker')
    if a.intents == 'intents_skd':
        QUEEN_ACTS = tuple(x for x in QUEEN_ACTS if x != 'die') + ('die_by_soldier', 'die_by_speed_soldier', 'die_by_queen')
    prof = action_profiles(a.cache, a.intents)
    cols = [ACTIONS.index(x) for x in QUEEN_ACTS]
    A = np.array([prof[int(u)][1][cols] if int(u) in prof else np.full(len(cols), np.nan) for u in U])
    per_game = A.sum(1)
    A = A / per_game[:, None]                               # action mix: share of the queen's actions
    Az = (A - np.nanmean(A, 0)) / np.nanstd(A, 0)
    # style beyond skill: residuals of each action rate on the queen rating (queens with a rating)
    Ar = np.full_like(Az, np.nan)
    hm = has & ~np.isnan(A).any(1)
    D = np.c_[np.ones(hm.sum()), mu[hm]]
    res = Az[hm] - D @ np.linalg.lstsq(D, Az[hm], rcond=None)[0]
    Ar[hm] = res / res.std(0)
    skill_r = {QUEEN_ACTS[j]: float(np.corrcoef(Az[hm, j], mu[hm])[0, 1]) for j in range(len(cols))}
    out['action_vs_skill'] = skill_r
    L.append(f'queen actions per game vs rating: r {np.corrcoef(per_game[hm], mu[hm])[0, 1]:+.2f}')
    L.append('action shares vs queen rating (r): ' +
             ', '.join(f'{k} {v:+.2f}' for k, v in sorted(skill_r.items(), key=lambda kv: -kv[1])))
    km = KMeans(a.k, n_init=50, random_state=0).fit(X)
    out['clusters'] = []
    L.append('')
    for c in np.argsort([-mu[km.labels_ == c][has[km.labels_ == c]].mean() for c in range(a.k)]):
        i = km.labels_ == c
        zr, zs = np.nanmean(Az[i], 0), np.nanmean(Ar[i], 0)
        top_q = sorted(np.flatnonzero(i), key=lambda j: -G[j])[:10]
        cl = dict(n=int(i.sum()), games=int(G[i].sum()), mean_rating=float(np.nanmean(mu[i])),
                  raw=dict(zip(QUEEN_ACTS, zr.round(2).tolist())), beyond_skill=dict(zip(QUEEN_ACTS, zs.round(2).tolist())),
                  queens=[dict(id=int(U[j]), name=name(int(U[j])), games=int(G[j]),
                               rating=None if np.isnan(mu[j]) else float(mu[j]), scene=scene[j]) for j in top_q])
        out['clusters'].append(cl)
        o = np.argsort(zs)
        L.append(f'cluster {len(out["clusters"])}: {cl["n"]} queens, {cl["games"]} side-games, mean rating {cl["mean_rating"]:+.2f}')
        L.append('   beyond skill, more: ' + ', '.join(f'{QUEEN_ACTS[j]} {zs[j]:+.2f}' for j in o[::-1][:4]) +
                 ' | less: ' + ', '.join(f'{QUEEN_ACTS[j]} {zs[j]:+.2f}' for j in o[:3]))
        L.append('   raw z, more: ' + ', '.join(f'{QUEEN_ACTS[j]} {zr[j]:+.2f}' for j in np.argsort(zr)[::-1][:4]))
        L.append('   e.g. ' + ', '.join(f'{q["name"]} ({q["games"]}, {q["scene"] or "?"})' for q in cl['queens'][:8]))
    out['queens'] = [dict(id=int(U[j]), name=name(int(U[j])), games=int(G[j]), cluster=int(km.labels_[j]),
                          rating=None if np.isnan(mu[j]) else float(mu[j]), scene=scene[j], pc=P[j, :4].round(4).tolist(),
                          actions=dict(zip(QUEEN_ACTS, A[j].round(3).tolist())))
                     for j in range(len(U))]
    txt = '\n'.join(L)
    print(txt)
    stem = a.out or os.path.join(HERE, 'results_' + os.path.basename(os.path.dirname(a.emb)) + '_' +
                                 os.path.basename(a.emb)[:-4] + '_clusters')
    open(stem + '.txt', 'w').write(txt + '\n')
    json.dump(out, open(stem + '.json', 'w'), indent=1)


if __name__ == '__main__':
    main()

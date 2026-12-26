#!/usr/bin/env python3
"""Worker style map: the per-worker embeddings of a player_style.py run (emb_*.npz, w_* arrays) on their principal
axes, with what each worker actually does, for the interactive page pages/worker_map.

For workers with >= --min-games seat-games in the fit:
  profile  per-game counts of each worker action in the cache, counted where the worker's next action changes (as
           queen_clusters.action_profiles), as shares of the worker's actions; plus the share of the worker's
           game moments spent with wings (warrior), with speed, and on an inner seat (seat class 2-3: the seats
           that play warrior most, see the killer-queen skill).
  axes     PCA of the centred embeddings; each axis's Spearman with the drone rating (KQTrueSkill), warrior time and
           seat-games; CV R^2 of the rating and of warrior time from the whole embedding; home scene accuracy.
  styles   k-means (k = --k) on the centred embeddings, described by mean action-share differences.
  nn       cosine neighbours on the centred embedding, and with the rating and warrior time regressed out.

Writes results_<stem>.{txt,json} and, with --page, pages/worker_map/index.html from its template.

usage: python state_seq/worker_map.py --emb state_seq/runs/players_all_seat/emb_qw_ctx_time_head_seat_f-1.npz --page
"""
import argparse
import collections
import json
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import build_intents as BI  # noqa: E402

WSLOT = [1, 2, 3, 4, 6, 7, 8, 9]
W_CLASS = np.array([0, 1, 2, 3, 3, 2, 1, 0])


FORMS = ('drone', 'warrior', 'speed_warrior')


def worker_profiles(cache, intents, form=None):
    """{user_id: dict(games, counts per game (A,), states, wings, speed, inner)} over the whole cache. form (0 drone,
    1 warrior, 2 speed warrior): action counts only from states where the worker is in that form."""
    d = os.path.join(cache, 'all')
    off = np.load(os.path.join(d, 'game_offsets.npy'))
    W = np.load(os.path.join(d, 'workers.npy'))                     # (n_games, 8) slot order, -1 unknown
    nx = np.load(os.path.join(d, intents, 'int_next.npy'), mmap_mode='r')
    S = np.load(os.path.join(d, 'seat_state.npy'), mmap_mode='r')   # (n, 8, 4) is_bot, food, speed, wings
    K = len(BI.ACTION_SETS[intents][0])
    G = len(off) - 1
    lens = np.diff(off)
    last = np.zeros(int(off[-1]), bool); last[off[1:] - 1] = True
    gi_all = np.repeat(np.arange(G), lens)
    acc = collections.defaultdict(lambda: np.zeros(K)); games = collections.Counter()
    st = collections.defaultdict(lambda: np.zeros(5))                # states, wings, speed, inner, wings & speed
    for c, slot in enumerate(WSLOT):
        a = np.asarray(nx[:, slot]).astype(np.int64)
        occ = last | np.r_[a[1:] != a[:-1], True]
        s = np.asarray(S[:, c])
        if form is not None:
            occ &= (s[:, 3] > 0) * (1 + (s[:, 2] > 0)) == form
        cnt = np.zeros((G, K)); np.add.at(cnt, (gi_all[occ], a[occ]), 1)
        wings = np.add.reduceat(s[:, 3].astype(np.int64), off[:-1]); speed = np.add.reduceat(s[:, 2].astype(np.int64), off[:-1])
        sw = np.add.reduceat((s[:, 3] & s[:, 2]).astype(np.int64), off[:-1])
        u = W[:, c]
        for g in np.flatnonzero(u >= 0):
            uu = int(u[g])
            acc[uu] += cnt[g]; games[uu] += 1
            st[uu] += (lens[g], wings[g], speed[g], lens[g] * (W_CLASS[c] >= 2), sw[g])
    return {u: dict(games=games[u], counts=acc[u] / games[u], states=st[u][0], wings=st[u][1] / st[u][0],
                    speed=st[u][2] / st[u][0], inner=st[u][3] / st[u][0], sw=st[u][4] / st[u][0]) for u in acc}


ROLES = ('Speed-warrior main', 'Warrior main', 'Drone main')


def main_role(wings, sw, drone_below=0.30, speed_share=0.5):
    """0 speed-warrior main, 1 warrior main, 2 drone main: drone main under drone_below of moments with wings,
    otherwise by whether at least speed_share of the warrior time also had speed."""
    return np.where(wings < drone_below, 2, np.where(sw >= speed_share * wings, 0, 1))


def tournaments_since(kqts, since):
    """{user_id: distinct tournaments played as a drone since the date} (KQTrueSkill corpus: HiveMind tournament_id,
    or the legacy tournament cabinet)."""
    g = pd.read_csv(os.path.join(kqts, 'data', 'corpus', 'games.csv.gz'), low_memory=False,
                    usecols=['start', 'tournament_id', 'cabinet', 'blue_drones', 'gold_drones'])
    g['k'] = g.tournament_id.astype('Int64').astype(str).where(
        g.tournament_id.notna(), g.cabinet.where(g.cabinet.astype(str).str.startswith('legacy:')))
    g = g[g.k.notna() & (pd.to_datetime(g.start, utc=True, format='ISO8601') >= pd.Timestamp(since, tz='UTC'))]
    rows = [(int(u), k) for col in ('blue_drones', 'gold_drones') for d, k in zip(g[col], g.k) if isinstance(d, str)
            for u in d.split()]
    return pd.DataFrame(rows, columns=['u', 'k']).groupby('u').k.nunique().to_dict()


def resid(X, Z):
    """X with the least-squares part explained by the columns of Z (plus a constant) removed."""
    Z1 = np.c_[np.ones(len(Z)), Z]
    return X - Z1 @ np.linalg.lstsq(Z1, X, rcond=None)[0]


def neighbours(X, k=8):
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    C = Xn @ Xn.T; np.fill_diagonal(C, -9)
    o = np.argsort(-C, 1)[:, :k]
    return [[[int(j), round(float(C[i, j]), 2)] for j in o[i]] for i in range(len(X))]


def main(argv=None):
    from scipy.stats import spearmanr
    from sklearn.cluster import KMeans
    from sklearn.linear_model import LogisticRegression, RidgeCV
    from sklearn.metrics import r2_score, silhouette_score
    from sklearn.model_selection import cross_val_predict, cross_val_score

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--emb', required=True)
    ap.add_argument('--cache', default=os.path.join(HERE, 'cache_scale', 'queens'))
    ap.add_argument('--kqts', default='/home/rrenaud/KQTrueSkill')
    ap.add_argument('--intents', default='intents_skd', choices=tuple(BI.ACTION_SETS))
    ap.add_argument('--min-games', type=int, default=100)
    ap.add_argument('--min-tournaments', type=int, default=3, help='only workers who played drone in at least this many '
                    'tournaments since --since (0: no filter)')
    ap.add_argument('--since', default=str((pd.Timestamp.now(tz='America/Los_Angeles') - pd.Timedelta(days=365)).date()))
    ap.add_argument('--k', type=int, default=5)
    ap.add_argument('--cluster-names', default='', help='comma-separated names for the k-means groups, in order')
    ap.add_argument('--min-share', type=float, default=0.002, help='actions shown: mean share at least this')
    ap.add_argument('--page', action='store_true', help='write pages/worker_map/index.html')
    ap.add_argument('--fit-note', default='', help='what the embeddings were fitted on, for the page')
    ap.add_argument('--form', default='', choices=('',) + FORMS, help="'+forms' embeddings: map this form's embedding")
    ap.add_argument('--min-form-states', type=int, default=5000, help='--form: training states in that form, at least')
    ap.add_argument('--out-html', default='', help='page path (default pages/worker_map/index.html)')
    ap.add_argument('--title', default=''); ap.add_argument('--headline', default=''); ap.add_argument('--lede', default='')
    ap.add_argument('--nav', default='', help='HTML inserted at the top of the header')
    a = ap.parse_args(argv)
    ACTIONS = BI.ACTION_SETS[a.intents][0]

    z = np.load(a.emb)
    R = json.load(open(os.path.join(a.kqts, 'results', 'ratings.json')))['players']
    rd = {p['id']: p for p in R if p['role'] == 'drone'}
    anyr = {}
    for p in R:
        anyr.setdefault(p['id'], p)
    names = pd.read_csv(os.path.join(a.kqts, 'data', 'corpus', 'players.csv')).set_index('id')['name'].to_dict()
    name = lambda u: (rd.get(u) or anyr.get(u) or {}).get('name') or names.get(u) or f'player {u}'
    fi = FORMS.index(a.form) if a.form else None
    prof = worker_profiles(a.cache, a.intents, fi)

    m = (z['w_games'] >= a.min_games) & (z['w_user_id'] >= 0)
    if fi is not None:   # '+forms' embeddings: this form's embedding, workers with enough states in it
        m &= z['w_form_states'][:, fi] >= a.min_form_states
        E, U = z['w_emb_forms'][m, fi], z['w_user_id'][m].astype(int)
    else:
        E, U = z['w_emb'][m], z['w_user_id'][m].astype(int)
    nt = tournaments_since(a.kqts, a.since)
    keep = np.array([u in prof and nt.get(int(u), 0) >= a.min_tournaments for u in U]); E, U = E[keep], U[keep]
    NT = np.array([nt.get(int(u), 0) for u in U])
    G = np.array([prof[u]['games'] for u in U])
    X = E - E.mean(0)
    _, S, Vt = np.linalg.svd(X, full_matrices=False)
    P = X @ Vt.T; var = S ** 2 / (S ** 2).sum()
    mu = np.array([rd[u]['mu'] if u in rd else np.nan for u in U])
    scene = np.array([(rd.get(u) or anyr.get(u) or {}).get('scene') or '' for u in U], object)
    wings = np.array([prof[u]['wings'] for u in U]); speed = np.array([prof[u]['speed'] for u in U])
    inner = np.array([prof[u]['inner'] for u in U])
    swt = np.array([prof[u]['sw'] for u in U])
    role = main_role(wings, swt)
    cnt = np.array([prof[u]['counts'] for u in U])
    acts = [i for i, x in enumerate(ACTIONS) if x != 'none']
    share = cnt[:, acts] / cnt[:, acts].sum(1, keepdims=True)
    show = [j for j in range(len(acts)) if share[:, j].mean() >= a.min_share]
    acts = [acts[j] for j in show]; share = share[:, show]; share = share / share.sum(1, keepdims=True)
    has = ~np.isnan(mu)
    # flip each axis so that it correlates positively with warrior time (axis 1) or the rating (others) -- display only
    for i in range(P.shape[1]):
        ref = wings if i == 0 else np.where(has, mu, np.nanmean(mu))
        if spearmanr(P[:, i], ref)[0] < 0:
            P[:, i] *= -1
    L = [f'{a.emb}: {len(U)} workers with >= {a.min_games} seat-games in the fit (of {int((z["w_user_id"] >= 0).sum())}) '
         f'and >= {a.min_tournaments} tournaments as a drone since {a.since}, {int(has.sum())} with a drone rating; mains: ' +
         ', '.join(f'{n} {int((role == i).sum())}' for i, n in enumerate(ROLES)), '']
    out = dict(emb=a.emb, n=len(U), min_games=a.min_games)
    ax = []
    for i in range(4):
        r = dict(var=float(var[i]), rho_rating=float(spearmanr(P[has, i], mu[has])[0]),
                 rho_wings=float(spearmanr(P[:, i], wings)[0]), rho_speed=float(spearmanr(P[:, i], speed)[0]),
                 rho_inner=float(spearmanr(P[:, i], inner)[0]), rho_games=float(spearmanr(P[:, i], G)[0]))
        ax.append(r)
        L.append(f'axis {i + 1}: {r["var"]:.1%} of variance; Spearman rating {r["rho_rating"]:+.2f}, warrior time '
                 f'{r["rho_wings"]:+.2f}, speed time {r["rho_speed"]:+.2f}, inner seat {r["rho_inner"]:+.2f}, '
                 f'games {r["rho_games"]:+.2f}')
        acr = [(spearmanr(P[:, i], share[:, j])[0], ACTIONS[acts[j]]) for j in range(len(acts))]
        acr.sort()
        L.append('    lower: ' + ', '.join(f'{n} {c:+.2f}' for c, n in acr[:4]) + ' | higher: ' +
                 ', '.join(f'{n} {c:+.2f}' for c, n in acr[::-1][:4]))
    out['axes'] = ax
    r2 = float(r2_score(mu[has], cross_val_predict(RidgeCV(alphas=np.logspace(-3, 3, 13)), X[has], mu[has], cv=10)))
    r2w = float(r2_score(wings, cross_val_predict(RidgeCV(alphas=np.logspace(-3, 3, 13)), X, wings, cv=10)))
    out.update(r2_rating=r2, r2_wings=r2w)
    L.append(f'CV R^2 from the embedding: drone rating {r2:.2f}, warrior time {r2w:.2f}')
    sc = collections.Counter(scene[scene != '']); top = [s for s, c in sc.items() if c >= 8]
    k_ = np.isin(scene, top)
    if len(top) >= 2:
        acc = float(cross_val_score(LogisticRegression(max_iter=3000), X[k_], scene[k_].astype(str), cv=5).mean())
        rng = np.random.default_rng(0)
        shf = [cross_val_score(LogisticRegression(max_iter=3000), X[k_], rng.permutation(scene[k_].astype(str)), cv=5).mean()
               for _ in range(20)]
        out.update(scene_acc=acc, scene_shuffled=float(np.mean(shf)), scenes={s: sc[s] for s in top})
        L.append(f'home scene: CV accuracy {acc:.2f} vs shuffled {np.mean(shf):.2f}; {len(top)} scenes with >= 8 workers')
    sil = {k: float(silhouette_score(X, KMeans(k, n_init=20, random_state=0).fit_predict(X))) for k in range(2, 9)}
    km = KMeans(a.k, n_init=50, random_state=0).fit(X)
    lab = km.labels_
    out['silhouette'] = sil
    L.append('k-means silhouette: ' + ', '.join(f'k={k} {v:.3f}' for k, v in sil.items()))
    avg = share.mean(0)
    names_cl = a.cluster_names.split(',') if a.cluster_names else [f'Group {i + 1}' for i in range(a.k)]
    cls = []
    for c in range(a.k):
        i = lab == c
        dlt = share[i].mean(0) - avg
        o = np.argsort(-np.abs(dlt))[:5]
        cl = dict(name=names_cl[c], n=int(i.sum()), roles=[int((role[i] == r).sum()) for r in range(3)], rating=float(np.nanmean(mu[i])) if has[i].any() else None,
                  wings=float(wings[i].mean()), top=[(ACTIONS[acts[j]], round(float(dlt[j]) * 100, 2)) for j in o],
                  examples=[name(int(u)) for u in U[i][np.argsort(-G[i])][:6]])
        cls.append(cl)
        L.append(f'group {c} {cl["name"]}: {cl["n"]} workers, mean rating {cl["rating"] if cl["rating"] is None else round(cl["rating"], 2)}, '
                 f'warrior time {cl["wings"]:.2f}, mains {cl["roles"]}; ' + ', '.join(f'{n} {v:+.1f}pt' for n, v in cl['top']) +
                 '; e.g. ' + ', '.join(cl['examples']))
    out['clusters'] = cls
    Xr = resid(X, np.c_[np.where(has, mu, np.nanmean(mu)), has, wings])
    nn, nns = neighbours(X), neighbours(Xr)
    rows = []
    for j, u in enumerate(U):
        rows.append([name(int(u)), scene[j], None if np.isnan(mu[j]) else round(float(mu[j]), 3), int(G[j]), int(lab[j]),
                     *[round(float(v), 4) for v in P[j, :4]], [round(float(v), 4) for v in share[j]],
                     round(float(wings[j]), 3), round(float(speed[j]), 3), round(float(inner[j]), 3),
                     round(float(swt[j]), 3), int(role[j]), int(NT[j])])
    out['workers'] = [dict(id=int(u), name=r[0], scene=r[1], rating=r[2], games=r[3], cluster=r[4], pc=r[5:9],
                           wings=r[10], speed=r[11], inner=r[12], sw=r[13], role=ROLES[r[14]], tournaments=r[15])
                      for u, r in zip(U, rows)]
    txt = '\n'.join(L)
    print(txt)
    stem = os.path.join(HERE, 'results_' + os.path.basename(os.path.dirname(a.emb)) + '_' +
                        os.path.basename(a.emb)[:-4] + (f'_{a.form}' if a.form else '') + '_workermap')
    open(stem + '.txt', 'w').write(txt + '\n')
    json.dump(out, open(stem + '.json', 'w'), indent=1)
    if a.page:
        top_sc = [s for s, _ in sc.most_common(3)]
        rated = mu[has]
        cuts = [round(float(x), 2) for x in np.quantile(rated, [1 / 3, 2 / 3])]
        D = dict(meta=dict(acts=[ACTIONS[j] for j in acts], var=[round(float(v) * 100, 1) for v in var[:4]],
                           ax=[{kk: round(v, 2) for kk, v in r.items()} for r in ax], r2=round(r2, 2), r2w=round(r2w, 2),
                           scene_acc=round(out.get('scene_acc', 0) * 100), scene_chance=round(out.get('scene_shuffled', 0) * 100),
                           clusters=[c['name'] for c in cls], cl=[dict(n=c['n'], roles=c['roles'], rating=None if c['rating'] is None else round(c['rating'], 2),
                                                                       wings=round(c['wings'], 2)) for c in cls],
                           k=a.k, sil=round(sil[a.k], 2), top=top_sc, cuts=cuts, min_games=a.min_games, n_all=int((z['w_user_id'] >= 0).sum()),
                           fit=a.fit_note, dim=int(E.shape[1]), roles=list(ROLES), min_t=a.min_tournaments, since=a.since,
                           nroles=[int((role == i).sum()) for i in range(3)]),
                 W=rows, nn=nn, nns=nns)
        pd_ = os.path.join(HERE, 'pages', 'worker_map')
        tpl = open(os.path.join(pd_, 'template.html')).read()
        html = tpl.replace('__DATA__', json.dumps(D, ensure_ascii=False, separators=(',', ':')))
        for key, new in (('title', a.title), ('h1', a.headline), ('lede', a.lede)):   # per-page header text
            if not new:
                continue
            pat = {'title': r'<title>.*?</title>', 'h1': r'<h1>.*?</h1>', 'lede': r'(<header class="band"><div class="wrap">\s*<h1>.*?</h1>\s*)<p>.*?</p>'}[key]
            rep = {'title': f'<title>{new}</title>', 'h1': f'<h1>{new}</h1>', 'lede': None}[key]
            html = re.sub(pat, (lambda mm: mm.group(1) + f'<p>{new}</p>') if key == 'lede' else (lambda mm, r=rep: r), html, count=1, flags=re.S)
        if a.nav:
            html = html.replace('<header class="band"><div class="wrap">', '<header class="band"><div class="wrap">' + a.nav, 1)
        out = a.out_html or os.path.join(pd_, 'index.html')
        os.makedirs(os.path.dirname(out), exist_ok=True)
        open(out, 'w').write(html)
        print('wrote', out)


if __name__ == '__main__':
    main()

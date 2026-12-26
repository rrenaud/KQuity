#!/usr/bin/env python3
"""Validity checks for the per-form worker embeddings ('+forms': drone / warrior / speed warrior), following
PLAYER_EMBEDDINGS_VALIDITY.md, "Applying this to per-role embeddings". Sections (--part, comma-separated):

  leak       1. the form selector at row t is worker_form(seat_state[t]); per form, how often row t+1's form differs,
                what the slot's target is on those transition rows, and whether the per-team multiset of forms
                matches the (power-sorted) feature row t rather than t+1.
  model      2./3. per form, on the fold-0 test rows of --run: NCE of seat-class x form and seat-class x flags count
                tables (fitted on the other folds), next to every model config found in the run (anonymous-worker,
                single embedding, wd24, forms), with paired game-bootstrap 95% intervals for the differences.
  counts     4. training states per worker per form (w_form_states): how many workers clear each threshold.
  content    6. per form's embedding (and the single embedding): CV R^2 of the drone rating and of warrior time,
                PC1's Spearman with them, home-scene accuracy against a shuffled baseline.
  crossform  7. is a worker's drone vector related to their warrior vector? Linear CKA, RSA and Procrustes
                re-identification between the two forms' spaces, against a permutation null.
  stability  5. per form, the worker_stability.py statistics across the +forms disjoint and half-overlap fits
                (players_half{01,23,12}_forms), next to the single-embedding fits (players_half{01,23,12}) on the
                same workers, overall and by the worker's training states in that form.

Writes results_form_validity_<part>.{txt,json}.

usage: python state_seq/form_validity.py --part leak,model,counts,content,crossform
       python state_seq/form_validity.py --part stability
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from worker_stability import cos_mat, knn, procrustes, resid  # noqa: E402

CACHE = os.path.join(HERE, 'cache_scale', 'queens', 'all')
WSLOT = [1, 2, 3, 4, 6, 7, 8, 9]
W_CLASS = np.array([0, 1, 2, 3, 3, 2, 1, 0])
FORMS = ('drone', 'warrior', 'speed_warrior')
KQTS = '/home/rrenaud/KQTrueSkill'


def form_of(S):
    """(..., 4) seat flags (is_bot, food, speed, wings) -> form (0 drone, 1 warrior, 2 speed warrior)."""
    S = np.asarray(S)
    return (S[..., 3] > 0).astype(np.int64) * (1 + (S[..., 2] > 0))


def cache_arrays():
    off = np.load(os.path.join(CACHE, 'game_offsets.npy'))
    gid = np.load(os.path.join(CACHE, 'game_ids.npy'), mmap_mode='r')[off[:-1]].astype(np.int64)
    S = np.load(os.path.join(CACHE, 'seat_state.npy'), mmap_mode='r')
    return off, gid, S


def write(name, L, out):
    stem = os.path.join(HERE, f'results_form_validity_{name}')
    open(stem + '.txt', 'w').write('\n'.join(L) + '\n')
    json.dump(out, open(stem + '.json', 'w'), indent=1)
    print('\n'.join(L), flush=True)


# ---------------------------------------------------------------- 1. leak
def part_leak(a):
    import build_intents as BI
    off, gid, S = cache_arrays()
    F = np.load(os.path.join(CACHE, a.features + '.npy'), mmap_mode='r')
    A = np.load(os.path.join(CACHE, a.intents, 'int_next.npy'), mmap_mode='r')
    acts = BI.ACTION_SETS[a.intents][0]
    rng = np.random.default_rng(0)
    gs = rng.choice(len(gid), a.leak_games, replace=False)
    rows = np.concatenate([np.arange(off[g], off[g + 1] - 1) for g in gs])
    f0, f1 = form_of(S[rows]), form_of(S[rows + 1])                       # (n, 8)
    y = np.asarray(A[rows][:, WSLOT]).astype(np.int64)
    L = [f'1. Form selector leak check ({a.intents}, {len(gs)} random games, {len(rows):,} rows x 8 worker slots).',
         'The form used at row t is worker_form(seat_state[t]); seat_state is the state before event t (seat_leak_check.py).', '']
    out = dict(games=len(gs), rows=len(rows), forms={})
    L.append(f'  {"form at t":<14} {"share":>7} {"t+1 differs":>12}   targets on the transition rows (slot\'s next action at t)')
    for f, nm in enumerate(FORMS):
        m = f0 == f
        ch = m & (f1 != f)
        top = np.bincount(y[ch], minlength=len(acts))
        o = np.argsort(-top)[:5]
        tt = ', '.join(f'{acts[i]} {top[i] / max(ch.sum(), 1):.0%}' for i in o if top[i])
        to = np.bincount(f1[ch], minlength=3)
        out['forms'][nm] = dict(share=float(m.mean()), differs=float(ch.sum() / max(m.sum(), 1)), n_transitions=int(ch.sum()),
                                to={FORMS[j]: int(to[j]) for j in range(3)}, targets={acts[i]: int(top[i]) for i in o if top[i]})
        L.append(f'  {nm:<14} {m.mean():7.1%} {ch.sum() / max(m.sum(), 1):12.3%}   {tt}')
    # per team, the multiset of forms from seat_state[t] vs the power-sorted worker block of feature rows t and t+1
    Ft, Ft1 = np.asarray(F[rows][:, :40]), np.asarray(F[rows + 1][:, :40])
    res = {}
    for team, (s0, c0) in enumerate(((0, 4), (4, 24))):
        mine = np.sort(f0[:, s0:s0 + 4], 1)
        for lab, FF in (('row_t', Ft), ('row_t1', Ft1)):
            blk = FF[:, c0:c0 + 16].reshape(-1, 4, 4)
            res[f'{("blue", "gold")[team]}_{lab}'] = float((np.sort(form_of(blk), 1) == mine).all(1).mean())
    out['feature_match'] = res
    L += ['', '  per-team multiset of forms from seat_state[t] == forms in the feature worker block of row t / row t+1:',
          '  ' + ', '.join(f'{k} {v:.4f}' for k, v in res.items())]
    write('leak', L, out)


# ---------------------------------------------------------------- 2./3. model and lookup NCE by form
def boot_diff(gs_a, gs_b, cnt, n_boot, rng):
    """Paired game bootstrap of mean(a) - mean(b), from per-game CE sums and counts; points of NCE need / entropy."""
    G = len(cnt)
    d = gs_a.sum() / cnt.sum() - gs_b.sum() / cnt.sum()
    bs = np.empty(n_boot)
    for i in range(n_boot):
        w = np.bincount(rng.integers(0, G, G), minlength=G)
        bs[i] = ((gs_a - gs_b) * w).sum() / (cnt * w).sum()
    return d, np.percentile(bs, [2.5, 97.5])


def part_model(a):
    off, gid, S = cache_arrays()
    A = np.load(os.path.join(CACHE, a.intents, 'int_next.npy'), mmap_mode='r')
    run = os.path.join(HERE, 'runs', a.run)
    res = json.load(open(os.path.join(HERE, f'results_{a.run}.json')))[str(a.fold)]
    H = res['entropy']
    cfgs = [c for c in a.cfgs.split(',') if os.path.exists(os.path.join(run, f'{c}_f{a.fold}.npz'))]
    z0 = np.load(os.path.join(run, f'{cfgs[0]}_f{a.fold}.npz'))
    rows, games = z0['rows'], z0['games']
    known = z0['known'][:, WSLOT]
    g_row = np.searchsorted(off, rows, 'right') - 1
    gi = np.searchsorted(games, g_row)                                     # games are sorted
    assert (games[gi] == g_row).all()
    Sr = np.asarray(S[rows])
    form = form_of(Sr)                                                      # (n, 8)
    y = np.asarray(A[rows][:, WSLOT]).astype(np.int64)
    K = int(y.max()) + 1
    assert (z0['act'][:, WSLOT] == y).all(), 'targets differ from the run'
    # count tables on the other folds' games
    g_all = np.arange(len(gid))
    tr_games = g_all[(gid % 5 != a.fold)]
    K = max(K, 29)
    tabs = {}
    keyf = {'class x form': lambda s: W_CLASS * 3 + form_of(s),
            'class x flags': lambda s: W_CLASS * 16 + (np.asarray(s).astype(np.int64) * [8, 4, 2, 1]).sum(-1)}
    for name, kf in keyf.items():
        C = np.zeros((64, K))
        for gch in np.array_split(tr_games, 60):
            r = np.concatenate([np.arange(off[g], off[g + 1]) for g in gch])
            k = kf(S[r]).ravel(); yy = np.asarray(A[r][:, WSLOT]).astype(np.int64).ravel()
            C += np.bincount(k * K + yy, minlength=64 * K).reshape(64, K)
        P = (C + 0.5) / (C + 0.5).sum(1, keepdims=True)
        tabs[name] = -np.log(P[kf(Sr), y]).astype(np.float32)
    ces = {f'table: {n}': v for n, v in tabs.items()}
    for c in cfgs:
        ces[c] = np.load(os.path.join(run, f'{c}_f{a.fold}.npz'))['ce'][:, WSLOT].astype(np.float32)
    G = len(games)
    out = dict(run=a.run, fold=a.fold, entropy=H, cfgs=cfgs, nce={}, diffs={})
    L = [f'2./3. Next-action NCE by form, {a.run} fold {a.fold} test rows ({G} games). NCE = CE / entropy of the role\'s '
         f'base-rate mix (workers known {H["workers known"]:.4f}, all {H["workers all"]:.4f}), as player_style.py reports.',
         'Tables: P(action | seat class, form) and P(action | seat class, is_bot, food, speed, wings), counted on the other folds.', '']
    slices = [('all forms', None)] + [(nm, f) for f, nm in enumerate(FORMS)]
    sums = {}
    H = dict(H, **{'workers unknown': H['workers all']})          # unknown slots: normalised by the all-workers entropy
    for who in ('workers known', 'workers unknown', 'workers all'):
        mk = known if who == 'workers known' else ~known if who == 'workers unknown' else np.ones_like(known)
        L.append(f'  {who}: ' + '  '.join(f'{nm} {((form == f) if f is not None else np.ones_like(mk))[mk].mean():.1%} of states'
                                         for nm, f in slices[1:]))
        L.append(f'  {"":<40}' + ''.join(f'{nm:>16}' for nm, _ in slices))
        for c, ce in ces.items():
            row = []
            for nm, f in slices:
                m = mk & ((form == f) if f is not None else True)
                cnt = np.bincount(gi, weights=m.sum(1), minlength=G)
                s = np.bincount(gi, weights=np.where(m, ce, 0).sum(1), minlength=G)
                sums[who, c, nm] = (s, cnt)
                v = s.sum() / cnt.sum() / H[who]
                out['nce'].setdefault(who, {}).setdefault(c, {})[nm] = float(v)
                row.append(v)
            L.append(f'  {c:<40}' + ''.join(f'{v:16.4f}' for v in row))
        L.append('')
    pairs = [(x, y_) for x, y_ in [('qw+ctx+time+head+seat', 'q+ctx+time+head+seat'),
                                   ('qw+ctx+time+head+seat+wd24', 'q+ctx+time+head+seat'),
                                   ('qw+ctx+time+head+seat+forms+wd8', 'q+ctx+time+head+seat'),
                                   ('qw+ctx+time+head+seat+forms+wd8', 'qw+ctx+time+head+seat'),
                                   ('qw+ctx+time+head+seat+forms+wd8', 'qw+ctx+time+head+seat+wd24'),
                                   ('qw+ctx+time+head+seat+wd24', 'qw+ctx+time+head+seat'),
                                   ('qw+ctx+time+head+seat+anonsc', 'qw+ctx+time+head+seat'),
                                   ('qw+ctx+time+head+seat+forms+wd8+anonsc', 'qw+ctx+time+head+seat+forms+wd8'),
                                   ('qw+ctx+time+head+seat+forms+wd8+anonsc', 'qw+ctx+time+head+seat'),
                                   ('qw+ctx+time+head+seat+forms+wd8', 'table: class x flags')] if x in ces and y_ in ces]
    rng = np.random.default_rng(0)
    L.append('  Differences, points of NCE (x 100), paired game bootstrap 95%:')
    for who in ('workers known', 'workers unknown', 'workers all'):
        for x, y_ in pairs:
            parts = []
            for nm, _ in slices:
                (sa, cnt), (sb, _) = sums[who, x, nm], sums[who, y_, nm]
                d, ci = boot_diff(sa, sb, cnt, a.n_boot, rng)
                d, ci = 100 * d / H[who], 100 * ci / H[who]
                out['diffs'].setdefault(who, {}).setdefault(f'{x} - {y_}', {})[nm] = dict(d=float(d), ci=[float(ci[0]), float(ci[1])])
                parts.append(f'{nm} {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]')
            L.append(f'  {who}, {x} - {y_}:\n      ' + ';  '.join(parts))
    # per worker: identity gain on their own held-out states in each form (vs the anonymous-worker model)
    anon = 'q+ctx+time+head+seat'
    if anon in ces:
        Wid = np.load(os.path.join(CACHE, 'workers.npy'))[g_row]                       # (n, 8) user ids, slot order
        zf = load_forms(a.emb_forms)
        fs_of = {int(u): fs for u, fs in zip(zf['u'], zf['fs']) if u >= 0}
        L += ['', f'  Per worker identity gain on their own test states, by form (model - {anon}, points of NCE, '
              'workers known; a worker counts in a form with >= 200 test states in it):']
        out['per_worker'] = {}
        for c in [c for c in cfgs if c.startswith('qw')]:
            for f, nm in enumerate(FORMS):
                m = known & (form == f)
                u = Wid[m]; d = (ces[c] - ces[anon])[m]
                uu, inv = np.unique(u, return_inverse=True)
                n = np.bincount(inv); g = np.bincount(inv, weights=d) / np.maximum(n, 1)
                ok = n >= 200
                g = 100 * g[ok] / H['workers known']; uu = uu[ok]
                tr = np.array([fs_of.get(int(x), np.zeros(3))[f] for x in uu])
                q = np.percentile(tr, [50]) if len(tr) else [0]
                lo, hi = tr < q[0], tr >= q[0]
                out['per_worker'].setdefault(c, {})[nm] = dict(users=uu.tolist(), gain=g.tolist(), train_states=tr.tolist())
                if len(g):
                    L.append(f'    {c:<34} {nm:<14} {len(g):3d} workers: median {np.median(g):+.2f}, share helped {np.mean(g < 0):.0%}; '
                             f'fewer train states (<{int(q[0]):,}) median {np.median(g[lo]):+.2f}, more {np.median(g[hi]):+.2f}')
    write('model', L, out)


# ---------------------------------------------------------------- embeddings helpers
def ratings():
    R = json.load(open(os.path.join(KQTS, 'results', 'ratings.json')))['players']
    rd = {p['id']: p for p in R if p['role'] == 'drone'}
    anyr = {}
    for p in R:
        anyr.setdefault(p['id'], p)
    return rd, anyr


def load_forms(path):
    z = np.load(path)
    return dict(u=z['w_user_id'].astype(int), E=z['w_emb_forms'] if 'w_emb_forms' in z else None, Es=z['w_emb'],
                fs=z['w_form_states'] if 'w_form_states' in z else None, g=z['w_games'])


def covariates(U, fs, rd, anyr):
    """rating (nan if none), has-rating, warrior time share (training states with wings), scene."""
    mu = np.array([rd[u]['mu'] if u in rd else np.nan for u in U])
    wings = (fs[:, 1] + fs[:, 2]) / fs.sum(1)
    scene = np.array([(rd.get(u) or anyr.get(u) or {}).get('scene') or '' for u in U], object)
    return mu, wings, scene


def content_stats(X, mu, wings, scene):
    from scipy.stats import spearmanr
    from sklearn.linear_model import LogisticRegression, RidgeCV
    from sklearn.model_selection import cross_val_predict, cross_val_score, KFold, StratifiedKFold
    from sklearn.metrics import r2_score
    X = X - X.mean(0)
    _, s, Vt = np.linalg.svd(X, full_matrices=False)
    P = X @ Vt.T; var = s ** 2 / (s ** 2).sum()
    has = ~np.isnan(mu)
    kf = KFold(5, shuffle=True, random_state=0)
    rid = lambda: RidgeCV(alphas=np.logspace(-3, 3, 13))
    r2 = r2_score(mu[has], cross_val_predict(rid(), X[has], mu[has], cv=kf)) if has.sum() > 20 else np.nan
    r2w = r2_score(wings, cross_val_predict(rid(), X, wings, cv=kf))
    pcs = [dict(var=float(var[i]), rho_rating=float(spearmanr(P[has, i], mu[has])[0]), rho_wings=float(spearmanr(P[:, i], wings)[0]))
           for i in range(min(3, X.shape[1]))]
    vals, cnts = np.unique(scene, return_counts=True)
    ok = np.isin(scene, vals[(cnts >= 5) & (vals != '')])
    sc = dict(n=int(ok.sum()), n_scenes=int(((cnts >= 5) & (vals != '')).sum()))
    if ok.sum() > 30 and sc['n_scenes'] >= 2:
        skf = StratifiedKFold(5, shuffle=True, random_state=0)
        lr = lambda: LogisticRegression(max_iter=2000, C=1.0)
        sc['acc'] = float(cross_val_score(lr(), X[ok], scene[ok], cv=skf).mean())
        rng = np.random.default_rng(0)
        sc['acc_shuffled'] = float(np.mean([cross_val_score(lr(), X[ok], rng.permutation(scene[ok]), cv=skf).mean() for _ in range(5)]))
        sc['majority'] = float(cnts[(cnts >= 5) & (vals != '')].max() / ok.sum())
    return dict(n=len(X), r2_rating=float(r2), r2_wings=float(r2w), pcs=pcs, scene=sc)


# ---------------------------------------------------------------- 4. counts
def part_counts(a):
    z = load_forms(a.emb_forms)
    m = z['u'] >= 0
    fs, g = z['fs'][m], z['g'][m]
    L = [f'4. Training states per worker per form ({a.emb_forms}, {m.sum()} workers with an embedding, >= {a.min_games} games).', '']
    out = dict(n=int(m.sum()), thresholds={})
    th = [1000, 2000, 5000, 10000, 20000, 50000, 100000]
    L.append(f'  {"states >=":<16}' + ''.join(f'{t:>9,}' for t in th))
    for f, nm in enumerate(FORMS):
        c = [int((fs[:, f] >= t).sum()) for t in th]
        out['thresholds'][nm] = dict(zip(map(str, th), c))
        L.append(f'  {nm:<16}' + ''.join(f'{x:9d}' for x in c))
    q = np.percentile(fs, [10, 25, 50, 75, 90], axis=0)
    L += ['', '  percentiles (10/25/50/75/90) of training states: ' +
          '; '.join(f'{nm} ' + '/'.join(f'{int(v):,}' for v in q[:, f]) for f, nm in enumerate(FORMS))]
    st = fs.sum(1) / np.maximum(g, 1)
    L.append(f'  median training states per seat-game: {np.median(st):.0f}')
    out['pct'] = {nm: q[:, f].tolist() for f, nm in enumerate(FORMS)}
    write('counts', L, out)


# ---------------------------------------------------------------- 6. content
def part_content(a):
    rd, anyr = ratings()
    z = load_forms(a.emb_forms)
    zs = load_forms(a.emb_single)
    m = z['u'] >= 0
    U, fs = z['u'][m], z['fs'][m]
    mu, wings, scene = covariates(U, fs, rd, anyr)
    single = dict(zip(zs['u'], zs['Es']))
    L = [f'6. What each form\'s embedding encodes ({os.path.basename(a.emb_forms)}; single = {os.path.basename(a.emb_single)}).',
         f'Workers with >= {a.min_form_states:,} training states in the form. Warrior time = share of training states with wings.',
         'CV R^2 (5-fold ridge); PC Spearman with the drone rating / warrior time; scene = home-scene accuracy (scenes with >= 5 workers).', '']
    out = {}
    for lab, f in [('single (all workers)', None)] + [(nm, i) for i, nm in enumerate(FORMS)]:
        sel = np.ones(len(U), bool) if f is None else fs[:, f] >= a.min_form_states
        if f is None:
            sel &= np.array([u in single for u in U])
            X = np.array([single[u] for u in U[sel]])
        else:
            X = z['E'][m][sel, f]
        r = content_stats(X, mu[sel], wings[sel], scene[sel])
        out[lab] = r
        sc = r['scene']
        L.append(f'  {lab:<22} n {r["n"]:4d}  R^2 rating {r["r2_rating"]:+.2f}  warrior time {r["r2_wings"]:+.2f}  ' +
                 '  '.join(f'PC{i + 1} {p["var"]:.0%} (rating {p["rho_rating"]:+.2f}, wt {p["rho_wings"]:+.2f})' for i, p in enumerate(r['pcs'])) +
                 (f'  scene {sc["acc"]:.2f} vs shuffled {sc["acc_shuffled"]:.2f} (majority {sc["majority"]:.2f})' if 'acc' in sc else ''))
    # the drone form restricted to the same workers as the single embedding, by drone main / not
    write('content', L, out)


# ---------------------------------------------------------------- 7. cross-form
def cka(A, B):
    return float(np.linalg.norm(A.T @ B) ** 2 / (np.linalg.norm(A.T @ A) * np.linalg.norm(B.T @ B)))


def part_crossform(a):
    from scipy.stats import spearmanr
    rd, anyr = ratings()
    z = load_forms(a.emb_forms)
    m = z['u'] >= 0
    U, fs, E = z['u'][m], z['fs'][m], z['E'][m]
    mu, wings, _ = covariates(U, fs, rd, anyr)
    L = ['7. Cross-form consistency: is a worker\'s vector in one form related to their vector in another?',
         f'Workers with >= {a.min_form_states:,} training states in both forms; null: rows of one form permuted (200 times).', '']
    out = {}
    rng = np.random.default_rng(0)
    for f1, f2 in [(0, 1), (0, 2), (1, 2)]:
        sel = (fs[:, f1] >= a.min_form_states) & (fs[:, f2] >= a.min_form_states)
        n = int(sel.sum())
        if n < 20:
            continue
        X, Y = E[sel, f1] - E[sel, f1].mean(0), E[sel, f2] - E[sel, f2].mean(0)
        has = ~np.isnan(mu[sel])
        Z = np.c_[np.where(has, mu[sel], np.nanmean(mu[sel])), has, wings[sel]]
        Xr, Yr = resid(X, Z), resid(Y, Z)
        iu = np.triu_indices(n, 1)

        def stats(X, Y):
            C = cos_mat(np.r_[X, Y @ procrustes(X, Y)])[:n, n:]
            return dict(cka=cka(X, Y), rsa=float(spearmanr(cos_mat(X)[iu], cos_mat(Y)[iu])[0]),
                        reid=float(np.mean(np.argmax(C, 0) == np.arange(n))), self_cos=float(np.median(np.diag(C))))
        r = dict(n=n, raw=stats(X, Y), resid=stats(Xr, Yr))
        for k in ('raw', 'resid'):
            A_, B_ = (X, Y) if k == 'raw' else (Xr, Yr)
            nul = [stats(A_, B_[rng.permutation(n)]) for _ in range(200)]
            r[k + '_null'] = {s: [float(np.percentile([d[s] for d in nul], 50)), float(np.percentile([d[s] for d in nul], 95))]
                              for s in ('cka', 'rsa', 'reid', 'self_cos')}
        out[f'{FORMS[f1]}~{FORMS[f2]}'] = r
        for k in ('raw', 'resid'):
            s, nl = r[k], r[k + '_null']
            L.append(f'  {FORMS[f1]} ~ {FORMS[f2]} ({k}{", rating + warrior time regressed out" if k == "resid" else ""}), n {n}: ' +
                     ', '.join(f'{st} {s[st]:.3f} (null median {nl[st][0]:.3f}, 95th {nl[st][1]:.3f})' for st in ('cka', 'rsa', 'reid', 'self_cos')))
    write('crossform', L, out)


# ---------------------------------------------------------------- 5. stability
def pair_stats(X, Y, Xr, Yr, k, seed_ref):
    from scipy.stats import spearmanr
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score
    n = len(X)
    iu = np.triu_indices(n, 1)
    C = cos_mat(np.r_[X, Y @ procrustes(X, Y)])[:n, n:]
    nx, ny, nxr, nyr = knn(X, k), knn(Y, k), knn(Xr, k), knn(Yr, k)
    PX = X @ np.linalg.svd(X, full_matrices=False)[2][:3].T
    PY = Y @ np.linalg.svd(Y, full_matrices=False)[2][:3].T
    ari = {kk: float(adjusted_rand_score(KMeans(kk, n_init=20, random_state=0).fit_predict(X),
                                         KMeans(kk, n_init=20, random_state=0).fit_predict(Y))) for kk in (2, 3, 5)}
    return dict(n=n, rsa=float(spearmanr(cos_mat(X)[iu], cos_mat(Y)[iu])[0]),
                rsa_resid=float(spearmanr(cos_mat(Xr)[iu], cos_mat(Yr)[iu])[0]), cka=cka(X, Y),
                reid=float(np.mean(np.argmax(C, 0) == np.arange(n))), self_cos=float(np.median(np.diag(C))),
                nn=float(np.mean([len(set(nx[p]) & set(ny[p])) / k for p in range(n)])),
                nn_resid=float(np.mean([len(set(nxr[p]) & set(nyr[p])) / k for p in range(n)])),
                ari=ari, ari_seed=seed_ref(X), pc=[float(abs(spearmanr(PX[:, c], PY[:, c])[0])) for c in range(3)],
                self_cos_each=np.diag(C).tolist())


def seed_ref(X):
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score
    return {kk: float(adjusted_rand_score(KMeans(kk, n_init=20, random_state=0).fit_predict(X),
                                          KMeans(kk, n_init=20, random_state=1).fit_predict(X))) for kk in (2, 3, 5)}


def part_stability(a):
    rd, anyr = ratings()
    halves = a.halves.split(',')
    ff = {h: load_forms(os.path.join(HERE, 'runs', f'players_half{h}_forms', 'emb_qw_ctx_time_head_seat_forms_wd8_f4.npz')) for h in halves}
    ss = {h: load_forms(os.path.join(HERE, 'runs', f'players_half{h}', 'emb_qw_ctx_time_head_seat_f4.npz')) for h in halves}
    L = [f'5. Stability per form across the +forms fits on game parts {halves} (test part 4), next to the single-embedding fits '
         'on the same workers.', f'Workers in every fit with >= {a.min_form_states:,} training states in the form in each fit; '
         'statistics as worker_stability.py; k-NN k = 8; resid: drone rating, has-rating and warrior time regressed out.', '']
    out = {}
    pairs = list(itertools.combinations(halves, 2))
    for f, nm in enumerate(FORMS):
        maps = {h: {u: i for i, u in enumerate(ff[h]['u']) if u >= 0} for h in halves}
        smaps = {h: {u: i for i, u in enumerate(ss[h]['u']) if u >= 0} for h in halves}
        U = [u for u in maps[halves[0]] if all(u in maps[h] and u in smaps[h] and ff[h]['fs'][maps[h][u], f] >= a.min_form_states
                                               for h in halves)]
        U = np.array(U)
        if len(U) < 20:
            L.append(f'  {nm}: only {len(U)} workers'); continue
        fs_min = np.min([[ff[h]['fs'][maps[h][u], f] for u in U] for h in halves], 0)
        fs_all = np.mean([[ff[h]['fs'][maps[h][u]] for u in U] for h in halves], 0)
        mu, wings, _ = covariates(U, fs_all, rd, anyr)
        has = ~np.isnan(mu)
        Z = np.c_[np.where(has, mu, np.nanmean(mu)), has, wings]
        res = {}
        for kind in ('form', 'single'):
            X = {h: (np.array([ff[h]['E'][maps[h][u], f] for u in U]) if kind == 'form'
                     else np.array([ss[h]['Es'][smaps[h][u]] for u in U])) for h in halves}
            X = {h: x - x.mean(0) for h, x in X.items()}
            Xr = {h: resid(x, Z) for h, x in X.items()}
            res[kind] = {f'{p}-{q}': pair_stats(X[p], X[q], Xr[p], Xr[q], 8, seed_ref) for p, q in pairs}
        out[nm] = dict(n=len(U), users=U.tolist(), form_states_min=fs_min.tolist(), **res)
        L.append(f'  {nm}: {len(U)} workers (chance re-id {1 / len(U):.3f}, chance 8-NN {8 / (len(U) - 1):.3f})')
        for kind in ('form', 'single'):
            for pr, r in res[kind].items():
                L.append(f'    {kind:<6} {pr} {"disjoint" if not set(pr.split("-")[0]) & set(pr.split("-")[1]) else "half-overlap":<12} '
                         f'rsa {r["rsa"]:.3f} resid {r["rsa_resid"]:.3f} cka {r["cka"]:.3f} reid {r["reid"]:.3f} self_cos {r["self_cos"]:.3f} '
                         f'nn {r["nn"]:.3f} resid {r["nn_resid"]:.3f} pc {",".join(f"{v:.2f}" for v in r["pc"])} '
                         f'ari k2/3/5 {r["ari"][2]:.2f}/{r["ari"][3]:.2f}/{r["ari"][5]:.2f} (seed ref {r["ari_seed"][2]:.2f}/{r["ari_seed"][3]:.2f}/{r["ari_seed"][5]:.2f})')
        # per worker: self cosine on the disjoint pair by states in this form
        dj = [f'{p}-{q}' for p, q in pairs if not set(p) & set(q)]
        if dj:
            sc_f, sc_s = np.array(res['form'][dj[0]]['self_cos_each']), np.array(res['single'][dj[0]]['self_cos_each'])
            edges = np.unique(np.percentile(fs_min, [0, 25, 50, 75, 100]).astype(int))
            b = np.clip(np.searchsorted(edges, fs_min, 'right') - 1, 0, len(edges) - 2)
            L.append(f'    disjoint pair {dj[0]}, median self cosine by the worker\'s fewest {nm} states in a fit:')
            for i in range(len(edges) - 1):
                mm = b == i
                L.append(f'      {edges[i]:>9,}-{edges[i + 1]:<9,} n {mm.sum():3d}: form {np.median(sc_f[mm]):+.2f}, single {np.median(sc_s[mm]):+.2f}')
        L.append('')
    write('stability', L, out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--part', default='leak,model,counts,content,crossform')
    ap.add_argument('--run', default='players_skdbg')
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--intents', default='intents_skdbg')
    ap.add_argument('--features', default='features60_lag')
    ap.add_argument('--cfgs', default='q+ctx+time+head+seat,qw+ctx+time+head+seat,qw+ctx+time+head+seat+wd24,'
                                      'qw+ctx+time+head+seat+forms+wd8,qw+ctx+time+head+seat+anonsc,'
                                      'qw+ctx+time+head+seat+forms+wd8+anonsc')
    ap.add_argument('--emb-forms', default=os.path.join(HERE, 'runs', 'players_skdbg', 'emb_qw_ctx_time_head_seat_forms_wd8_f0.npz'))
    ap.add_argument('--emb-single', default=os.path.join(HERE, 'runs', 'players_skdbg', 'emb_qw_ctx_time_head_seat_f0.npz'))
    ap.add_argument('--halves', default='01,23,12')
    ap.add_argument('--min-form-states', type=int, default=5000)
    ap.add_argument('--min-games', type=int, default=50)
    ap.add_argument('--leak-games', type=int, default=5000)
    ap.add_argument('--n-boot', type=int, default=1000)
    a = ap.parse_args(argv)
    for p in a.part.split(','):
        globals()[f'part_{p}'](a)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Which directions of the learned queen-embedding space change predicted play?

Inputs (queen_swap.py / queen_boot.py on the all-games queens_all_skd ids+ctx+time model, top 30 KQTrueSkill
queens with >= 200 side-games and queen in >= 2 tournaments):
  runs/<run>/swap_top30_t2.npz         A[o, j, k] = sum over owner o's states of p_j . log p_k, NS[o]
  runs/<run>/swap_top30_t2_items.npz   the same sums per (game, side) item (for game resampling)
  runs/<run>/swap_top30_t2_boot.npz    the same measurement after refitting the 30 embeddings on Poisson-
                                       reweighted games (rep -1 original, 0 unit-weight refit, 1.. bootstrap)
  results_<run>_swap_top30_t2.json     names, KQTrueSkill rating, side-games, actual next-action shares
p_j is the model's next-action distribution for the swapped queen (her 26-way action head only, not the other
players), with the queen's embedding set to queen j's. KL(j || k) = (A_jj - A_jk) / N per state, and
symKL = (KL(j||k) + KL(k||j)) / 2: the MEAN of the two directions, in nats (the page shows x 1000).

Phase 1 (CPU, from the files above): classical MDS of D = symKL taken as squared distances, B = -1/2 H D H.
  Spectrum, negative-eigenvalue mass, effective rank; Spearman correlations of the top 4 axes with rating,
  log(side-games) and each actual action share, with permutation p-values (Westfall-Young maxT over all tests,
  and BH on per-test permutation p); stability of the top axes over random halves of the games (principal
  angles) and over the embedding refits.

Phase 2 (GPU): the Fisher metric of the queen embedding. For the swapped queen's next-action logits l(e) at a state,
J = dl/de (26 x 16, through the GRU state and the direct action prior; nothing detached) and F = diag(p) - p p^T;
G = mean over sampled states of J^T F J. To second order KL(p(e) || p(e + d)) = 1/2 d^T G d, so with our
mean-of-directions symKL, symKL(i, j) ~= 1/2 d^T G d with d = e_i - e_j. J comes from forward-mode AD
(torch.func.jvp along each of the 16 coordinate directions, through an unpacked copy of the forward pass; --fd: central finite differences instead), checked
against finite differences on a small batch. G is evaluated with each state's real queen embedding (G_own), at
each of the 30 swapped queens' embeddings (G_q, all states) and at the mean embedding of the mapped queens.
  Validation: 1/2 d^T G d vs measured symKL for the 435 pairs (G_own, G at the mean, and the pair's midpoint
  metric averaged over the pair's two endpoints, (G_i + G_j) / 2); Spearman, calibration slope, worst pairs; spread of G across base points.
  Behavioral axes: eigenvectors of Sigma^1/2 G Sigma^1/2 (Sigma: covariance of the embeddings of the queens with
  >= 200 side-games, the mapped queens), vs PCA of Sigma: principal angles, each PC's behavioral effect
  (v^T G v * variance), +/- 1 SD moves along the top axes (mean predicted action shares over the sampled states),
  correlations of the queens' axis scores with rating, log(games) and actual action shares (maxT permutation),
  nearest neighbours under centred cosine vs the G metric. Uncertainty: G from two halves of the sampled games,
  and bootstrap over the mapped queens for Sigma.

usage: python state_seq/queen_style_axes.py --phase 1 [--max-games N] [--seed 0]
       python state_seq/queen_style_axes.py --phase 2 [--max-games N] [--seed 0] [--fd]
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.linalg import subspace_angles
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from train_mlp import RUNS  # noqa: E402

TOPK = 4
MIN_SHARE = 0.005  # action-share variables: actions with mean actual share >= 0.5% among the 30 queens
INK, INK2, GRID = '#191919', '#666666', '#e7e7e7'
BLUE, RED, NEUTRAL = '#257de0', '#ec4647', '#efefef'


def symkl(A, N):
    """(K, K) symmetric KL (mean of the two directions, nats per state) from summed cross terms."""
    dg = np.diag(A)
    KL = (dg[:, None] - A) / max(N, 1)
    return (KL + KL.T) / 2


def mds(D):
    n = len(D)
    H = np.eye(n) - 1.0 / n
    B = -0.5 * H @ D @ H
    w, V = np.linalg.eigh(B)
    o = np.argsort(-w)
    return w[o], V[:, o]


def spectrum_stats(w):
    pos = w[w > 1e-12]
    p = pos / pos.sum()
    return dict(neg_mass=float(np.abs(w[w < 0]).sum() / np.abs(w).sum()),
                participation_ratio=float(pos.sum() ** 2 / (pos ** 2).sum()),
                entropy_rank=float(np.exp(-(p * np.log(p)).sum())),
                k80=int(np.searchsorted(np.cumsum(p), 0.8) + 1), k90=int(np.searchsorted(np.cumsum(p), 0.9) + 1))


def angles_deg(U, V):
    return np.degrees(subspace_angles(U, V))  # descending; the largest angle is the subspace mismatch


def spearman_cols(X, Y):
    """Spearman correlation of each column of X (n, p) with each column of Y (n, q): (p, q)."""
    rx = rankdata(X, axis=0); ry = rankdata(Y, axis=0)
    rx = (rx - rx.mean(0)) / rx.std(0); ry = (ry - ry.mean(0)) / ry.std(0)
    return rx.T @ ry / len(X)


def bh(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p)
    q = p[o] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m); out[o] = np.minimum(q, 1)
    return out


def match_axes(V_ref, V):
    """|cos| of each reference axis with the best-matching axis of V (top TOPK), greedy without reuse."""
    C = np.abs(V_ref[:, :TOPK].T @ V[:, :TOPK])
    out, used = [], set()
    for i in range(TOPK):
        j = max((j for j in range(TOPK) if j not in used), key=lambda j: C[i, j])
        used.add(j); out.append(C[i, j])
    return out


def phase1(a, rng):
    d = os.path.join(RUNS, a.run)
    stem = 'swap_top30_t2'
    meta = json.load(open(os.path.join(HERE, f'results_{a.run}_{stem}.json')))
    Q = meta['queens']; K = len(Q)
    names = [q['name'] for q in Q]
    z = np.load(os.path.join(d, stem + '.npz'))
    assert z['user_id'].tolist() == [q['id'] for q in Q]
    it = np.load(os.path.join(d, stem + '_items.npz'))
    IA, IN, games = it['A'].astype(np.float64), it['N'].astype(np.float64), it['items'][:, 0]
    ug = np.unique(games)
    if a.max_games:
        keep = np.isin(games, rng.choice(ug, min(a.max_games, len(ug)), replace=False))
        IA, IN, games = IA[keep], IN[keep], games[keep]
        ug = np.unique(games)
        A, N = IA.sum(0), IN.sum()
    else:
        A, N = z['A'].sum(0), z['NS'].sum()
    D = symkl(A, N)
    w, V = mds(D)
    st = spectrum_stats(w)
    scores = V[:, :TOPK] * np.sqrt(np.maximum(w[:TOPK], 0))

    # covariates
    acts = meta['actions']
    true = np.array(meta['true'])
    share_ok = true.mean(0) >= MIN_SHARE
    var_names = ['rating', 'log_games'] + [f'share:{x}' for x, ok in zip(acts, share_ok) if ok]
    Y = np.c_[[q['rating'] for q in Q], np.log([q['games'] for q in Q]), true[:, share_ok]]
    R = spearman_cols(V[:, :TOPK], Y)                                   # (4, M)
    P = a.perms
    ge = np.zeros_like(R); mx = np.zeros(P)
    for p in range(P):
        Rp = np.abs(spearman_cols(V[rng.permutation(K), :TOPK], Y))
        ge += Rp >= np.abs(R) - 1e-12
        mx[p] = Rp.max()
    p_raw = (ge + 1) / (P + 1)
    p_fwer = (np.array([[(mx >= abs(r) - 1e-12).sum() for r in row] for row in R]) + 1) / (P + 1)
    q_bh = bh(p_raw.ravel()).reshape(p_raw.shape)

    # stability over random halves of the games (both sides of a game together)
    S = a.splits
    half = dict(angles=np.zeros((S, TOPK)), match=np.zeros((S, TOPK)), w=np.zeros((S, 2, TOPK)))
    gidx = np.searchsorted(ug, games)
    for s in range(S):
        h = rng.random(len(ug)) < 0.5
        m = h[gidx]
        w1, V1 = mds(symkl(IA[m].sum(0), IN[m].sum()))
        w2, V2 = mds(symkl(IA[~m].sum(0), IN[~m].sum()))
        half['angles'][s] = [angles_deg(V1[:, :k], V2[:, :k]).max() for k in range(1, TOPK + 1)]
        half['match'][s] = match_axes(V1, V2)
        half['w'][s] = w1[:TOPK], w2[:TOPK]

    # stability over embedding refits (queen_boot.py): reps 1.. vs rep 0 (same refit procedure, unit weights)
    b = np.load(os.path.join(d, stem + '_boot.npz'))
    reps = b['rep'].tolist()
    Db = {r: symkl(b['A'][i].sum(0), b['N'][i].sum()) for i, r in enumerate(reps)}
    w0, V0 = mds(Db[0])
    boot = dict(reps=[r for r in reps if r >= 1], angles=[], match=[], w=[], spec=[])
    for r in boot['reps']:
        wr, Vr = mds(Db[r])
        boot['angles'].append([angles_deg(V0[:, :k], Vr[:, :k]).max() for k in range(1, TOPK + 1)])
        boot['match'].append(match_axes(V0, Vr)); boot['w'].append(wr.tolist())
        boot['spec'].append(spectrum_stats(wr))
    wo, Vo = mds(Db[-1])
    boot['orig_vs_refit0_angles'] = [float(angles_deg(Vo[:, :k], V0[:, :k]).max()) for k in range(1, TOPK + 1)]
    boot['refit0_w'] = w0.tolist(); boot['orig_subset_w'] = wo.tolist()
    boot['full_vs_subset_orig_angles'] = [float(angles_deg(V[:, :k], Vo[:, :k]).max()) for k in range(1, TOPK + 1)]
    # null reference: how aligned are two random k-dim subspaces of R^29 (centred)?
    rnd = []
    for _ in range(2000):
        G1, G2 = (rng.standard_normal((K, TOPK)) for _ in range(2))
        X1 = np.linalg.qr(G1 - G1.mean(0))[0]; X2 = np.linalg.qr(G2 - G2.mean(0))[0]  # centred, like MDS axes
        rnd.append([angles_deg(X1[:, :k], X2[:, :k]).max() for k in range(1, TOPK + 1)])
    rnd = np.array(rnd)

    res = dict(run=a.run, source=stem, queens=names, n_games=int(len(ug)), states=float(N), max_games=a.max_games,
               seed=a.seed, symkl='mean of the two directions, nats per state; queen next-action head only (26 actions)',
               D_millinats=dict(mean=float(1000 * D[np.triu_indices(K, 1)].mean()),
                                min=float(1000 * D[np.triu_indices(K, 1)].min()), max=float(1000 * D.max())),
               eigenvalues=w.tolist(), spectrum=st, scores=scores.tolist(), axes=V[:, :TOPK].tolist(),
               corr=dict(vars=var_names, rho=R.tolist(), p_perm=p_raw.tolist(), p_fwer_maxT=p_fwer.tolist(),
                         q_bh=q_bh.tolist(), perms=P),
               halves=dict(splits=S, max_angle_deg={f'top{k + 1}': np.percentile(half['angles'][:, k], [5, 50, 95]).tolist()
                                                     for k in range(TOPK)},
                           axis_match_abs_cos={f'axis{k + 1}': np.percentile(half['match'][:, k], [5, 50, 95]).tolist()
                                               for k in range(TOPK)},
                           eig_half_spread=np.percentile(half['w'].reshape(-1, TOPK), [5, 50, 95], axis=0).tolist()),
               refit=dict(reps=boot['reps'],
                          max_angle_deg={f'top{k + 1}': np.percentile(np.array(boot['angles'])[:, k], [5, 50, 95]).tolist()
                                         for k in range(TOPK)},
                          axis_match_abs_cos={f'axis{k + 1}': np.percentile(np.array(boot['match'])[:, k], [5, 50, 95]).tolist()
                                              for k in range(TOPK)},
                          eig=np.percentile(np.array(boot['w']), [5, 50, 95], axis=0).tolist(),
                          spectrum=boot['spec'], refit0_eig=boot['refit0_w'], orig_subset_eig=boot['orig_subset_w'],
                          orig_vs_refit0_angles=boot['orig_vs_refit0_angles'],
                          full_vs_subset_orig_angles=boot['full_vs_subset_orig_angles'],
                          states_per_rep=float(b['N'][0].sum())),
               random_subspace_max_angle_deg={f'top{k + 1}': np.percentile(rnd[:, k], [5, 50, 95]).tolist()
                                              for k in range(TOPK)})
    tag = f'_max{a.max_games}' if a.max_games else ''
    out = os.path.join(HERE, f'results_{a.run}_style_axes_phase1{tag}.json')
    json.dump(res, open(out, 'w'), indent=1)
    report1(res, Q, out.replace('.json', '.txt'))
    if not a.no_plots:
        plots1(res, Q, np.array(boot['w']), a, tag)
    return res


def report1(r, Q, path):
    w = np.array(r['eigenvalues']); st = r['spectrum']
    L = [f"{r['run']} {r['source']}: {len(Q)} queens, {r['n_games']} games, {r['states']:,.0f} queen states"
         f"{' (max ' + str(r['max_games']) + ' games)' if r['max_games'] else ''}",
         f"symKL ({r['symkl']}): mean {r['D_millinats']['mean']:.2f} milli-nats, "
         f"min {r['D_millinats']['min']:.2f}, max {r['D_millinats']['max']:.2f}", '',
         'MDS eigenvalues (milli-nats): ' + ' '.join(f'{1000 * x:.2f}' for x in w),
         f"negative mass {st['neg_mass']:.1%}; effective rank: participation {st['participation_ratio']:.2f}, "
         f"entropy {st['entropy_rank']:.2f}; axes for 80% / 90% of positive mass: {st['k80']} / {st['k90']}",
         'share of positive mass, top 6: ' + ' '.join(f'{x:.1%}' for x in w[:6] / w[w > 0].sum()),
         '', 'refit bootstrap (embedding uncertainty), eigenvalues 5/50/95% (milli-nats):']
    e = np.array(r['refit']['eig'])
    for k in range(6):
        L.append(f'  axis {k + 1}: {1000 * e[0, k]:.2f} / {1000 * e[1, k]:.2f} / {1000 * e[2, k]:.2f}')
    pr = [s['participation_ratio'] for s in r['refit']['spectrum']]
    L.append(f"  participation ratio over refits: {np.min(pr):.2f}-{np.max(pr):.2f}; negative mass "
             f"{min(s['neg_mass'] for s in r['refit']['spectrum']):.1%}-{max(s['neg_mass'] for s in r['refit']['spectrum']):.1%}")
    L += ['', 'stability of the top axes: largest principal angle between top-k subspaces, 5/50/95% (degrees)',
          '  k   game halves         refits vs refit 0     random subspaces']
    for k in range(TOPK):
        h = r['halves']['max_angle_deg'][f'top{k + 1}']; b = r['refit']['max_angle_deg'][f'top{k + 1}']
        n = r['random_subspace_max_angle_deg'][f'top{k + 1}']
        L.append(f'  {k + 1}   {h[0]:5.1f} {h[1]:5.1f} {h[2]:5.1f}   {b[0]:5.1f} {b[1]:5.1f} {b[2]:5.1f}       '
                 f'{n[0]:5.1f} {n[1]:5.1f} {n[2]:5.1f}')
    L.append('  single axes, |cos| with the best-matching axis, median (halves / refits): ' + ', '.join(
        f"{k + 1}: {r['halves']['axis_match_abs_cos'][f'axis{k + 1}'][1]:.2f} / "
        f"{r['refit']['axis_match_abs_cos'][f'axis{k + 1}'][1]:.2f}" for k in range(TOPK)))
    L.append(f"  original embeddings vs unit-weight refit (same subset): {['%.1f' % x for x in r['refit']['orig_vs_refit0_angles']]}")
    L.append(f"  full run vs the refit subset ({r['refit']['states_per_rep']:,.0f} states), original embeddings: "
             f"{['%.1f' % x for x in r['refit']['full_vs_subset_orig_angles']]}")
    c = r['corr']; R = np.array(c['rho']); Pf = np.array(c['p_fwer_maxT']); Qb = np.array(c['q_bh'])
    L += ['', f"Spearman of each axis with covariates ({len(c['vars'])} variables x {TOPK} axes = {R.size} tests, "
          f"{c['perms']} permutations); FWER = Westfall-Young maxT, q = BH", '']
    for k in range(TOPK):
        o = np.argsort(-np.abs(R[k]))
        L.append(f'axis {k + 1}: ' + ', '.join(f"{c['vars'][j]} {R[k, j]:+.2f} (FWER {Pf[k, j]:.3f}, q {Qb[k, j]:.3f})"
                                               for j in o[:5]))
    S = np.array(r['scores'])
    L += ['', 'queens on axes 1-4 (scores, sqrt milli-nats):']
    for i in np.argsort(-S[:, 0]):
        L.append(f"  {Q[i]['name']:<28} {Q[i]['rating']:+.2f} {Q[i]['games']:>5}  " +
                 ' '.join(f'{np.sqrt(1000) * x:+6.2f}' for x in S[i]))
    txt = '\n'.join(L)
    open(path, 'w').write(txt + '\n')
    print(txt)


def plots1(r, Q, boot_w, a, tag):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    od = os.path.join(HERE, 'plots', 'queen_style_axes'); os.makedirs(od, exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#c2c2c2', 'axes.labelcolor': INK2, 'xtick.color': INK2,
                         'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False})
    w = 1000 * np.array(r['eigenvalues']); bw = 1000 * boot_w
    # 1. spectrum
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(1, len(w) + 1)
    ax.bar(x, w, color=[BLUE if v >= 0 else RED for v in w], width=0.7)
    lo, hi = np.percentile(bw, 5, 0), np.percentile(bw, 95, 0)
    ax.vlines(x, lo, hi, color=INK, lw=1.2, label='5-95% over embedding refits')
    ax.axhline(0, color='#c2c2c2', lw=1)
    ax.set_xlabel('MDS axis'); ax.set_ylabel('eigenvalue (milli-nats)')
    ax.set_title('Spectrum of the queen-swap symKL matrix (blue positive, red negative)', color=INK, fontsize=10, loc='left')
    ax.legend(frameon=False, fontsize=9); ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(os.path.join(od, f'phase1_spectrum{tag}.png'), dpi=150); plt.close(fig)
    # 2. queens on axes 1-2, colour = rating (sequential blue)
    S = np.sqrt(1000) * np.array(r['scores'])
    fig, ax = plt.subplots(figsize=(7.5, 6))
    rt = np.array([q['rating'] for q in Q])
    sc = ax.scatter(S[:, 0], S[:, 1], c=rt, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        'b', ['#cce3fd', '#519ced', '#1757ac', '#0e3d7e']), s=[30 + q['games'] / 15 for q in Q],
        edgecolors='white', linewidths=1.5, zorder=3)
    for i, q in enumerate(Q):
        ax.annotate(''.join(ch for ch in q['name'] if ord(ch) < 0x2000).strip()[:16], (S[i, 0], S[i, 1]), fontsize=7, color=INK2, xytext=(4, 3), textcoords='offset points')
    cb = fig.colorbar(sc, ax=ax, shrink=0.7); cb.set_label('KQTrueSkill queen rating', color=INK2)
    ax.set_xlabel('MDS axis 1 (sqrt milli-nats)'); ax.set_ylabel('MDS axis 2')
    ax.set_title('Top 30 queens by how differently the model predicts them (marker size: games)', color=INK,
                 fontsize=10, loc='left')
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(os.path.join(od, f'phase1_axes12{tag}.png'), dpi=150); plt.close(fig)
    # 3. correlation heatmap, diverging blue-gray-red
    c = r['corr']; R = np.array(c['rho']); Pf = np.array(c['p_fwer_maxT'])
    fig, ax = plt.subplots(figsize=(max(7, 0.42 * len(c['vars'])), 2.9))
    cm = matplotlib.colors.LinearSegmentedColormap.from_list('d', [BLUE, NEUTRAL, RED])
    im = ax.imshow(R, cmap=cm, vmin=-1, vmax=1, aspect='auto')
    for k in range(R.shape[0]):
        for j in range(R.shape[1]):
            if Pf[k, j] < 0.05:
                ax.text(j, k, f'{R[k, j]:+.2f}', ha='center', va='center', fontsize=7, color=INK)
    ax.set_yticks(range(R.shape[0]), [f'axis {k + 1}' for k in range(R.shape[0])])
    ax.set_xticks(range(len(c['vars'])), [v.replace('share:', '') for v in c['vars']], rotation=60, ha='right', fontsize=8)
    ax.set_title('Spearman with MDS axes (numbers shown where FWER < 0.05)', color=INK, fontsize=10, loc='left')
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout(); fig.savefig(os.path.join(od, f'phase1_corr{tag}.png'), dpi=150); plt.close(fig)


# ----------------------------------------------------------------------------------------------------------------
# Phase 2: Fisher metric of the queen embedding


class _EmbOverride:
    """Forward hook on QueenGRU.emb: the model looks up the blue queens, then the gold queens; on the call for
    `side` return E (one embedding per state) instead of the table lookup."""

    def __init__(self):
        self.side, self.E, self.calls = None, None, 0

    def __call__(self, mod, inp, out):
        k = self.calls
        self.calls += 1
        return self.E if (self.E is not None and k == self.side) else out


def _p2_load(a, rng):
    import torch
    import queen_style as QS
    import train_rnn as RN
    from queen_swap import load_model
    from train_mlp import device
    dev = device()
    d = os.path.join(RUNS, a.run)
    stem = 'swap_top30_t2'
    meta = json.load(open(os.path.join(HERE, f'results_{a.run}_{stem}.json')))
    pool = QS.Pool(a.cache, a.context_file)
    z = np.load(os.path.join(d, 'emb_ids_ctx_time_f-1.npz'))
    model, info = load_model(os.path.join(d, 'ids+ctx+time_f-1.pt'), pool, dev)
    for p in model.parameters():
        p.requires_grad_(False)
    vocab = {int(u): i for i, u in enumerate(z['user_id']) if u >= 0}
    top = [q['id'] for q in meta['queens']]
    items = np.load(os.path.join(d, stem + '_items.npz'))['items']          # (game, side, owner index into top)
    ug = np.unique(items[:, 0])
    n_games = a.max_games or a.sample_games
    sel = np.sort(rng.choice(ug, min(n_games, len(ug)), replace=False))
    items = items[np.isin(items[:, 0], sel)]
    half = rng.random(len(sel)) < 0.5                                         # game halves for G's sampling noise
    half_of = dict(zip(sel.tolist(), half.tolist()))
    view = RN.Games(QS.SPLIT, None, cache=a.cache, extras='lagged', games=sel, features=a.features,
                    intents=info['intents'])
    pos = {int(g): i for i, g in enumerate(view.sel)}
    n = view.n
    vb = np.array([vocab.get(int(u), 0) for u in pool.qb]); vg = np.array([vocab.get(int(u), 0) for u in pool.qg])
    sq = (np.repeat(vb, pool.L), np.repeat(vg, pool.L))
    E = torch.as_tensor(z['emb'], device=dev)
    own_row = torch.as_tensor([vocab[u] for u in top], device=dev)
    batches = []
    for side in (0, 1):
        it = items[items[:, 1] == side]
        it = it[np.argsort(view.lengths[[pos[g] for g in it[:, 0]]])]
        for s in range(0, len(it), a.batch_games):
            ch = it[s:s + a.batch_games]
            b = view.batch([pos[g] for g in ch[:, 0]])
            qb, qg = QS.batch_queens(sq, b['idx'], n, True)
            args = QS.model_inputs(model, pool, b, n, qb, qg, dev)
            lens = np.asarray(b['lens'])
            own = E[own_row[torch.as_tensor(np.repeat(ch[:, 2], lens), device=dev)]]
            h = torch.as_tensor(np.repeat([half_of[int(g)] for g in ch[:, 0]], lens), device=dev)
            batches.append(dict(side=side, args=args, own=own, half=h, items=len(ch)))
    ov = _EmbOverride()
    model.emb.register_forward_hook(ov)
    return dict(dev=dev, model=model, ov=ov, batches=batches, E=E, z=z, vocab=vocab, top=top, meta=meta, QS=QS,
                games=sel, n_items=len(items), states=int(sum(len(bt['own']) for bt in batches)))


def _logits(S, bt, Ebase):
    """The swapped queen's next-action logits (states, 26) with her embedding set to Ebase (states, 16)."""
    S['ov'].calls, S['ov'].side, S['ov'].E = 0, bt['side'], Ebase
    out = S['model'](*bt['args'])
    S['ov'].E = None
    return out['intent'][:, S['QS'].QSLOT[bt['side']]].float()


def _logits_unpacked(S, bt, Ebase):
    """The same logits as _logits, through an unpacked copy of QueenGRU.forward (eval mode; queen-intent path only):
    the GRU runs on zero-padded sequences instead of a PackedSequence, which has no forward-mode derivative. The GRU
    is causal, so the valid positions are unchanged by the trailing padding (checked against _logits)."""
    import torch
    import train_rnn as RN
    QS, m = S['QS'], S['model']
    base, side = m.base, bt['side']
    x, extra, lens, qb, qg = bt['args'][:5]
    eb, eg = m.emb(qb), m.emb(qg)
    if side == 0:
        eb = Ebase
    else:
        eg = Ebase
    z = torch.cat([base.encoder(x), extra], 1) + m.proj(torch.cat([eb, eg], 1))
    cq = None
    if m.use_ctx:
        ctx, scene = bt['args'][5:7]
        sc = m.scene(scene)
        if m.use_time:
            era, vg = bt['args'][7:9]
            sc = torch.cat([sc, ((era - QS.ERA_MID) / QS.ERA_SCALE)[:, None], m.vg(vg)], 1)
        cb = torch.cat([ctx, sc], 1)
        cg = torch.cat([ctx[:, QS.CTX_SWAP], sc], 1)
        z = z + m.ctx_proj(cb)
        cq = cb if side == 0 else cg
    hpad = RN.to_padded(z, lens)
    for g in base.gru:
        hpad, _ = g(hpad)
    h = RN.from_padded(hpad, lens)
    intent = base.intent(h).view(-1, QS.N_PLAYERS, QS.N_ACT)[:, QS.QSLOT[side]]
    prior = m.prior(Ebase) + (m.ctx_prior(cq) if cq is not None else 0)
    return (intent + prior).float()


def _jac(S, bt, Ebase, fd=False, h=1e-3):
    """J (states, 26, 16) of the logits w.r.t. the embedding at Ebase, and the logits at Ebase."""
    import torch
    from torch.func import jvp
    D = Ebase.shape[1]
    eye = torch.eye(D, device=Ebase.device)
    cols = []
    if fd:
        with torch.no_grad():
            l0 = _logits(S, bt, Ebase)
            for k in range(D):
                cols.append((_logits(S, bt, Ebase + h * eye[k]) - _logits(S, bt, Ebase - h * eye[k])) / (2 * h))
        return torch.stack(cols, -1), l0
    t0 = torch.zeros((), device=Ebase.device)
    with torch.backends.cudnn.flags(enabled=False):  # the fused cuDNN/MIOpen RNN has no forward-mode derivative
        for k in range(D):
            l0, jk = jvp(lambda t: _logits_unpacked(S, bt, Ebase + t * eye[k]), (t0,), (torch.ones_like(t0),))
            cols.append(jk)
    return torch.stack(cols, -1), l0


def _fisher(J, logits):
    """sum over states of J^T (diag p - p p^T) J, (16, 16) float64."""
    import torch
    p = torch.softmax(logits.double(), -1)
    J = J.double()
    u = torch.einsum('sak,sa->sk', J, p)
    return torch.einsum('sak,sa,sal->kl', J, p, J) - u.T @ u


def _metric(S, base, fd, h):
    """G (and its two game halves) averaged over the sampled states, with the embedding at `base`: 'own' (each
    state's real queen) or a (16,) vector."""
    import torch
    G = torch.zeros(2, S['E'].shape[1], S['E'].shape[1], dtype=torch.float64, device=S['dev']); N = [0, 0]
    for bt in S['batches']:
        Eb = bt['own'] if isinstance(base, str) else base[None, :].expand(len(bt['own']), -1).contiguous()
        J, l0 = _jac(S, bt, Eb, fd, h)
        for hf in (0, 1):
            m = bt['half'] == bool(hf)
            if m.any():
                G[hf] += _fisher(J[m], l0[m]); N[hf] += int(m.sum())
    G = G.cpu().numpy()
    return (G[0] + G[1]) / sum(N), G[0] / N[0], G[1] / N[1]


def _mix(S, shift):
    """Mean predicted next-action distribution over the sampled states, with each state's real queen embedding
    moved by `shift` (16,)."""
    import torch
    tot, n = 0.0, 0
    with torch.no_grad():
        for bt in S['batches']:
            p = torch.softmax(_logits(S, bt, bt['own'] + shift[None, :]), -1).double()
            tot = tot + p.sum(0); n += len(p)
    return (tot / n).cpu().numpy()


def phase2_gpu(a, rng, out_npz):
    import time
    import torch
    t0 = time.time()
    S = _p2_load(a, rng)
    print(f"phase 2: {len(S['games'])} games, {S['n_items']} items, {S['states']:,} states, "
          f"{len(S['batches'])} batches; load {time.time() - t0:.0f}s", flush=True)
    D = S['E'].shape[1]
    # AD vs finite differences on a small batch
    bt = dict(S['batches'][len(S['batches']) // 2])
    m = torch.zeros(len(bt['own']), dtype=torch.bool, device=S['dev'])
    m[:min(len(m), 2000)] = True
    check = {}
    method = 'fd' if a.fd else 'jvp'
    Jf, lf = _jac(S, bt, bt['own'], fd=True, h=a.fd_step)
    Jf2, _ = _jac(S, bt, bt['own'], fd=True, h=a.fd_step / 4)
    Gf, Gf2 = _fisher(Jf, lf).cpu().numpy(), _fisher(Jf2, lf).cpu().numpy()
    check['fd_step_rel_diff_J'] = float((Jf - Jf2).norm() / Jf2.norm())
    check['fd_step_rel_diff_G'] = float(np.linalg.norm(Gf - Gf2) / np.linalg.norm(Gf2))
    with torch.no_grad():
        check['unpacked_vs_packed_logits_max_abs'] = float((_logits_unpacked(S, bt, bt['own']) - lf).abs().max())
    if not a.fd:
        try:
            Ja, la = _jac(S, bt, bt['own'])
            Ga = _fisher(Ja, la).cpu().numpy()
            check['jvp_vs_fd_rel_diff_J'] = float((Ja - Jf).norm() / Jf.norm())
            check['jvp_vs_fd_rel_diff_G'] = float(np.linalg.norm(Ga - Gf) / np.linalg.norm(Gf))
            check['logits_max_abs_diff'] = float((la - lf).abs().max())
            if check['jvp_vs_fd_rel_diff_G'] > 0.02:
                print('jvp disagrees with finite differences; using finite differences', check, flush=True)
                method = 'fd'
        except Exception as ex:  # noqa: BLE001
            check['jvp_error'] = f'{type(ex).__name__}: {ex}'[:500]
            print('jvp failed, using finite differences:', check['jvp_error'], flush=True)
            method = 'fd'
    # the direct-prior part alone (J = B, the prior weights), to see how much goes through the GRU
    Bw = S['model'].prior.weight.detach().double()                        # (26, 16)
    p = torch.softmax(lf.double(), -1)
    Fs = torch.diag_embed(p) - p[:, :, None] * p[:, None, :]
    check['G_prior_only_over_G_trace'] = float(torch.einsum('ak,sab,bl->kl', Bw, Fs, Bw).trace() /
                                               _fisher(Jf, lf).trace())
    check['check_states'] = int(len(bt['own'])); check['method'] = method
    print('check:', json.dumps(check), f'{time.time() - t0:.0f}s', flush=True)
    fd, h = method == 'fd', a.fd_step

    z = S['z']
    mapped = np.flatnonzero((z['user_id'] >= 0) & (z['games'] >= a.min_map_games))
    mean_e = torch.as_tensor(z['emb'][mapped].mean(0), device=S['dev'])
    G_own = _metric(S, 'own', fd, h); print(f'G_own {time.time() - t0:.0f}s', flush=True)
    G_mean = _metric(S, mean_e, fd, h); print(f'G_mean {time.time() - t0:.0f}s', flush=True)
    G_q = []
    for i, u in enumerate(S['top']):
        G_q.append(_metric(S, S['E'][S['vocab'][u]], fd, h)[0])
        print(f'  G at queen {i + 1}/{len(S["top"])} {time.time() - t0:.0f}s', flush=True)
    np.savez(out_npz, G_own=G_own[0], G_own_halves=np.stack(G_own[1:]), G_mean=G_mean[0],
             G_mean_halves=np.stack(G_mean[1:]), G_q=np.stack(G_q), mapped=mapped, games=S['games'],
             check=json.dumps(check), states=S['states'], items=S['n_items'], seconds=time.time() - t0)
    return S


def phase2_moves(a, S, dirs):
    """Mean predicted action shares at each state's real embedding and moved by +/- each column of dirs (16, m)."""
    import torch
    base = _mix(S, torch.zeros(dirs.shape[0], device=S['dev'], dtype=torch.float32))
    out = []
    for j in range(dirs.shape[1]):
        v = torch.as_tensor(dirs[:, j], device=S['dev'], dtype=torch.float32)
        out.append([_mix(S, v), _mix(S, -v)])
    return base, np.array(out)                                            # (m, 2, 26)


def _sqrtm_psd(S):
    w, V = np.linalg.eigh(S)
    return (V * np.sqrt(np.maximum(w, 0))) @ V.T, (V / np.sqrt(np.maximum(w, 1e-12))) @ V.T


def _whiten_eig(G, Sig):
    Sh, _ = _sqrtm_psd(Sig)
    lam, U = np.linalg.eigh(Sh @ G @ Sh)
    o = np.argsort(-lam)
    return lam[o], U[:, o], Sh @ U[:, o]                                  # eigenvalues, U, 1-SD axes in emb coords


def _maxt(Xs, Y, P, rng):
    """Spearman of each column of Xs (n, p) with each column of Y (n, q); raw permutation p and maxT FWER."""
    R = spearman_cols(Xs, Y); ge = np.zeros_like(R); mx = np.zeros(P)
    for p in range(P):
        Rp = np.abs(spearman_cols(Xs[rng.permutation(len(Xs))], Y))
        ge += Rp >= np.abs(R) - 1e-12; mx[p] = Rp.max()
    return R, (ge + 1) / (P + 1), (np.array([[(mx >= abs(r) - 1e-12).sum() for r in row] for row in R]) + 1) / (P + 1)


def phase2(a, rng):
    tag = f'_max{a.max_games}' if a.max_games else ''
    d = os.path.join(RUNS, a.run)
    out_npz = os.path.join(d, f'style_axes_G{tag}.npz')
    if a.replot:  # CPU: redraw the plots from the saved G and results
        res = json.load(open(os.path.join(HERE, f'results_{a.run}_style_axes_phase2{tag}.json')))
        g = np.load(out_npz); z = np.load(os.path.join(d, 'emb_ids_ctx_time_f-1.npz'))
        meta = json.load(open(os.path.join(HERE, f'results_{a.run}_swap_top30_t2.json')))
        sw = np.load(os.path.join(d, 'swap_top30_t2.npz'))
        vocab = {int(u): i for i, u in enumerate(z['user_id']) if u >= 0}
        e30 = z['emb'][[vocab[q['id']] for q in meta['queens']]]
        iu = np.triu_indices(len(e30), 1); dlt = e30[iu[0]] - e30[iu[1]]
        plots2(res, symkl(sw['A'].sum(0), sw['NS'].sum())[iu],
               dict(own=0.5 * np.einsum('pk,kl,pl->p', dlt, g['G_own'], dlt)), tag)
        return
    S = phase2_gpu(a, rng, out_npz)
    g = np.load(out_npz)
    z, meta = S['z'], S['meta']
    acts = meta['actions']
    Q = meta['queens']; K = len(Q)
    names30 = [q['name'] for q in Q]
    sw = np.load(os.path.join(d, 'swap_top30_t2.npz'))
    SKL = symkl(sw['A'].sum(0), sw['NS'].sum())
    iu = np.triu_indices(K, 1)
    e30 = z['emb'][[S['vocab'][u] for u in S['top']]]
    dlt = e30[iu[0]] - e30[iu[1]]
    q2 = lambda G: 0.5 * np.einsum('pk,kl,pl->p', dlt, G, dlt)
    Gq = g['G_q']
    pred = dict(own=q2(g['G_own']), mean=q2(g['G_mean']),
                endpoints=0.5 * np.einsum('pk,pkl,pl->p', dlt, 0.5 * (Gq[iu[0]] + Gq[iu[1]]), dlt))
    meas = SKL[iu]
    from scipy.stats import spearmanr
    val = {}
    for k, p in pred.items():
        r = np.log(meas / p)
        o = np.argsort(-np.abs(r))[:6]
        val[k] = dict(spearman=float(spearmanr(p, meas)[0]), pearson_log=float(np.corrcoef(np.log(p), np.log(meas))[0, 1]),
                      slope_through_origin=float((p @ meas) / (p @ p)),
                      loglog_slope=float(np.polyfit(np.log(p), np.log(meas), 1)[0]),
                      median_ratio=float(np.median(meas / p)),
                      ratio_5_95=np.percentile(meas / p, [5, 95]).tolist(),
                      worst=[dict(pair=[names30[iu[0][j]], names30[iu[1][j]]], measured_mn=1000 * float(meas[j]),
                                  predicted_mn=1000 * float(p[j])) for j in o])
    # how much G varies with the base point
    Gb = g['G_mean']
    spread = dict(rel_frob_to_G_mean=[float(np.linalg.norm(G - Gb) / np.linalg.norm(Gb)) for G in Gq],
                  trace_ratio_to_G_mean=[float(np.trace(G) / np.trace(Gb)) for G in Gq],
                  own_rel_frob_to_mean=float(np.linalg.norm(g['G_own'] - Gb) / np.linalg.norm(Gb)),
                  halves_rel_frob_own=float(np.linalg.norm(g['G_own_halves'][0] - g['G_own_halves'][1]) /
                                            np.linalg.norm(g['G_own'])))

    # Sigma over the mapped queens, PCA, whitened behavioral axes
    mapped = g['mapped']
    Em = z['emb'][mapped]; mu = Em.mean(0); Sig = np.cov(Em.T)
    G = g['G_own']
    lam, U, Vb = _whiten_eig(G, Sig)
    sv, W = np.linalg.eigh(Sig); o = np.argsort(-sv); sv, W = sv[o], W[:, o]
    pc_effect = np.einsum('kj,kl,lj->j', W, G, W) * sv
    Gev, Gvec = np.linalg.eigh(G); og = np.argsort(-Gev); Gev, Gvec = Gev[og], Gvec[:, og]
    dir_b = Vb / np.linalg.norm(Vb, axis=0)
    var_share_b = np.einsum('kj,kl,lj->j', dir_b, Sig, dir_b) / np.trace(Sig)
    var_share_G = np.einsum('kj,kl,lj->j', Gvec, Sig, Gvec) / np.trace(Sig)
    ang = {f'top{k}': float(angles_deg(W[:, :k], Vb[:, :k]).max()) for k in range(1, 9)}
    ang_all = {f'top{k}': angles_deg(W[:, :k], Vb[:, :k]).tolist() for k in range(1, 7)}
    st_b = spectrum_stats(lam); st_pca = spectrum_stats(sv)
    # uncertainty: G halves (state sampling), bootstrap over mapped queens (Sigma)
    unc = {}
    lh = [_whiten_eig(Gh, Sig) for Gh in g['G_own_halves']]
    unc['halves_eig'] = [x[0].tolist() for x in lh]
    unc['halves_angles'] = {f'top{k}': float(angles_deg(lh[0][2][:, :k], lh[1][2][:, :k]).max()) for k in range(1, 7)}
    BL, BA, BP, BPR = [], [], [], []
    for _ in range(500):
        r = rng.integers(0, len(Em), len(Em))
        Sb = np.cov(Em[r].T)
        lb, _, Vbb = _whiten_eig(G, Sb)
        svb, Wb = np.linalg.eigh(Sb); Wb = Wb[:, np.argsort(-svb)]
        BL.append(lb); BPR.append(spectrum_stats(lb)['participation_ratio'])
        BA.append([angles_deg(Vb[:, :k], Vbb[:, :k]).max() for k in range(1, 7)])
        BP.append([angles_deg(Wb[:, :k], Vbb[:, :k]).max() for k in range(1, 7)])
    BL, BA, BP = np.array(BL), np.array(BA), np.array(BP)
    unc['boot_queens'] = dict(eig=np.percentile(BL, [5, 50, 95], 0).tolist(),
                              participation_ratio=np.percentile(BPR, [5, 50, 95]).tolist(),
                              axes_vs_full_angle={f'top{k + 1}': np.percentile(BA[:, k], [5, 50, 95]).tolist() for k in range(6)},
                              pca_vs_behav_angle={f'top{k + 1}': np.percentile(BP[:, k], [5, 50, 95]).tolist() for k in range(6)})

    # +/- 1 SD moves: top 4 behavioral axes and top 4 PCs
    dirs = np.c_[Vb[:, :TOPK], W[:, :TOPK] * np.sqrt(sv[:TOPK])]
    base_mix, mv = phase2_moves(a, S, dirs)
    moves = []
    for j in range(dirs.shape[1]):
        dd = mv[j, 0] - mv[j, 1]
        o = np.argsort(-np.abs(dd))[:6]
        moves.append(dict(axis=(f'behavioral {j + 1}' if j < TOPK else f'PC {j - TOPK + 1}'),
                          plus_minus_pp=[[acts[x], 100 * float(mv[j, 0, x] - base_mix[x]), 100 * float(mv[j, 1, x] - base_mix[x])]
                                         for x in o],
                          symkl_plus_minus_mn=1000 * float(0.5 * (np.sum(mv[j, 0] * np.log(mv[j, 0] / mv[j, 1])) +
                                                                   np.sum(mv[j, 1] * np.log(mv[j, 1] / mv[j, 0]))))))

    # queens' coordinates: correlations, neighbours
    import pandas as pd
    R_ = json.load(open(os.path.join(a.kqts, 'results', 'ratings.json')))['players']
    mu_r = {p['id']: p['mu'] for p in R_ if p['role'] == 'queen'}
    uid = z['user_id'][mapped]; gms = z['games'][mapped]
    qn = pd.read_csv(os.path.join(a.cache, 'queens.csv')).set_index('user_id')['name'].to_dict()
    pn = pd.read_csv(os.path.join(a.kqts, 'data', 'corpus', 'players.csv')).set_index('id')['name'].to_dict()
    nm = [qn[u] if isinstance(qn.get(u), str) else pn.get(int(u), str(u)) for u in uid]
    bs = np.load(os.path.join(d, 'bucket_stats_ids_ctx_time_f-1.npz'))
    brow = {int(u): i for i, u in enumerate(bs['user_id'])}
    tr = bs['true'][:, 0].sum(1); nn_ = bs['n'][:, 0].sum(1)
    share = np.array([tr[brow[int(u)]] / nn_[brow[int(u)]] for u in uid])
    ok = share.mean(0) >= MIN_SHARE
    has_r = np.array([int(u) in mu_r for u in uid])
    Xc = Em - mu
    _, Shi = _sqrtm_psd(Sig)
    sc_b = Xc @ Shi @ U[:, :TOPK]                                          # unit-variance behavioral scores
    sc_p = Xc @ W[:, :TOPK] / np.sqrt(sv[:TOPK])
    Y = np.c_[[mu_r.get(int(u), np.nan) for u in uid], np.log(gms), share[:, ok]]
    vars_ = ['rating', 'log_games'] + [f'share:{x}' for x, k in zip(acts, ok) if k]
    Xs = np.c_[sc_b, sc_p][has_r]; Yr = Y[has_r]
    Rr, pr, pf = _maxt(Xs, Yr, a.perms, rng)
    corr = dict(axes=[f'behavioral {k + 1}' for k in range(TOPK)] + [f'PC {k + 1}' for k in range(TOPK)], vars=vars_,
                rho=Rr.tolist(), p_perm=pr.tolist(), p_fwer_maxT=pf.tolist(), n=int(has_r.sum()), perms=a.perms)
    # nearest neighbours: centred cosine vs G metric
    Xn = Xc / np.linalg.norm(Xc, axis=1, keepdims=True)
    COS = Xn @ Xn.T
    DG = np.einsum('ik,kl,jl->ij', Xc, G, Xc); dgv = np.diag(DG)
    DG = 0.5 * (dgv[:, None] + dgv[None, :] - 2 * DG)                      # 1/2 d^T G d: predicted symKL
    kk = 5
    nb_cos = np.argsort(-COS + 2 * np.eye(len(Em)), 1)[:, :kk]
    nb_g = np.argsort(DG + 1e9 * np.eye(len(Em)), 1)[:, :kk]
    jac = np.array([len(set(x) & set(y)) / len(set(x) | set(y)) for x, y in zip(nb_cos, nb_g)])
    iu2 = np.triu_indices(len(Em), 1)
    nbr = dict(k=kk, mean_jaccard=float(jac.mean()), spearman_all_pairs=float(spearmanr(-COS[iu2], DG[iu2])[0]),
               most_changed=[dict(queen=nm[i], games=int(gms[i]), jaccard=float(jac[i]),
                                  cosine=[nm[j] for j in nb_cos[i]], g_metric=[nm[j] for j in nb_g[i]])
                             for i in np.lexsort((jac, gms < 300))[:12]],
               jaccard_by_games=dict(under300=float(jac[gms < 300].mean()), over300=float(jac[gms >= 300].mean())))
    res = dict(run=a.run, check=json.loads(str(g['check'])), states=int(g['states']), items=int(g['items']),
               games=int(len(g['games'])), seconds_gpu=float(g['seconds']), validation=val, G_spread=spread,
               mapped_queens=int(len(mapped)),
               behavioral=dict(eig=lam.tolist(), spectrum=st_b, var_share=var_share_b.tolist()),
               pca=dict(var=sv.tolist(), var_share=(sv / sv.sum()).tolist(), spectrum=st_pca,
                        effect=pc_effect.tolist(), effect_share=(pc_effect / pc_effect.sum()).tolist()),
               G_raw=dict(eig=Gev.tolist(), var_share=var_share_G.tolist()),
               angles_pca_vs_behav_max=ang, angles_pca_vs_behav_all=ang_all, uncertainty=unc, moves=moves,
               base_mix={x: float(v) for x, v in zip(acts, base_mix)}, corr=corr, neighbours=nbr,
               scores=dict(names=nm, user_id=uid.tolist(), games=gms.tolist(), behavioral=sc_b.tolist(), pca=sc_p.tolist()))
    out = os.path.join(HERE, f'results_{a.run}_style_axes_phase2{tag}.json')
    json.dump(res, open(out, 'w'), indent=1)
    report2(res, out.replace('.json', '.txt'))
    if not a.no_plots:
        plots2(res, meas, pred, tag)


def report2(r, path):
    L = [f"{r['run']} phase 2: G over {r['states']:,} states ({r['games']} games, {r['items']} items), "
         f"{r['seconds_gpu']:.0f}s GPU; check {json.dumps(r['check'])}", '',
         'validation, 1/2 d^T G d vs measured symKL (mean convention), 435 pairs:']
    for k, v in r['validation'].items():
        L.append(f"  G_{k:<9} Spearman {v['spearman']:.3f}, log-log r {v['pearson_log']:.3f}, slope through origin "
                 f"{v['slope_through_origin']:.2f}, log-log slope {v['loglog_slope']:.2f}, measured/predicted median "
                 f"{v['median_ratio']:.2f} (5-95% {v['ratio_5_95'][0]:.2f}-{v['ratio_5_95'][1]:.2f})")
    v = r['validation']['own']
    L.append('  worst pairs (G_own): ' + '; '.join(f"{w['pair'][0]} / {w['pair'][1]} {w['measured_mn']:.1f} vs "
                                                  f"{w['predicted_mn']:.1f}" for w in v['worst']))
    sp = r['G_spread']
    L.append(f"  G across the 30 base queens: ||G_q - G_mean|| / ||G_mean|| median {np.median(sp['rel_frob_to_G_mean']):.2f} "
             f"(max {max(sp['rel_frob_to_G_mean']):.2f}); trace ratio {min(sp['trace_ratio_to_G_mean']):.2f}-"
             f"{max(sp['trace_ratio_to_G_mean']):.2f}; G_own vs G_mean {sp['own_rel_frob_to_mean']:.2f}; "
             f"G_own halves {sp['halves_rel_frob_own']:.3f}")
    b, p = r['behavioral'], r['pca']
    ub = r['uncertainty']['boot_queens']
    L += ['', f"behavioral axes (eig of Sigma^1/2 G Sigma^1/2, {r['mapped_queens']} mapped queens; symKL of a 1-SD move "
              f"= eig / 2), milli-nats, with 5-95% over queen bootstrap:"]
    for k in range(8):
        L.append(f"  {k + 1}: {1000 * b['eig'][k]:7.2f} ({1000 * ub['eig'][0][k]:.2f}-{1000 * ub['eig'][2][k]:.2f})  "
                 f"share {b['eig'][k] / sum(b['eig']):5.1%}  embedding-variance share of its direction {b['var_share'][k]:5.1%}")
    L.append(f"  effective rank: participation {b['spectrum']['participation_ratio']:.2f} (boot "
             f"{ub['participation_ratio'][0]:.2f}-{ub['participation_ratio'][2]:.2f}), entropy {b['spectrum']['entropy_rank']:.2f}; "
             f"80/90% at {b['spectrum']['k80']}/{b['spectrum']['k90']} axes")
    L += ['', f"PCA of the embeddings (participation {p['spectrum']['participation_ratio']:.2f}): variance share, behavioral "
              f"effect v^T G v * var (milli-nats), effect share"]
    for k in range(16):
        L.append(f"  PC{k + 1:<2} var {p['var_share'][k]:5.1%}  effect {1000 * p['effect'][k]:7.2f}  {p['effect_share'][k]:5.1%}")
    L.append('  raw G eigenvectors (ignoring variance): embedding-variance share of the top 4: ' +
             ', '.join(f"{x:.1%}" for x in r['G_raw']['var_share'][:4]))
    L += ['', 'largest principal angle, PCA top-k vs behavioral top-k (degrees; queen-bootstrap 5-95%):']
    for k in range(1, 7):
        x = ub['pca_vs_behav_angle'][f'top{k}']
        L.append(f"  k={k}: {r['angles_pca_vs_behav_max'][f'top{k}']:5.1f}  ({x[0]:.1f}-{x[2]:.1f});  all angles " +
                 ' '.join(f'{y:.0f}' for y in r['angles_pca_vs_behav_all'][f'top{k}']))
    L.append('  stability of behavioral top-k, queen bootstrap vs full (median, 95%): ' + ', '.join(
        f"{k}: {ub['axes_vs_full_angle'][f'top{k}'][1]:.0f}/{ub['axes_vs_full_angle'][f'top{k}'][2]:.0f}" for k in range(1, 7)))
    L.append('  G halves (state sampling): ' + ', '.join(f"{k}: {v:.1f}" for k, v in r['uncertainty']['halves_angles'].items()))
    L += ['', '+/- 1 SD moves (percentage points vs each state\'s own embedding; +SD / -SD), symKL(+SD, -SD):']
    for m in r['moves']:
        L.append(f"  {m['axis']:<13} {m['symkl_plus_minus_mn']:6.2f} mn: " +
                 ', '.join(f"{x[0]} {x[1]:+.2f}/{x[2]:+.2f}" for x in m['plus_minus_pp'][:5]))
    c = r['corr']; R = np.array(c['rho']); Pf = np.array(c['p_fwer_maxT'])
    L += ['', f"Spearman with covariates ({c['n']} mapped queens with a rating; {R.size} tests, maxT over all):"]
    for k, nmx in enumerate(c['axes']):
        o = np.argsort(-np.abs(R[k]))[:5]
        jr = c['vars'].index('rating')
        L.append(f"  {nmx:<13} rating {R[k, jr]:+.2f} (FWER {Pf[k, jr]:.3f}); " +
                 ', '.join(f"{c['vars'][j]} {R[k, j]:+.2f} ({Pf[k, j]:.3f})" for j in o))
    nb = r['neighbours']
    L += ['', f"nearest {nb['k']} neighbours, centred cosine vs G metric: mean Jaccard {nb['mean_jaccard']:.2f} "
              f"(under 300 games {nb['jaccard_by_games']['under300']:.2f}, 300+ {nb['jaccard_by_games']['over300']:.2f}); "
              f"Spearman over all pairs {nb['spearman_all_pairs']:.2f}; most changed (300+ games first):"]
    for m in nb['most_changed']:
        L.append(f"  {m['queen']} ({m['games']}): cosine {', '.join(m['cosine'][:3])} | G {', '.join(m['g_metric'][:3])}")
    txt = '\n'.join(L)
    open(path, 'w').write(txt + '\n')
    print(txt)


def plots2(r, meas, pred, tag):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    od = os.path.join(HERE, 'plots', 'queen_style_axes'); os.makedirs(od, exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#c2c2c2', 'axes.labelcolor': INK2, 'xtick.color': INK2,
                         'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False})
    # 1. validation
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    p = 1000 * pred['own']; m = 1000 * meas
    ax.scatter(p, m, s=14, color=BLUE, edgecolors='white', linewidths=0.6, zorder=3)
    lim = [min(p.min(), m.min()) * 0.8, max(p.max(), m.max()) * 1.2]
    ax.plot(lim, lim, color=INK2, lw=1, ls='--', label='y = x')
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lim); ax.set_ylim(lim)
    tk = [t for t in (1, 2, 5, 10, 20, 50) if lim[0] <= t <= lim[1]]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(matplotlib.ticker.FixedLocator(tk))
        axis.set_major_formatter(matplotlib.ticker.FixedFormatter([str(t) for t in tk]))
        axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    v = r['validation']['own']
    ax.set_xlabel('predicted 1/2 dᵀGd (milli-nats)'); ax.set_ylabel('measured symKL (milli-nats)')
    ax.set_title(f"435 queen pairs: Spearman {v['spearman']:.2f}, slope {v['slope_through_origin']:.2f}",
                 color=INK, fontsize=10, loc='left')
    ax.legend(frameon=False); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(os.path.join(od, f'phase2_validation{tag}.png'), dpi=150); plt.close(fig)
    # 2. PCs: variance share vs behavioral effect share
    P = r['pca']; k = np.arange(1, 17)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.bar(k - 0.18, 100 * np.array(P['var_share']), width=0.34, color='#84b9f3', label='share of embedding variance')
    ax.bar(k + 0.18, 100 * np.array(P['effect_share']), width=0.34, color='#1757ac', label='share of behavioral effect')
    ax.set_xticks(k); ax.set_xlabel('embedding PC'); ax.set_ylabel('%')
    ax.set_title('Which PCs change predicted play', color=INK, fontsize=10, loc='left')
    ax.legend(frameon=False, fontsize=9); ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(os.path.join(od, f'phase2_pcs{tag}.png'), dpi=150); plt.close(fig)
    # 3. behavioral spectrum with queen-bootstrap range
    b = 1000 * np.array(r['behavioral']['eig']); eb = 1000 * np.array(r['uncertainty']['boot_queens']['eig'])
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.bar(k, b, width=0.7, color=BLUE)
    ax.vlines(k, eb[0], eb[2], color=INK, lw=1.2, label='5-95% over queen bootstrap')
    ax.set_xticks(k); ax.set_xlabel('behavioral axis'); ax.set_ylabel('eigenvalue (milli-nats)')
    ax.set_title('Behavioral spectrum: eigenvalues of Σ^½ G Σ^½ (a 1-SD move gives symKL = eig / 2)', color=INK,
                 fontsize=10, loc='left')
    ax.legend(frameon=False, fontsize=9); ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(os.path.join(od, f'phase2_spectrum{tag}.png'), dpi=150); plt.close(fig)
    # 4. +/- 1 SD heatmap for the top 4 behavioral axes
    mv = r['moves'][:TOPK]
    acts = sorted({x[0] for m_ in mv for x in m_['plus_minus_pp'][:5]})
    M = np.array([[next((x[1] - x[2] for x in m_['plus_minus_pp'] if x[0] == a_), np.nan) for a_ in acts] for m_ in mv])
    fig, ax = plt.subplots(figsize=(max(6, 0.55 * len(acts)), 2.8))
    vmax = np.nanmax(np.abs(M))
    im = ax.imshow(M, cmap=matplotlib.colors.LinearSegmentedColormap.from_list('d', [BLUE, NEUTRAL, RED]),
                   vmin=-vmax, vmax=vmax, aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f'{M[i, j]:+.1f}', ha='center', va='center', fontsize=7, color=INK)
    ax.set_yticks(range(len(mv)), [m_['axis'] for m_ in mv]); ax.set_xticks(range(len(acts)), acts, rotation=50, ha='right', fontsize=8)
    ax.set_title('Predicted share, +1 SD minus -1 SD (pp; top 5 actions per axis)', color=INK,
                 fontsize=10, loc='left')
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout(); fig.savefig(os.path.join(od, f'phase2_moves{tag}.png'), dpi=150); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--phase', type=int, default=1, choices=(1, 2))
    ap.add_argument('--run', default='queens_all_skd')
    ap.add_argument('--max-games', type=int, default=0, help='quick run: a random subset of the replayed games')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--perms', type=int, default=10000)
    ap.add_argument('--splits', type=int, default=200, help='random game halves for the stability check')
    ap.add_argument('--no-plots', action='store_true')
    ap.add_argument('--sample-games', type=int, default=3000, help='phase 2: games sampled from the swap items for G')
    ap.add_argument('--batch-games', type=int, default=64)
    ap.add_argument('--replot', action='store_true', help='phase 2: redraw the plots from saved results (CPU)')
    ap.add_argument('--fd', action='store_true', help='phase 2: finite differences instead of forward-mode AD')
    ap.add_argument('--fd-step', type=float, default=1e-3)
    ap.add_argument('--check-items', type=int, default=8, help='phase 2: items for the AD vs finite-difference check')
    ap.add_argument('--min-map-games', type=int, default=200, help='phase 2: queens in Sigma (the mapped queens)')
    ap.add_argument('--context-file', default='context_t3')
    ap.add_argument('--features', default='features60_lag')
    ap.add_argument('--cache', default=os.path.join(HERE, 'cache_scale', 'queens'))
    ap.add_argument('--kqts', default='/home/rrenaud/KQTrueSkill')
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    if a.phase == 1:
        phase1(a, rng)
    else:
        phase2(a, rng)


if __name__ == '__main__':
    main()

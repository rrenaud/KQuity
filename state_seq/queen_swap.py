#!/usr/bin/env python3
"""Counterfactual queen swap: replay real games through a trained queen-style model (queen_style.py) with one
side's queen embedding replaced by each of K queens, and compare the predicted next-action distributions.

Queens: the --top highest KQTrueSkill queen ratings (results/ratings.json) among queens with an embedding,
>= --min-games side-games in the fit and queen in >= --min-tournaments tournaments. Games: every game in which one of them played queen; each such (game,
side) is replayed K times, the side's queen embedding set to each of the K queens. Everything else is as it
happened: the game states (teacher forcing: the game does not diverge), the other queen, the skill-tier, scene
and time context (the real game's), so only the queen embedding changes.

Per state of the swapped side, with p_j the predicted next-action distribution under queen j:
  KL(j || k) = sum_a p_j(a) (log p_j(a) - log p_k(a)), accumulated as sum_s p_j . log p_k (so KL needs no
  per-pair pass), overall, per original queen o (in o's games) and per map;
  CE of the true next action under each queen j, per original queen o (does o's own embedding fit o's play best?);
  the mean predicted action mix of each queen j in each o's games.

Writes runs/<run>/swap_top<K>.npz and results_<run>_swap_top<K>.txt/.json.

usage: python state_seq/queen_swap.py --run queens_all_skd [--top 20]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import queen_style as QS  # noqa: E402
import train_mlp as M  # noqa: E402
import train_rnn as RN  # noqa: E402
from build_events import N_DT  # noqa: E402
from train_mlp import RUNS, device  # noqa: E402

MAPS = ('day', 'night', 'dusk', 'twilight')  # features 45:49, one-hot


def load_model(path, pool, dev):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    sd, info = ck['state_dict'], ck['info']
    QS.set_actions(info['intents'])
    nf = sd['base.encoder.mu'].shape[0]
    layers = sum(1 for k in sd if k.startswith('base.gru.') and k.endswith('weight_hh_l0'))
    H = sd['base.gru.0.weight_hh_l0'].shape[1]
    base = RN.SeqModel('2a', M.Standardize(np.zeros(nf), np.ones(nf)), H, layers, 0, None, 0.0)
    base.ne = nn.ModuleList([nn.Linear(H, sd['base.ne.0.weight'].shape[0]), nn.Linear(H, N_DT)])
    base.intent = nn.Linear(H, sd['base.intent.weight'].shape[0])
    base.end = nn.Linear(H, sd['base.end.weight'].shape[0])
    use_ctx = 'scene.weight' in sd
    m = QS.QueenGRU(base, sd['emb.weight'].shape[0], sd['emb.weight'].shape[1],
                    sd['scene.weight'].shape[0] if use_ctx else 0,
                    sd['scene.weight'].shape[1] if use_ctx else 8, 'id_head.weight' in sd,
                    sd['vg.weight'].shape[0] if 'vg.weight' in sd else 0,
                    sd['vg.weight'].shape[1] if 'vg.weight' in sd else 4)
    m.load_state_dict(sd)
    return m.to(dev).eval(), info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', default=os.path.join(HERE, 'cache_scale', 'queens'))
    ap.add_argument('--kqts', default='/home/rrenaud/KQTrueSkill')
    ap.add_argument('--run', default='queens_all_skd')
    ap.add_argument('--cfg', default='ids+ctx+time')
    ap.add_argument('--fold', type=int, default=-1)
    ap.add_argument('--context-file', default='context_t3')
    ap.add_argument('--features', default='features60_lag')
    ap.add_argument('--top', type=int, default=20)
    ap.add_argument('--min-games', type=int, default=200)
    ap.add_argument('--min-tournaments', type=int, default=0,
                    help='only queens who played queen in at least this many tournaments (KQTrueSkill corpus: HiveMind '
                         'tournament_id, or the legacy tournament)')
    ap.add_argument('--max-games-per-queen', type=int, default=0, help='0: all of each top queen\'s games')
    ap.add_argument('--batch-games', type=int, default=64)
    ap.add_argument('--limit', type=int, default=0, help='smoke test: only the first N (game, side) items')
    ap.add_argument('--per-game', action='store_true',
                    help='also save per-(game, side) sums (cross terms, predicted mix, state count) to <stem>_items.npz, '
                         'for bootstrap intervals over games (queen_swap_ci.py)')
    a = ap.parse_args(argv)

    t0 = time.time()
    dev = device()
    pool = QS.Pool(a.cache, a.context_file)
    d = os.path.join(RUNS, a.run)
    sfx = '_' + a.cfg.replace('+', '_') if a.cfg != 'ids' else ''
    z = np.load(os.path.join(d, f'emb{sfx}_f{a.fold}.npz'))
    model, info = load_model(os.path.join(d, f'{a.cfg}_f{a.fold}.pt'), pool, dev)
    vocab = {int(u): i for i, u in enumerate(z['user_id']) if u >= 0}
    games_of = {int(u): int(g) for u, g in zip(z['user_id'], z['games'])}

    R = json.load(open(os.path.join(a.kqts, 'results', 'ratings.json')))['players']
    mu = {p['id']: p['mu'] for p in R if p['role'] == 'queen'}
    scene_of = {p['id']: p.get('scene') or '' for p in R if p['role'] == 'queen'}
    names = pd.read_csv(os.path.join(a.kqts, 'data', 'corpus', 'players.csv')).set_index('id')['name'].to_dict()
    qn = pd.read_csv(os.path.join(a.cache, 'queens.csv')).set_index('user_id')['name'].to_dict()
    name = lambda u: qn[u] if isinstance(qn.get(u), str) else names.get(u, str(u))
    nt = {}
    if a.min_tournaments:
        g = pd.read_csv(os.path.join(a.kqts, 'data', 'corpus', 'games.csv.gz'), low_memory=False,
                        usecols=['tournament_id', 'cabinet', 'blue_queen', 'gold_queen'])
        key = g.tournament_id.astype('Int64').astype(str).where(
            g.tournament_id.notna(), g.cabinet.where(g.cabinet.astype(str).str.startswith('legacy:')))
        t = pd.concat([pd.DataFrame(dict(q=g[c], k=key)) for c in ('blue_queen', 'gold_queen')]).dropna()
        nt = t.groupby('q').k.nunique().to_dict()
    cand = [u for u in vocab if games_of[u] >= a.min_games and u in mu and nt.get(u, 0) >= a.min_tournaments]
    top = sorted(cand, key=lambda u: -mu[u])[:a.top]
    K = len(top)
    tix = {u: k for k, u in enumerate(top)}
    emb_idx = torch.tensor([vocab[u] for u in top])
    print(f'{K} queens (rating >= {min(mu[u] for u in top):.2f}): ' + ', '.join(name(u) for u in top), flush=True)

    # (game, side) items: side 0 blue, 1 gold; the original queen must be a top queen
    items = []
    rng = np.random.default_rng(0)
    for side, qarr in ((0, pool.qb), (1, pool.qg)):
        for u in top:
            g = np.flatnonzero(qarr == u)
            if a.max_games_per_queen and len(g) > a.max_games_per_queen:
                g = np.sort(rng.choice(g, a.max_games_per_queen, replace=False))
            items += [(int(x), side, tix[u]) for x in g]
    items = np.array(items, np.int64)
    if a.limit:
        items = items[rng.permutation(len(items))[:a.limit]]
    print(f'{len(items)} (game, side) items, {len(np.unique(items[:, 0]))} games; {K} replays each', flush=True)

    view = RN.Games(QS.SPLIT, None, cache=a.cache, extras='lagged', games=np.unique(items[:, 0]),
                    features=a.features, intents=info['intents'])
    pos = {int(g): i for i, g in enumerate(view.sel)}
    n = view.n
    vb, vg = (np.full(len(pool.qb), 0, np.int64) for _ in range(2))
    for i, (u1, u2) in enumerate(zip(pool.qb, pool.qg)):
        vb[i], vg[i] = vocab.get(int(u1), 0), vocab.get(int(u2), 0)
    sq = (np.repeat(vb, pool.L), np.repeat(vg, pool.L))

    A = np.zeros((K, K, K))            # [o, j, k]: sum over states in o's games of p_j . log p_k
    AM = np.zeros((len(MAPS), K, K))   # per map, all o
    NS = np.zeros(K); NM = np.zeros(len(MAPS))
    CE = np.zeros((K, K))              # [o, j]: sum of CE(true action) under queen j
    MIX = np.zeros((K, K, QS.N_ACT))   # [o, j]: sum of p_j
    TRUE = np.zeros((K, QS.N_ACT))     # [o]: true next-action counts
    MIXM = np.zeros((len(MAPS), K, QS.N_ACT))  # [map, j]: sum of p_j
    if a.per_game:  # per (game, side) item, in the order of `items`
        GA = np.zeros((len(items), K, K), np.float32); GX = np.zeros((len(items), K, QS.N_ACT), np.float32)
        GN = np.zeros(len(items), np.int64); GM = np.zeros(len(items), np.int64)
        row = {(int(g), int(sd)): r for r, (g, sd, _) in enumerate(items)}
    done = 0
    with torch.no_grad():
        for side in (0, 1):
            it = items[items[:, 1] == side]
            it = it[np.argsort(view.lengths[[pos[g] for g in it[:, 0]]])]
            for s in range(0, len(it), a.batch_games):
                chunk = it[s:s + a.batch_games]
                gi = [pos[g] for g in chunk[:, 0]]
                b = view.batch(gi)
                lens = b['lens']
                owner = torch.as_tensor(np.repeat(chunk[:, 2], lens), device=dev)
                qb, qg = QS.batch_queens(sq, b['idx'], n, True)
                args = QS.model_inputs(model, pool, b, n, qb, qg, dev)
                mp = b['x'][:, 45:49].argmax(1).to(dev)
                slot = QS.QSLOT[side]
                nxt = b['int_next'][:, slot].to(dev)
                logp = []
                for k in range(K):
                    if side == 0:
                        args[3] = torch.full_like(args[3], int(emb_idx[k]))
                    else:
                        args[4] = torch.full_like(args[4], int(emb_idx[k]))
                    out = model(*args)
                    logp.append(F.log_softmax(out['intent'][:, slot].float(), -1))
                L = torch.stack(logp)                       # (K, S, A)
                P = L.exp()
                cross = torch.einsum('jsa,ksa->sjk', P, L)  # (S, K, K)
                oh = F.one_hot(owner, K).double()           # (S, K)
                A += torch.einsum('so,sjk->ojk', oh, cross.double()).cpu().numpy()
                AM += torch.einsum('sm,sjk->mjk', F.one_hot(mp, len(MAPS)).double(), cross.double()).cpu().numpy()
                NS += oh.sum(0).cpu().numpy(); NM += np.bincount(mp.cpu().numpy(), minlength=len(MAPS))
                ce = -L.gather(2, nxt[None, :, None].expand(K, -1, 1))[..., 0]  # (K, S)
                CE += torch.einsum('so,js->oj', oh, ce.double()).cpu().numpy()
                MIX += torch.einsum('so,jsa->oja', oh, P.double()).cpu().numpy()
                MIXM += torch.einsum('sm,jsa->mja', F.one_hot(mp, len(MAPS)).double(), P.double()).cpu().numpy()
                TRUE += torch.einsum('so,sa->oa', oh, F.one_hot(nxt, QS.N_ACT).double()).cpu().numpy()
                if a.per_game:
                    seg = torch.as_tensor(np.repeat(np.arange(len(chunk)), lens), device=dev)
                    rows = [row[(int(g), side)] for g in chunk[:, 0]]
                    GA[rows] = torch.zeros(len(chunk), K, K, device=dev).index_add_(0, seg, cross.float()).cpu().numpy()
                    GX[rows] = torch.zeros(len(chunk), K, QS.N_ACT, device=dev).index_add_(
                        0, seg, P.permute(1, 0, 2).float()).cpu().numpy()
                    GN[rows] = np.asarray(lens)
                    GM[rows] = mp[torch.as_tensor(np.cumsum(lens) - np.asarray(lens), device=dev)].cpu().numpy()
                done += len(chunk)
                if (s // a.batch_games) % 50 == 0:
                    print(f'  side {side} {done}/{len(items)} items {time.time() - t0:.0f}s', flush=True)

    def kl(Ajk, ns):  # KL(j || k) per state, in nats
        dg = np.diag(Ajk)
        return (dg[:, None] - Ajk) / max(ns, 1)
    KL = kl(A.sum(0), NS.sum())
    SKL = (KL + KL.T) / 2
    KLo = np.stack([kl(A[o], NS[o]) for o in range(K)])
    KLm = np.stack([kl(AM[m], NM[m]) for m in range(len(MAPS))])
    CEm = CE / np.maximum(NS, 1)[:, None]
    stem = f'swap_top{K}' + (f'_t{a.min_tournaments}' if a.min_tournaments else '') + (f'_limit{a.limit}' if a.limit else '')
    np.savez(os.path.join(d, stem + '.npz'), user_id=np.array(top), A=A, AM=AM, NS=NS, NM=NM, CE=CE, MIX=MIX, MIXM=MIXM, TRUE=TRUE,
             KL=KL, KLo=KLo, KLm=KLm)
    if a.per_game:
        np.savez(os.path.join(d, stem + '_items.npz'), user_id=np.array(top), items=items, A=GA, MIX=GX, N=GN, map=GM)

    # report
    nm = [name(u) for u in top]
    E = z['emb'][[vocab[u] for u in top]]
    Ec = z['emb'][[vocab[u] for u in cand]].mean(0)
    X = E - Ec; X /= np.linalg.norm(X, axis=1, keepdims=True)
    COS = X @ X.T
    iu = np.triu_indices(K, 1)
    from scipy.stats import spearmanr
    rho = spearmanr(SKL[iu], -COS[iu])[0]
    own = np.argmin(CEm, 1)
    acts = list(QS.ACTIONS)
    L_ = [f'{a.run} {a.cfg}: queen swap among the top {K} queens by KQTrueSkill rating (>= {a.min_games} side-games)',
          f'{len(items)} (game, side) items, {int(NS.sum()):,} queen states, {time.time() - t0:.0f}s', '',
          f'mean symmetric KL between two queens\' predicted next-action distributions, same states: '
          f'{1000 * SKL[iu].mean():.2f} milli-nats (min {1000 * SKL[iu].min():.2f}, max {1000 * SKL[iu].max():.2f})',
          f'per map: ' + ', '.join(f'{MAPS[m]} {1000 * ((KLm[m] + KLm[m].T) / 2)[iu].mean():.2f}' for m in range(len(MAPS))),
          f'Spearman of pair KL with embedding cosine distance: {rho:+.2f}',
          f'own embedding fits own play best (lowest CE) for {int((own == np.arange(K)).sum())}/{K} queens; '
          f'mean rank of own embedding {np.mean([(CEm[o] < CEm[o, o]).sum() for o in range(K)]):.1f} (0 = best)', '']
    L_.append('queens (rating, side-games, scene): distinctiveness = mean symmetric KL to the other queens (milli-nats); '
              'nearest by KL')
    dist = (SKL.sum(1)) / (K - 1)
    for o in np.argsort(-dist):
        nn_ = [j for j in np.argsort(SKL[o]) if j != o][:3]
        L_.append(f'  {nm[o]:<28} {mu[top[o]]:+.2f} {games_of[top[o]]:>5} {scene_of.get(top[o], ""):<5} '
                  f'{1000 * dist[o]:6.2f}   ' + ', '.join(f'{nm[j]} {1000 * SKL[o, j]:.2f}' for j in nn_))
    L_.append('')
    L_.append('most different pairs:')
    for p in np.argsort(-SKL[iu])[:8]:
        i, j = iu[0][p], iu[1][p]
        mi, mj = MIX[:, i].sum(0) / NS.sum(), MIX[:, j].sum(0) / NS.sum()
        dd = mi - mj
        top_a = np.argsort(-np.abs(dd))[:3]
        L_.append(f'  {nm[i]} vs {nm[j]}: {1000 * SKL[i, j]:.2f}   ' +
                  ', '.join(f'{acts[x]} {100 * mi[x]:.1f}% vs {100 * mj[x]:.1f}%' for x in top_a))
    txt = '\n'.join(L_)
    print(txt)
    out = os.path.join(HERE, f'results_{a.run}_{stem}')
    open(out + '.txt', 'w').write(txt + '\n')
    json.dump(dict(queens=[dict(id=int(u), name=nm[k], rating=mu[u], games=games_of[u], scene=scene_of.get(u, ''),
                                states=int(NS[k]), tournaments=int(nt.get(u, 0))) for k, u in enumerate(top)],
                   skl=SKL.tolist(), kl=KL.tolist(), cos=COS.tolist(), ce=CEm.tolist(), actions=acts,
                   mix=(MIX.sum(0) / NS.sum()).tolist(), true=(TRUE / np.maximum(NS, 1)[:, None]).tolist(),
                   maps=MAPS, map_states=NM.tolist(), mix_map=(MIXM / np.maximum(NM, 1)[:, None, None]).tolist(), skl_map=[((KLm[m] + KLm[m].T) / 2).tolist() for m in range(len(MAPS))]),
              open(out + '.json', 'w'))


if __name__ == '__main__':
    main()

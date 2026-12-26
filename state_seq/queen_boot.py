"""Bootstrap intervals for queen-vs-queen comparisons (queen swap), from refitting the queens' embeddings.

queen_swap.py replays games with each queen's embedding; with the model fixed, resampling those games gives
near-zero intervals (millions of states). The real uncertainty is in each queen's embedding, learned from a
finite sample of her games. Here, per bootstrap replicate:
  1. weight every game that one of the swapped queens played by Poisson(1) (both sides of a game together); a game drawn c times appears c times in each epoch,
  2. refit those queens' embeddings from a fresh N(0, 0.1) init with everything else frozen, on their own
     queen next-action CE (weighted), Adam at the original embedding lr with cosine decay,
  3. replay a fixed random subset of the items once per queen (the queen_swap.py measurement) and keep the
     per-map sums of p_j . log p_k and of p_j.
Replicate 0 refits on unit weights (the refit point estimate); replicate -1 is the original embedding.

Writes runs/<run>/<stem>_boot.npz: per replicate r, A[r, map, j, k], MIX[r, map, j, a], N[r, map], the refit
embeddings emb[r], per-owner sums AO[r, o, j, k], MIXO[r, o, j, a], NO[r, o] and CEO[r, o, j] (true-action CE of
owner o's states under queen j), eval own-queen CE and the last training loss.
queen_swap_ci.py --boot-npz turns it into intervals.
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import queen_style as QS  # noqa: E402
import train_rnn as RN  # noqa: E402
from queen_swap import load_model, MAPS  # noqa: E402
from train_mlp import RUNS, device  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', default=os.path.join(HERE, 'cache_scale', 'queens'))
    ap.add_argument('--run', default='queens_all_skd')
    ap.add_argument('--cfg', default='ids+ctx+time')
    ap.add_argument('--fold', type=int, default=-1)
    ap.add_argument('--context-file', default='context_t3')
    ap.add_argument('--features', default='features60_lag')
    ap.add_argument('--stem', default='swap_top30_t2', help='queen_swap.py output whose queens to use')
    ap.add_argument('--reps', type=int, default=20)
    ap.add_argument('--epochs', type=float, default=2.0)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--batch-games', type=int, default=64)
    ap.add_argument('--eval-items', type=int, default=3000)
    ap.add_argument('--limit', type=int, default=0, help='smoke test: only N training items')
    a = ap.parse_args(argv)

    t0 = time.time()
    dev = device()
    pool = QS.Pool(a.cache, a.context_file)
    d = os.path.join(RUNS, a.run)
    sfx = '_' + a.cfg.replace('+', '_') if a.cfg != 'ids' else ''
    z = np.load(os.path.join(d, f'emb{sfx}_f{a.fold}.npz'))
    model, info = load_model(os.path.join(d, f'{a.cfg}_f{a.fold}.pt'), pool, dev)
    vocab = {int(u): i for i, u in enumerate(z['user_id']) if u >= 0}
    top = [int(u) for u in np.load(os.path.join(d, a.stem + '.npz'))['user_id']]
    K, tix = len(top), {u: k for k, u in enumerate(top)}
    emb_idx = torch.tensor([vocab[u] for u in top], device=dev)

    items = np.array([(int(g), side, tix[int(u)]) for side, qarr in ((0, pool.qb), (1, pool.qg))
                      for g in np.flatnonzero(np.isin(qarr, top)) for u in [qarr[g]]], np.int64)
    rng = np.random.default_rng(0)
    if a.limit:
        items = items[rng.permutation(len(items))[:a.limit]]
    ev = items[np.sort(rng.permutation(len(items))[:a.eval_items])]
    games = np.unique(items[:, 0])
    view = RN.Games(QS.SPLIT, None, cache=a.cache, extras='lagged', games=games, features=a.features,
                    intents=info['intents'])
    pos = {int(g): i for i, g in enumerate(view.sel)}
    n = view.n
    vb = np.array([vocab.get(int(u), 0) for u in pool.qb], np.int64)
    vg = np.array([vocab.get(int(u), 0) for u in pool.qg], np.int64)
    sq = (np.repeat(vb, pool.L), np.repeat(vg, pool.L))
    # which sides of each game carry a swapped queen (their queen slot is trained)
    gside = {}
    for g, s, _ in items:
        gside.setdefault(int(g), [False, False])[s] = True
    print(f'{K} queens, {len(items)} items, {len(games)} games, eval {len(ev)} items; {a.reps} replicates', flush=True)

    for p in model.parameters():
        p.requires_grad_(False)
    W = model.emb.weight
    orig = W.detach().clone()
    mask = torch.zeros(len(W), 1, device=dev); mask[emb_idx] = 1

    def batch(gi):
        b = view.batch(gi)
        qb, qg = QS.batch_queens(sq, b['idx'], n, True)
        return b, QS.model_inputs(model, pool, b, n, qb, qg, dev)

    def refit(wg, seed):
        torch.manual_seed(seed)
        with torch.no_grad():
            W.copy_(orig); W[emb_idx] = 0.1 * torch.randn(K, W.shape[1], device=dev)
        W.requires_grad_(True)
        opt = torch.optim.Adam([W], lr=a.lr)
        # repeat each game by its integer bootstrap count, so every replicate takes as many steps as the full refit
        gl = np.repeat(games, wg.astype(np.int64)); ww = np.ones(len(gl))
        steps_ep = math.ceil(len(gl) / a.batch_games); total = max(1, int(steps_ep * a.epochs))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
        model.train()  # cuDNN RNN backward needs train mode (inter-layer dropout as in training)
        step, r = 0, np.random.default_rng(seed)
        while step < total:
            order = r.permutation(len(gl))
            for s in range(0, len(gl), a.batch_games):
                if step >= total:
                    break
                sel = order[s:s + a.batch_games]
                b, args = batch([pos[int(g)] for g in gl[sel]])
                lens = np.asarray(b['lens'])
                out = model(*args)
                nxt = b['int_next'].to(dev)
                wst = torch.as_tensor(np.repeat(ww[sel], lens), device=dev, dtype=torch.float32)
                loss, den = 0.0, 0.0
                for side in (0, 1):
                    on = torch.as_tensor(np.repeat([gside[int(g)][side] for g in gl[sel]], lens), device=dev)
                    slot = QS.QSLOT[side]
                    ce = F.cross_entropy(out['intent'][:, slot].float(), nxt[:, slot], reduction='none')
                    loss = loss + (ce * wst * on).sum(); den = den + (wst * on).sum()
                loss = loss / den.clamp_min(1)
                opt.zero_grad(); loss.backward()
                W.grad.mul_(mask)
                opt.step(); sched.step(); step += 1
        W.requires_grad_(False)
        model.eval()
        return float(loss.detach())

    @torch.no_grad()
    def measure():
        A = np.zeros((len(MAPS), K, K)); X = np.zeros((len(MAPS), K, QS.N_ACT)); N = np.zeros(len(MAPS))
        AO = np.zeros((K, K, K)); XO = np.zeros((K, K, QS.N_ACT)); NO = np.zeros(K); CEO = np.zeros((K, K))
        ce_own = 0.0
        for side in (0, 1):
            it = ev[ev[:, 1] == side]
            for s in range(0, len(it), a.batch_games):
                chunk = it[s:s + a.batch_games]
                b, args = batch([pos[int(g)] for g in chunk[:, 0]])
                lens = np.asarray(b['lens'])
                mp = F.one_hot(b['x'][:, 45:49].argmax(1).to(dev), len(MAPS)).double()
                slot = QS.QSLOT[side]
                owner = torch.as_tensor(np.repeat(chunk[:, 2], lens), device=dev)
                nxt = b['int_next'][:, slot].to(dev)
                L = []
                for k in range(K):
                    args[3 + side] = torch.full_like(args[3 + side], int(emb_idx[k]))
                    L.append(F.log_softmax(model(*args)['intent'][:, slot].float(), -1))
                L = torch.stack(L); P = L.exp()
                A += torch.einsum('sm,sjk->mjk', mp, torch.einsum('jsa,ksa->sjk', P, L).double()).cpu().numpy()
                X += torch.einsum('sm,jsa->mja', mp, P.double()).cpu().numpy()
                N += mp.sum(0).cpu().numpy()
                oh = F.one_hot(owner, K).double()
                AO += torch.einsum('so,sjk->ojk', oh, torch.einsum('jsa,ksa->sjk', P, L).double()).cpu().numpy()
                XO += torch.einsum('so,jsa->oja', oh, P.double()).cpu().numpy()
                NO += oh.sum(0).cpu().numpy()
                CEO -= torch.einsum('so,js->oj', oh, L.gather(2, nxt[None, :, None].expand(K, -1, 1))[..., 0].double()).cpu().numpy()
                ce_own -= float(L[owner, torch.arange(len(owner), device=dev), nxt].sum())
        return A, X, N, ce_own / N.sum(), (AO, XO, NO, CEO)

    reps, RA, RX, RN_, CE, LOSS, EMB, OWN = [], [], [], [], [], [], [], []
    G = len(games)
    out_p = os.path.join(d, a.stem + ('_boot' if not a.limit else f'_boot_limit{a.limit}') + '.npz')
    for r in range(-1, a.reps + 1):
        tr = time.time()
        if r == -1:
            with torch.no_grad():
                W.copy_(orig)
            loss = float('nan')
        else:
            wg = np.ones(G) if r == 0 else np.random.default_rng(1000 + r).poisson(1.0, G).astype(np.float64)
            loss = refit(wg, 1000 + r)
        A, X, N, ce, own = measure()
        reps.append(r); RA.append(A); RX.append(X); RN_.append(N); CE.append(ce); LOSS.append(loss)
        EMB.append(W[emb_idx].detach().cpu().numpy()); OWN.append(own)
        np.savez(out_p, user_id=np.array(top), rep=np.array(reps), A=np.array(RA), MIX=np.array(RX), N=np.array(RN_),
                 ce=np.array(CE), train_loss=np.array(LOSS), maps=np.array(MAPS), eval_items=ev,
                 emb=np.array(EMB), AO=np.array([o[0] for o in OWN], np.float32), MIXO=np.array([o[1] for o in OWN], np.float32),
                 NO=np.array([o[2] for o in OWN]), CEO=np.array([o[3] for o in OWN], np.float32))
        dg = np.diagonal(A.sum(0)); kl = (dg[:, None] - A.sum(0)) / N.sum(); skl = 1000 * (kl + kl.T) / 2
        print(f'rep {r:3d}: eval own-queen CE {ce:.4f}  last train loss {loss:.4f}  mean pair sKL '
              f'{skl[np.triu_indices(K, 1)].mean():.2f}  {time.time() - tr:.0f}s (total {time.time() - t0:.0f}s)', flush=True)
    print('wrote', out_p)


if __name__ == '__main__':
    main()

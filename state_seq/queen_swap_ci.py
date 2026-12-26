"""Bootstrap intervals for the queen swap.

--source refit (default): from queen_boot.py, which refits the queens' embeddings on resampled games. Interval =
point estimate (the full queen_swap.py run) +- 1.96 x the standard deviation across refit replicates (measured on a
fixed subset of states). This is the interval to use: it covers how well each queen's embedding is pinned down by
her games.

--source games: resample the replayed games with the model fixed (queen_swap.py --per-game). Kept as a check: with
millions of states these intervals are near zero, because they ignore embedding uncertainty.

For every pair of swapped queens (j, k), on all maps and per map:
  - symmetric KL between their predicted next-action distributions (milli-nats per state), and
  - the gap in predicted share of each action, mix_k - mix_j (both on the same game states, so the gap is paired).

Games are resampled with replacement (both sides of a game stay together), 1000 times; intervals are the 2.5/97.5
percentiles. They cover sampling of games only: the model is held fixed, so training noise is not included.

Writes results_<run>_<stem>_ci.json:
  pairs [[j, k], ...] (j < k), maps [all, day, ...],
  kl[map][pair] = [point, lo, hi]            (milli-nats)
  d[map][pair][action] = [point, lo, hi]     (share of k minus share of j)
"""
import argparse
import json
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
from train_mlp import RUNS  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', default='queens_all_skd')
    ap.add_argument('--stem', default='swap_top30_t2')
    ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--source', choices=['refit', 'games'], default='refit')
    a = ap.parse_args(argv)
    if a.source == 'refit':
        return from_refit(a)

    z = np.load(os.path.join(RUNS, a.run, a.stem + '_items.npz'))
    res = json.load(open(os.path.join(HERE, f'results_{a.run}_{a.stem}.json')))
    maps = res['maps']
    items, GA, GX, GN, GM = z['items'], z['A'], z['MIX'], z['N'], z['map']
    K, NA = GX.shape[1], GX.shape[2]
    assert len(res['queens']) == K

    # one row per game (merge the two sides when both queens are swapped)
    games, inv = np.unique(items[:, 0], return_inverse=True)
    G = len(games)
    feat = np.concatenate([GA.reshape(len(items), -1), GX.reshape(len(items), -1), GN[:, None]], 1).astype(np.float64)
    per = np.zeros((G, feat.shape[1])); np.add.at(per, inv, feat)
    gmap = np.zeros(G, np.int64); gmap[inv] = GM
    print(f'{len(items)} items, {G} games, {K} queens, {a.boot} resamples', flush=True)

    rng = np.random.default_rng(a.seed)
    W = np.stack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(a.boot)]).astype(np.float64)
    W = np.concatenate([np.ones((1, G)), W])        # row 0: the point estimate
    Wt, Pt = torch.from_numpy(W), torch.from_numpy(per)
    pairs = [(j, k) for j in range(K) for k in range(j + 1, K)]
    jj, kk = np.array(pairs).T
    out = dict(pairs=pairs, maps=['all'] + maps, boot=a.boot, kl={}, d={})
    for mi, mname in enumerate(['all'] + maps):
        mask = np.ones(G) if mname == 'all' else (gmap == mi - 1).astype(np.float64)
        S = (Wt * torch.from_numpy(mask)) @ Pt         # (B+1, F)
        A = S[:, :K * K].reshape(-1, K, K).numpy()
        X = S[:, K * K:K * K + K * NA].reshape(-1, K, NA).numpy()
        N = S[:, -1].numpy()
        dg = np.diagonal(A, axis1=1, axis2=2)
        skl = 1000 * (dg[:, jj] + dg[:, kk] - A[:, jj, kk] - A[:, kk, jj]) / (2 * N[:, None])     # (B+1, P)
        dd = (X[:, kk] - X[:, jj]) / N[:, None, None]                                              # (B+1, P, NA)
        lo, hi = np.percentile(skl[1:], [2.5, 97.5], axis=0)
        out['kl'][mname] = np.stack([skl[0], lo, hi], -1).round(3).tolist()
        lo, hi = np.percentile(dd[1:], [2.5, 97.5], axis=0)
        out['d'][mname] = np.stack([dd[0], lo, hi], -1).round(5).tolist()
        sig = ((lo > 0) | (hi < 0)).mean()
        w = np.median(skl[1:].std(0) / skl[0])
        print(f'{mname:9s} games {int(mask.sum()):6d}  median KL rel. sd {100 * w:.1f}%  '
              f'action gaps whose 95% CI excludes 0: {100 * sig:.0f}%  median CI width {100 * np.median(hi - lo):.2f} pts',
              flush=True)
    p = os.path.join(HERE, f'results_{a.run}_{a.stem}_ci_games.json')
    json.dump(out, open(p, 'w'))
    print('wrote', p)


def from_refit(a):
    res = json.load(open(os.path.join(HERE, f'results_{a.run}_{a.stem}.json')))
    z = np.load(os.path.join(RUNS, a.run, a.stem + '_boot.npz'))
    maps, K = res['maps'], len(res['queens'])
    assert list(z['user_id']) == [q['id'] for q in res['queens']]
    rep = z['rep']; boot = rep >= 1
    pairs = [(j, k) for j in range(K) for k in range(j + 1, K)]
    jj, kk = np.array(pairs).T
    out = dict(pairs=pairs, maps=['all'] + maps, source='refit', reps=int(boot.sum()), kl={}, d={}, check={})
    print(f'{boot.sum()} refit replicates; eval own-queen CE: original {z["ce"][rep == -1][0]:.4f}, '
          f'refit on all games {z["ce"][rep == 0][0]:.4f}, replicates {z["ce"][boot].mean():.4f}', flush=True)
    for mi, mname in enumerate(['all'] + maps):
        sel = slice(None) if mname == 'all' else [mi - 1]
        A = z['A'][:, sel].sum(1); X = z['MIX'][:, sel].sum(1); N = z['N'][:, sel].sum(1)
        dg = np.diagonal(A, axis1=1, axis2=2)
        skl = 1000 * (dg[:, jj] + dg[:, kk] - A[:, jj, kk] - A[:, kk, jj]) / (2 * N[:, None])   # (R, P)
        dd = (X[:, kk] - X[:, jj]) / N[:, None, None]                                            # (R, P, NA)
        pk = np.array(res['skl'] if mname == 'all' else res['skl_map'][mi - 1]) * 1000
        pk = pk[jj, kk]
        mix = np.array(res['mix'] if mname == 'all' else res['mix_map'][mi - 1])
        pd_ = mix[kk] - mix[jj]
        sk, sd = skl[boot].std(0, ddof=1), dd[boot].std(0, ddof=1)
        out['kl'][mname] = np.stack([pk, np.maximum(pk - 1.96 * sk, 0), pk + 1.96 * sk], -1).round(3).tolist()
        out['d'][mname] = np.stack([pd_, pd_ - 1.96 * sd, pd_ + 1.96 * sd], -1).round(5).tolist()
        sig = (np.abs(pd_) > 1.96 * sd)
        # bias check: refit on all games vs the original embedding, on the same eval states
        r0, rm = skl[rep == 0][0], skl[rep == -1][0]
        out['check'][mname] = dict(eval_skl_original=float(rm.mean()), eval_skl_refit_all=float(r0.mean()),
                                   eval_skl_boot_mean=float(skl[boot].mean()),
                                   corr_refit_vs_original=float(np.corrcoef(r0, rm)[0, 1]))
        print(f'{mname:9s} states {int(N[0]):7d}  pair sKL on eval states: original {rm.mean():.2f}, refit {r0.mean():.2f}, '
              f'boot mean {skl[boot].mean():.2f} (r refit~orig {np.corrcoef(r0, rm)[0, 1]:.2f}); median sKL sd '
              f'{np.median(sk):.2f} ({100 * np.median(sk / pk):.0f}% of point); gaps clear of 0: {100 * sig.mean():.0f}%; '
              f'median gap CI half-width {196 * np.median(sd):.2f} pts', flush=True)
    p = os.path.join(HERE, f'results_{a.run}_{a.stem}_ci.json')
    json.dump(out, open(p, 'w'))
    print('wrote', p)


if __name__ == '__main__':
    main()

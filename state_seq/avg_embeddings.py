#!/usr/bin/env python3
"""Average a player_style.py run's worker embeddings across CV folds, after aligning the folds by generalized
orthogonal Procrustes (each fold's centred embedding rotated onto the running mean, repeated until it settles).

Workers: those with an embedding in every fold. w_games is the mean over folds of the training seat-games.
Also writes w_disp: each worker's mean cosine between their aligned fold vectors and the average (a per-player
reliability score). Queen arrays are copied from the first fold unchanged (not averaged).

usage: python state_seq/avg_embeddings.py --run players_v2 --cfg qw_ctx_time_head_seat
       -> runs/players_v2/emb_qw_ctx_time_head_seat_avg5.npz
"""
import argparse
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def procrustes(A, B):
    """Orthogonal R minimising |B R - A|."""
    U, _, Vt = np.linalg.svd(B.T @ A)
    return U @ Vt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', default='players_v2')
    ap.add_argument('--cfg', default='qw_ctx_time_head_seat')
    ap.add_argument('--folds', default='0,1,2,3,4')
    ap.add_argument('--iters', type=int, default=20)
    a = ap.parse_args(argv)
    folds = [int(f) for f in a.folds.split(',')]
    d = os.path.join(HERE, 'runs', a.run)
    Z = [np.load(os.path.join(d, f'emb_{a.cfg}_f{f}.npz')) for f in folds]
    maps = [{int(u): i for i, u in enumerate(z['w_user_id']) if u >= 0} for z in Z]
    ids = sorted(set.intersection(*[set(m) for m in maps]))
    X = [z['w_emb'][[m[u] for u in ids]].astype(np.float64) for z, m in zip(Z, maps)]
    X = [x - x.mean(0) for x in X]
    G = np.mean([z['w_games'][[m[u] for u in ids]] for z, m in zip(Z, maps)], 0)
    ref = X[0]
    for it in range(a.iters):
        Xa = [x @ procrustes(ref, x) for x in X]
        new = np.mean(Xa, 0)
        delta = np.linalg.norm(new - ref) / np.linalg.norm(ref)
        ref = new
        if delta < 1e-6:
            break
    nrm = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True)
    disp = np.mean([np.sum(nrm(x) * nrm(ref), 1) for x in Xa], 0)
    out = os.path.join(d, f'emb_{a.cfg}_avg{len(folds)}.npz')
    np.savez(out, w_emb=ref.astype(np.float32), w_user_id=np.array(ids), w_games=G, w_disp=disp,
             q_emb=Z[0]['q_emb'], q_user_id=Z[0]['q_user_id'], q_games=Z[0]['q_games'], folds=np.array(folds))
    print(f'{len(ids)} workers in all {len(folds)} folds; {it + 1} iterations (last change {delta:.1e}); '
          f'mean cosine fold vs average {disp.mean():.3f}; wrote {out}')


if __name__ == '__main__':
    main()

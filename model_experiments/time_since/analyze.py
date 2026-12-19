"""Usage: python analyze.py TRAIN_PREFIX VARIANTS [DATA_DIR]

Per-game bootstrap of log-loss deltas vs base, plus martingale R on the tournament holdout."""
import json, sys, numpy as np
D = sys.argv[3] if len(sys.argv) > 3 else 'data'
def load(h):
    return np.load(f'{D}/{h}_labels.npy'), np.load(f'{D}/{h}_game_ids.npy'), np.load(f'{D}/{h}_timestamps.npy')
def ll(p, y): return -(y * np.log(p) + (1 - y) * np.log(1 - p))
def boot(TR, h, variants, B=2000):
    y, g, _ = load(h); ug, gi = np.unique(g, return_inverse=True); cnt = np.bincount(gi)
    W = np.random.default_rng(0).multinomial(len(ug), np.ones(len(ug)) / len(ug), size=B)
    base = ll(np.load(f'{D}/pred_{TR}_{h}_base.npy'), y); out = {}
    for v in variants:
        d = np.bincount(gi, ll(np.load(f'{D}/pred_{TR}_{h}_{v}.npy'), y) - base)
        est = (W @ d) / (W @ cnt)
        out[v] = (d.sum() / cnt.sum(), np.percentile(est, 2.5), np.percentile(est, 97.5))
    return out
def mart_R(TR, v):
    y, g, t = load('hold'); n = len(y) // 2  # first half = unswapped
    p = np.load(f'{D}/pred_{TR}_hold_{v}.npy')[:n]; y, g = y[:n], g[:n]
    qv = den = 0.0
    for gid in np.unique(g):
        m = g == gid; pp = p[m]; path = np.r_[pp, y[m][0]]
        qv += np.sum(np.diff(path) ** 2); den += pp[0] * (1 - pp[0])
    return qv / den
TR = sys.argv[1]; vs = sys.argv[2].split(',')
for h in ['val', 'hold']:
    for v, (d, lo, hi) in boot(TR, h, vs).items():
        print(f'{TR} {h:5s} {v:18s} dLL={d:+.5f} [{lo:+.5f}, {hi:+.5f}]')
print({v: round(mart_R(TR, v), 3) for v in ['base'] + vs})

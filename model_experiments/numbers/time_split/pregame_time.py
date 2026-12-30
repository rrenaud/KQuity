#!/usr/bin/env python3
"""Causal pregame logits: every game's number comes from a model fitted only on games before its time block.

Time is cut into 61-day blocks with an edge at time_split.CUT. For each block, the logistic regressions of
pregame_logits.py (same inputs, C grid and per-player ridge terms) are fitted on all games of earlier blocks and applied
to that block. The penalty is picked on the latest earlier block: picking it on random earlier games, as before, lets
games from the same night leak and chooses penalties that are far too weak. Blocks with fewer than MIN earlier games get 0. Training and test games are treated alike, so a model
trained on these numbers sees them as noisy as they will be later. Refitting continues through the test period, as a
live system would; each test game still only uses games before its block.

Writes <cache>/all/pregame_logits_f0.npz (fold 0 = the time split) and player_rates.npz.
usage: python pregame_time.py [--limit-blocks N] [--jobs 8]
"""
import argparse, os, sys, time
from types import SimpleNamespace
import numpy as np
from joblib import Parallel, delayed
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import player_strength as PS, pregame_logits as PL, time_split as TS  # noqa: E401,E402
BLOCK, MIN, CS = 61 * 86400., 3000, [.003, .01, .03, .1, 1, 3]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--limit-blocks', type=int, default=0); ap.add_argument('--jobs', type=int, default=8); a = ap.parse_args()
    t0 = time.time(); cache = os.path.join(HERE, 'cache_scale', 'queens')
    D = PS.Data(SimpleNamespace(cache=cache, net_value=os.path.join(PS.OTHER, 'net_value', 'per_game.npz'), highlevel=os.path.join(PS.OTHER, 'highlevel_events', 'per_game.npz')))
    R = PS.past_rates(D, 5.0)
    if not a.limit_blocks:
        np.savez(os.path.join(cache, 'all', 'player_rates.npz'), q=R['q'].astype(np.float32), w=R['w'].astype(np.float32), known_q=D.P[:, PS.QSLOT] >= 0, known_w=D.P[:, PS.WSLOT] >= 0,
                 names_q=np.array(D.names['q'] + ['q exp']), names_w=np.array(D.names['w'] + ['w exp']), gid=D.gid)
    Xst, _, _ = PS.past_features(D, 5.0); Xc = PS.ctx_features(D, np.arange(D.G)); Xs = PL.session_features(D, os.path.join(HERE, 'cache_scale', 'sessions'))
    X = {'strength': np.c_[Xc, Xst], 'session': Xs, 'both': np.c_[Xc, Xst, Xs], 'stats': Xst, 'ts': Xc, 'statsid': Xst}
    t = TS.start(D.gid); block = np.floor((t - TS.CUT) / BLOCK).astype(int); bs = np.unique(block)
    if a.limit_blocks: bs = np.r_[bs[2:2 + a.limit_blocks], 0]
    print(f'{D.G} games, blocks {bs.min()}..{bs.max()} (test from 0), {time.time() - t0:.0f}s', flush=True)

    def one(b, nm):
        fit = block < b; use = block == b; t1 = time.time()
        if fit.sum() < MIN: return b, nm, None, None, int(fit.sum()), 0.
        assert t[fit].max() < t[use].min()
        z, C, *_ = PS.fit(X[nm], PS.id_features(D, fit, 10) if nm == 'statsid' else None, D.y, fit, block == b - 1, CS, .3 if nm == 'statsid' else 1.)
        return b, nm, z[use].astype(np.float32), C, int(fit.sum()), time.time() - t1
    out = np.zeros((D.G, len(PL.NAMES)), np.float32); pick = {}
    for b, nm, z, C, n, s in Parallel(a.jobs, return_as='generator_unordered', max_nbytes=None, require='sharedmem' if a.jobs == 1 else None)(delayed(one)(b, nm) for b in bs for nm in PL.NAMES):
        if z is not None: out[block == b, PL.NAMES.index(nm)] = z; pick[f'{nm} {b}'] = C
        if nm == 'statsid': print(f'block {b:+d} fitted on {n} games, C {C}, {s:.0f}s ({time.time() - t0:.0f}s)', flush=True)
    ll = lambda m, j: 1000 * float((np.logaddexp(0, out[m, j]) - D.y[m] * out[m, j]).mean())
    for j, nm in enumerate(PL.NAMES):
        print(f'{nm:9s} train {ll((block < 0) & np.isin(block, bs), j):.2f}  test {ll((block >= 0) & np.isin(block, bs), j):.2f}  test tournament {ll((block >= 0) & np.isin(block, bs) & D.tour, j):.2f} mn/game', flush=True)
    if not a.limit_blocks: np.savez(os.path.join(cache, 'all', 'pregame_logits_f0.npz'), logit=out, names=np.array(PL.NAMES), fold=0, chunk=block, gid=D.gid, C=str(pick))
    print('done', flush=True)


if __name__ == '__main__': main()

"""session_memory.build_index: causality, ordering, session cuts, duplicates. Pure numpy, no caches needed."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import session_memory as SM  # noqa: E402


def table(n=400, seed=0):
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ('game_id', 'cabinet', 'start', 'end', 'chain')}
    i = 0
    for cab in range(3):
        t = 1.7e9
        for _ in range(n):
            t += rng.choice([25, 60, 200, 9000], p=[.6, .2, .15, .05]); e = t + rng.uniform(40, 300)
            for dup in range(1 + (rng.random() < .05)):  # an overlapping duplicate record
                for k, v in zip(out, (0, cab, t + 5 * dup, e, dup == 0)):
                    out[k].append(v)
                i += 1
            t = e + 10
    out = {k: np.asarray(v) for k, v in out.items()}
    out['game_id'] = rng.permutation(i) + 1000
    return out


def test_history_is_causal_ordered_and_within_session():
    T = table()
    gid = np.random.default_rng(1).permutation(T['game_id'])[:900]
    ix = SM.build_index(gid, T, k=6)
    for g in range(len(gid)):
        r, h = ix['row'][g], ix['hist'][g]
        assert T['game_id'][r] == gid[g]
        # brute force: walk back over the chain games of the cabinet that ended before this one started
        c = np.flatnonzero((T['cabinet'] == T['cabinet'][r]) & T['chain'] & (T['end'] <= T['start'][r]))
        c = c[np.argsort(T['end'][c])][::-1]
        want, gaps, t = [], [], T['start'][r]
        for q in c:
            if t - T['end'][q] > SM.SESSION_GAP:
                break
            want.append(q); gaps.append(t - T['end'][q]); t = T['start'][q]
            if len(want) == 6:
                break
        assert h[h >= 0].tolist() == want[::-1]
        assert np.allclose(ix['gap'][g][::-1][:len(gaps)], gaps)
        assert (T['cabinet'][h[h >= 0]] == T['cabinet'][r]).all()


def test_session_never_splits_a_history():
    T = table(seed=3)
    ix = SM.build_index(T['game_id'], T, k=6)
    sess = np.full(len(T['game_id']), -1); sess[ix['row']] = ix['session']
    for g in range(len(ix['row'])):
        h = ix['hist'][g]
        assert (sess[h[h >= 0]] == ix['session'][g]).all()

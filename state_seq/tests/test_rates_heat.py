"""Tests for the next-minute rate and next-10 s heat targets (build_rates.py, build_heat.py) and the composable
aux spec (train_rnn.aux_terms).

    pytest state_seq/tests/test_rates_heat.py
"""
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(HERE)
REPO = os.path.dirname(SS)
sys.path.insert(0, REPO); sys.path.insert(0, SS)

import build_heat as BH  # noqa: E402
import build_rates as BR  # noqa: E402
import train_rnn as RN  # noqa: E402

CACHE = os.path.join(SS, 'cache_scale', 'tiny')
HAVE = all(os.path.isdir(os.path.join(CACHE, 'val', d)) for d in ('rates', 'heat'))


def test_aux_terms():
    assert RN.aux_terms('1a', 0.3) == {}
    assert RN.aux_terms('1c', 0.3) == {}
    assert RN.aux_terms('next_event', 0.3) == {'next_event': 0.3}
    assert RN.aux_terms('next_event', 0.0) == {}
    assert RN.aux_terms('next_event:0.1+intent_end:1', 9) == {'next_event': 0.1, 'intent_end': 1.0}
    assert RN.aux_terms('rates:1+snail:0.3', 9) == {'rates': 1.0, 'snail': 0.3}
    with pytest.raises(AssertionError):
        RN.aux_terms('next_event:0.1+bogus:1', 1)


def brute_rates(ts, prev, inc, t_end, window):
    n = len(ts)
    cnt = np.zeros_like(inc, dtype=np.int64)
    for t in range(n):
        for u in range(t, n):
            if ts[u] <= prev[t] + window + 1e-9:
                cnt[t] += inc[u]
    return cnt, np.clip(np.minimum(window, t_end - prev), 1e-3, None)


def test_window_counts_brute_force():
    rng = np.random.default_rng(0)
    ts = np.cumsum(rng.exponential(2.0, 80)) + 5
    prev = np.r_[5.0, ts[:-1]]
    inc = rng.integers(0, 2, (80, 10, BR.S)).astype(np.int16)
    t_end = ts[-1] + 0.5
    cnt, expo, _ = BR.window_counts(ts, prev, inc, t_end, 20.0)
    c2, e2 = brute_rates(ts, prev, inc, t_end, 20.0)
    assert (cnt == c2).all() and np.allclose(expo, e2)


def test_window_heat_brute_force():
    rng = np.random.default_rng(1)
    ets = np.sort(rng.uniform(0, 100, 300))
    cell = rng.integers(0, BH.ROWS * BH.COLS, 300)
    combat = rng.random(300) < 0.4
    prev = np.sort(rng.uniform(5, 100, 50))
    cnt, expo = BH.window_heat(ets, cell, combat, 100.0, prev)
    for t in range(len(prev)):
        m = (ets > prev[t]) & (ets <= prev[t] + BH.WINDOW)
        all_ = np.bincount(cell[m], minlength=BH.ROWS * BH.COLS).reshape(BH.ROWS, BH.COLS)
        com = np.bincount(cell[m & combat], minlength=BH.ROWS * BH.COLS).reshape(BH.ROWS, BH.COLS)
        assert (cnt[t, 1] == all_).all() and (cnt[t, 0] == com).all()
    assert np.allclose(expo, np.clip(np.minimum(BH.WINDOW, 100.0 - prev), 1e-3, None))


@pytest.mark.skipif(not HAVE, reason='tiny cache sidecars not built')
def test_swap_targets():
    """Swapped copies: rate slots roll by 5, snail displacement flips, heat columns mirror."""
    tr = RN.Games('train', 'teacher_logit', swap=True, cache=CACHE, extras='lagged',
                  states=__import__('train_mlp').TrainStates(CACHE))
    b0 = tr.batch(np.array([0])); b1 = tr.batch(np.array([tr.G]))
    from build_intents import SLOT_SWAP
    assert torch.equal(b1['rate_cnt'], b0['rate_cnt'][:, SLOT_SWAP])
    assert torch.equal(b1['snail_d'], -b0['snail_d'])
    assert torch.equal(b1['heat_cnt'], b0['heat_cnt'].flip(-1))
    assert torch.equal(b1['heat_expo'], b0['heat_expo'])


@pytest.mark.skipif(not HAVE, reason='tiny cache sidecars not built')
def test_sidecar_sanity():
    cnt = np.load(os.path.join(CACHE, 'val', 'rates', 'rate_cnt.npy'))
    expo = np.load(os.path.join(CACHE, 'val', 'rates', 'rate_expo.npy'))
    assert cnt.shape[1:] == (10, BR.S) and (expo > 0).all() and (expo <= BR.WINDOW).all()
    per_min = cnt.sum(0) / (expo.sum() / 60)
    assert per_min[[1, 2, 3, 4, 6, 7, 8, 9], 0].mean() > 5 * per_min[[0, 5], 0].mean()  # workers bank berries
    h = np.load(os.path.join(CACHE, 'val', 'heat', 'heat_cnt.npy'))
    assert (h[:, 0] <= h[:, 1]).all()  # combat is a subset of all

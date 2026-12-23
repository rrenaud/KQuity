"""Tests for the next-event targets (state_seq/build_events.py) and the next_event.py input path.

Synthetic tests encode games from tests/benchmark_events_000.csv.gz. Tests on built sidecars skip when
state_seq/cache_scale/n2000/*/events is missing (python state_seq/build_events.py --cache state_seq/cache_scale/n2000).

    pytest state_seq/tests/test_events.py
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

import build_events as BE  # noqa: E402
import event_codec as EC  # noqa: E402
import next_event as NE  # noqa: E402
from train_rnn import step_extras  # noqa: E402

CACHE = os.path.join(SS, 'cache_scale', 'n2000')
HAVE_EV = os.path.isdir(os.path.join(CACHE, 'val', 'events'))
needs_ev = pytest.mark.skipif(not HAVE_EV, reason='run build_events.py --cache state_seq/cache_scale/n2000')


@pytest.fixture(scope='module')
def encoded_games():
    games, ids = EC._read_csv_games(os.path.join(REPO, 'tests', 'benchmark_events_000.csv.gz'))
    out = []
    for g in ids:
        e = EC.encode_game(games[g])
        if e is not None and BE.walk_events(e) is not None:
            out.append(e)
        if len(out) >= 20:
            break
    assert out
    return out


@pytest.fixture(scope='module')
def table():
    return BE.load_class_table()


# ---------------------------------------------------------------- class table and swap

def test_swap_is_involution(table):
    p = BE.swap_class_perm(table)
    assert (p[p] == np.arange(len(p))).all()
    for c, k in enumerate(table['classes']):
        if k == 'other':
            assert p[c] == c
            continue
        op, team, sub = k.split(':')
        op2, team2, sub2 = table['classes'][p[c]].split(':')
        assert (op2, sub2) == (op, sub)
        assert team2 == {'blue': 'gold', 'gold': 'blue', 'none': 'none'}[team]


def test_class_table_covers_events(encoded_games, table):
    """Every opcode that occurs after 5 s gets a real class, except the rare ones merged into 'other' (spawn)."""
    merged_ops = {k.split(':')[0] for k in table['merged']} - {k.split(':')[0] for k in table['classes']}
    seen = set()
    for e in encoded_games:
        r = BE.walk_events(e)
        c = BE.classes_of(r['ev_op'], r['ev_team'], r['ev_sub'], table)
        for op, ci in zip(r['ev_op'], c):
            seen.add(BE.OP_NAMES[op])
            if table['classes'][ci] == 'other':
                assert BE.OP_NAMES[op] in merged_ops, BE.OP_NAMES[op]
    assert {'kill', 'carry_food', 'victory'} <= seen
    assert all(f'victory:{t}:{c}' in table['classes'] for t in ('blue', 'gold') for c in range(3))


def test_victory_is_last_event(encoded_games, table):
    for e in encoded_games:
        r = BE.walk_events(e)
        assert BE.OP_NAMES[r['ev_op'][-1]] == 'victory'


def test_dt_buckets():
    b = BE.dt_bucket([0, 0.01, 0.05, 0.06, 0.15, 0.35, 0.65, 1.0, 1.5, 2.5, 2.51, 30])
    assert b.tolist() == [0, 1, 1, 2, 2, 3, 4, 5, 6, 7, 8, 8]


# ---------------------------------------------------------------- no leak of ts_t into the inputs

def _tokens(enc):
    """(delta_cs, op_bytes) per event of an encoded game."""
    pos, out = 1, []
    while pos < len(enc):
        b = enc[pos]; pos += 1
        if b & 0x80:
            d = ((b & 0x7F) << 8) | enc[pos]; pos += 1
        else:
            d = b
        sz = EC._OPCODE_SIZES[enc[pos] >> 4]
        out.append((d, bytes(enc[pos:pos + sz]))); pos += sz
    return out


def _encode(header, toks):
    buf = bytearray([header])
    for d, ob in toks:
        buf += bytes([d]) if d < 128 else bytes([0x80 | (d >> 8), d & 0xFF])
        buf += ob
    return bytes(buf)


def test_lagged_inputs_never_use_event_time(encoded_games):
    """Delay one event: every input of rows up to and including it (lagged extras, snail_lag) is unchanged, its
    dt target changes, and the WP extras (which do contain ts_t) change -- so the check has power."""
    n_snail = 0
    for e in encoded_games:
        toks = _tokens(e)
        assert _encode(e[0], toks) == e
        r0 = BE.walk_events(e)
        ts = np.cumsum([d for d, _ in toks]) / 100
        kept = np.flatnonzero(ts > 5)
        for j in kept[len(kept) // 3::max(1, len(kept) // 4)]:  # a few events per game
            t2 = list(toks); t2[j] = (t2[j][0] + 37, t2[j][1])
            r1 = BE.walk_events(_encode(e[0], t2))
            row = int(np.searchsorted(kept, j))  # row index of event j
            sl = slice(0, row + 1)
            ex0 = NE.lagged_extras(r0['ev_dt_lag'], r0['ev_ts_prev'])[sl]
            ex1 = NE.lagged_extras(r1['ev_dt_lag'], r1['ev_ts_prev'])[sl]
            np.testing.assert_array_equal(ex0, ex1)
            np.testing.assert_allclose(r0['snail_lag'][:row + 1], r1['snail_lag'][:row + 1], atol=1e-9)
            assert abs(r1['ev_dt'][row] - r0['ev_dt'][row] - 0.37) < 1e-6
            off = np.array([0, len(r0['ts'])])
            w0 = step_extras(np.asarray(r0['ts'], np.float32), off)
            w1 = step_extras(np.asarray(r1['ts'], np.float32), off)
            assert not np.allclose(w0[row], w1[row])
            n_snail += int(np.any(np.abs(np.diff(r0['snail_lag'])) > 0))
    assert n_snail > 0  # some perturbed game had a moving snail


def test_lagged_extras_identities(encoded_games):
    for e in encoded_games:
        r = BE.walk_events(e)
        ts, tp, dt, lag = (np.asarray(r[k], np.float64) for k in ('ts', 'ev_ts_prev', 'ev_dt', 'ev_dt_lag'))
        np.testing.assert_allclose(ts - tp, dt, atol=1e-6)
        np.testing.assert_allclose(tp[1:], ts[:-1], atol=1e-6)
        np.testing.assert_allclose(lag[1:], dt[:-1], atol=1e-6)


# ---------------------------------------------------------------- built sidecars

@needs_ev
@pytest.mark.parametrize('split', ['train', 'val', 'tourn_old'])
def test_sidecar_alignment(split):
    from build_data import load_split
    d = load_split(split, ['timestamps', 'features'], out=CACHE)
    ev = {k: np.load(os.path.join(CACHE, split, 'events', k + '.npy')) for k in BE.EV_ARRAYS}
    n = len(d['timestamps'])
    assert all(len(v) == n for v in ev.values())
    np.testing.assert_allclose(np.asarray(d['timestamps'], np.float64) - ev['ev_ts_prev'], ev['ev_dt'], atol=1e-3)
    X = np.asarray(d['features'], np.float64)
    from fast_materialize import SCREEN_WIDTH, SPEED_SNAIL_PPS
    np.testing.assert_allclose(X[:, 49] - ev['ev_dt'] * X[:, 50] * SPEED_SNAIL_PPS / SCREEN_WIDTH, ev['snail_lag'], atol=1e-5)


@needs_ev
def test_virtual_swap(table):
    from symmetry import swap_teams
    d = NE.NEData(CACHE, 'val', table)
    idx = np.arange(0, d.n, 997)
    np.testing.assert_array_equal(d.classes(idx + d.n), d.perm_cls[d.classes(idx)])
    np.testing.assert_allclose(d.features(idx + d.n), swap_teams(d.features(idx), np.zeros(len(idx), np.int8))[0])
    f, ok = d.lag(idx + d.n, 3); f0, ok0 = d.lag(idx, 3)
    np.testing.assert_allclose(f, swap_teams(f0, np.zeros(len(idx), np.int8))[0])
    assert (ok == ok0).all() and (f0[ok0 == 0] == 0).all()


@needs_ev
def test_swap_equivariance(table):
    """A model symmetrised by construction has swap_kl 0, an arbitrary one does not: checks swap_kl, the
    virtual feature swap and the class permutation together."""
    d = NE.NEData(CACHE, 'val', table)
    perm = torch.as_tensor(d.perm_cls)
    sw_perm = torch.as_tensor(d.perm); sw_sign = torch.as_tensor(d.sign)
    torch.manual_seed(0)
    base = NE.NEMLP(NE.Standardize(np.zeros(52, np.float32), np.ones(52, np.float32)), d.C, 32, 2, 0.0)

    class Sym(torch.nn.Module):
        def __init__(self, m):
            super().__init__(); self.m = m

        def forward(self, x):
            a_ev, a_dt = self.m(x)
            b_ev, b_dt = self.m(x[:, sw_perm] * sw_sign)
            return a_ev + b_ev[:, perm], a_dt + b_dt

    assert NE.swap_kl(NE.Runner(Sym(base), 'probe'), d, n_games=20) < 1e-8
    assert NE.swap_kl(NE.Runner(base, 'probe'), d, n_games=20) > 1e-4


@needs_ev
def test_train_rnn_lagged_games(table):
    """train_rnn.Games(extras='lagged') feeds snail_lag and the lagged clock, and swaps event classes with the game."""
    import train_mlp as M
    import train_rnn as RN
    states = M.TrainStates(CACHE)
    g = RN.Games('train', None, swap=True, cache=CACHE, states=states, extras='lagged')
    d = NE.NEData(CACHE, 'train', table)
    for games in ([0, 5, 17], [g.G + 0, g.G + 5]):
        b = g.batch(np.array(games))
        np.testing.assert_allclose(b['x'].numpy(), d.features(b['idx']), atol=1e-5)
        np.testing.assert_allclose(b['extra'].numpy(), d.extra(b['idx']))
        np.testing.assert_array_equal(b['ev'].numpy(), d.classes(b['idx']))
        np.testing.assert_array_equal(b['dtb'].numpy(), d.buckets(b['idx']))

"""Tests for state_seq: teacher sum identity, holdout exclusion, symmetry round-trip, batch packing.

The teacher and symmetry tests materialize a few games from tests/benchmark_events_000.csv.gz. Tests that
need the built cache (python state_seq/build_data.py --max-games 2000) skip when it is missing.

    pytest state_seq/test_state_seq.py
"""
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO); sys.path.insert(0, HERE)

import build_data as B  # noqa: E402
import teacher as T  # noqa: E402
from symmetry import swap_teams  # noqa: E402

HAVE_CACHE = os.path.exists(os.path.join(B.CACHE, 'train', 'features.npy'))
needs_cache = pytest.mark.skipif(not HAVE_CACHE, reason='run state_seq/build_data.py first')


@pytest.fixture(scope='module')
def bench():
    from fast_materialize import fast_materialize
    X, y, g, ts = fast_materialize(os.path.join(REPO, 'tests', 'benchmark_events_000.csv.gz'))
    keep = np.isin(g, np.unique(g)[:40])
    return X[keep], y[keep], g[keep], ts[keep]


@pytest.fixture(scope='module')
def booster():
    return T.load_teacher()


def test_teacher_sum_identity(bench, booster):
    X = bench[0]
    assert T.check_sum_identity(booster, X, n=10_000) < 1e-3
    r = T.teacher_arrays(booster, X, threads=2)
    assert r['leaves'].dtype == np.uint8 and r['leaves'].shape == (len(X), T.N_TREES)
    assert np.abs(r['contrib'].astype(np.float64).sum(1) + T.INIT_SCORE - r['teacher_logit']).max() < 5e-3


@needs_cache
def test_teacher_sum_identity_cache(booster):
    d = B.load_split('train', ['features', 'teacher_logit', 'contrib', 'contrib_swap', 'teacher_logit_swap'])
    assert T.check_sum_identity(booster, d['features'], n=10_000) < 1e-3
    idx = np.sort(np.random.default_rng(0).choice(len(d['teacher_logit']), 10_000, replace=False))
    for c, lg in (('contrib', 'teacher_logit'), ('contrib_swap', 'teacher_logit_swap')):
        err = np.abs(np.asarray(d[c][idx], np.float64).sum(1) - d[lg][idx]).max()
        assert err < 5e-3, (c, err)  # float16 storage


def test_holdout_selection_excludes_holdouts():
    hold = B.holdout_ids()
    assert len(hold) >= 693 + 1231
    tr, va = B.select_train_val(5000, 500, hold)
    assert not np.isin(tr, hold).any() and not np.isin(va, hold).any()
    assert len(np.intersect1d(tr, va)) == 0


@needs_cache
def test_cache_has_no_holdouts():
    hold = B.holdout_ids()
    for split in ('train', 'val'):
        g = B.load_split(split, ['game_ids'])['game_ids']
        assert not np.isin(np.unique(g), hold).any()
    tr = np.unique(B.load_split('train', ['game_ids'])['game_ids'])
    va = np.unique(B.load_split('val', ['game_ids'])['game_ids'])
    assert len(np.intersect1d(tr, va)) == 0


def test_symmetry_round_trip(bench):
    X, y = bench[0], bench[1]
    Xs, ys = swap_teams(X, y)
    X2, y2 = swap_teams(Xs, ys)
    np.testing.assert_array_equal(X2, X); np.testing.assert_array_equal(y2, y)


def test_swapped_teacher_is_recomputed_and_near_antisymmetric(bench, booster):
    X, y = bench[0], bench[1]
    a = T.teacher_arrays(booster, X, threads=2)['teacher_logit']
    b = T.teacher_arrays(booster, swap_teams(X, y)[0], threads=2)['teacher_logit']
    # approximately antisymmetric, but not exactly: that is why *_swap arrays are recomputed
    assert np.corrcoef(a, -b)[0, 1] > 0.95


@needs_cache
def test_virtual_swap_matches_symmetry():
    from train_mlp import TrainStates
    data = TrainStates()
    idx = np.array([0, 5, data.n, data.n + 5, 2 * data.n - 1])
    X = data.features(idx); y = data.labels(idx)
    base = np.asarray(data.d['features'][idx % data.n]); yb = np.asarray(data.d['labels'][idx % data.n])
    Xs, ys = swap_teams(base, yb)
    s = idx >= data.n
    np.testing.assert_array_equal(X[~s], base[~s]); np.testing.assert_array_equal(X[s], Xs[s])
    np.testing.assert_array_equal(y[s], ys[s]); np.testing.assert_array_equal(y[~s], yb[~s])
    lg = data.array('teacher_logit', idx)
    np.testing.assert_array_equal(lg[s], np.asarray(data.d['teacher_logit_swap'])[idx[s] % data.n])


def test_offsets_and_unknown_map_drop():
    g = np.array([7, 7, 3, 3, 3, 9])
    np.testing.assert_array_equal(B.offsets_of(g), [0, 2, 5, 6])
    with pytest.raises(AssertionError):
        B.offsets_of(np.array([1, 2, 1]))
    X = np.zeros((6, 52), np.float32); X[:2, 45] = 1; X[5, 46] = 1  # game 3 has no map
    Xk, yk, gk, _, bad = B.drop_unknown_maps(X, np.zeros(6), g, np.zeros(6))
    assert bad == 1 and list(gk) == [7, 7, 9]


def test_pack_unpack_batch_of_games():
    from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
    from train_rnn import from_padded, to_padded
    lens = np.array([3, 1, 5, 2])
    flat = torch.arange(lens.sum() * 4, dtype=torch.float32).view(-1, 4)
    pad = to_padded(flat, lens)
    assert pad.shape == (4, 5, 4)
    packed = pack_padded_sequence(pad, torch.as_tensor(lens), batch_first=True, enforce_sorted=False)
    unpacked, out_lens = pad_packed_sequence(packed, batch_first=True)
    np.testing.assert_array_equal(out_lens.numpy(), lens)
    torch.testing.assert_close(from_padded(unpacked, lens), flat)


def test_gru_is_causal_and_batch_invariant():
    """A state's output depends only on its game's earlier states, not on padding or batch mates."""
    from train_mlp import Standardize
    from train_rnn import SeqModel
    torch.manual_seed(0)
    m = SeqModel('2a', Standardize(np.zeros(52), np.ones(52)), hidden=16, layers=2).eval()
    lens = np.array([4, 2, 6])
    x = torch.randn(lens.sum(), 52); e = torch.randn(lens.sum(), 2)
    full, _, _ = m(x, e, lens)
    s = int(lens[0])
    alone, _, _ = m(x[s:s + 2], e[s:s + 2], np.array([2]))
    torch.testing.assert_close(full[s:s + 2], alone, atol=1e-5, rtol=1e-5)
    x2 = x.clone(); x2[3] += 10  # perturb game 0's last state
    out2, _, _ = m(x2, e, lens)
    torch.testing.assert_close(out2[:3], full[:3]); assert not torch.allclose(out2[3], full[3])


def test_residual_arm_starts_at_teacher():
    from train_mlp import Standardize
    from train_rnn import SeqModel
    m = SeqModel('2b', Standardize(np.zeros(52), np.ones(52)), hidden=8, layers=1).eval()
    lens = np.array([3, 2]); base = torch.randn(5)
    out, _, _ = m(torch.randn(5, 52), torch.randn(5, 2), lens, base)
    torch.testing.assert_close(out, base)


def test_step_extras():
    from train_rnn import step_extras
    ts = np.array([5.0, 7.0, 10.0, 2.0, 3.0], np.float32); off = np.array([0, 3, 5])
    e = step_extras(ts, off)
    np.testing.assert_allclose(np.exp(e[:, 0]) - 0.01, [5, 2, 3, 2, 1], rtol=1e-5)
    np.testing.assert_allclose(e[:, 1], ts / 60)


def test_ple_encoding_monotone():
    from train_mlp import PLE
    edges = [np.array([0.0, 1.0, 3.0])] + [np.array([])] * 51
    enc = PLE(edges, np.zeros(52), np.ones(52))
    x = torch.zeros(3, 52); x[:, 0] = torch.tensor([-1.0, 2.0, 5.0])
    out = enc(x)
    assert enc.out_dim == 2 + 51
    torch.testing.assert_close(out[:, :2], torch.tensor([[0.0, 0.0], [1.0, 0.5], [1.0, 1.0]]))


def test_soft_label_kd_loss():
    """1s: alpha=0 is plain BCE on labels; at alpha=1 the gradient vanishes when the student matches the teacher."""
    import torch
    import torch.nn.functional as F
    from train_mlp import train_loss

    class FakeAux:
        kind, name = '1s', 'teacher_logit'

        def __init__(self, t):
            self.t = t

        def train(self, idx):
            return self.t[idx]

    torch.manual_seed(0)
    t = torch.randn(64)
    y = (torch.rand(64) < 0.5).float()
    idx = np.arange(64)
    z = torch.randn(64, requires_grad=True)
    aux = FakeAux(t)
    assert torch.allclose(train_loss(z, y, aux, None, idx, 0.0, 'cpu'), F.binary_cross_entropy_with_logits(z, y))
    for T in (1.0, 2.0):
        zt = t.clone().requires_grad_(True)
        train_loss(zt, y, aux, None, idx, 1.0, 'cpu', kd_temp=T).backward()
        assert zt.grad.abs().max() < 1e-6

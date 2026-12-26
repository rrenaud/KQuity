"""Tests for the GRU speed options (state_seq/gru_fast.py, train_rnn.fast_cfg).

Checks that the defaults leave train_rnn on the original path, that GpuGames batches equal Games.batch (with
swaps, a CV-fold subset of games, and lagged extras with next-event classes), and that seq_forward (packed and
padded) matches SeqModel.forward. Runs on the CPU; the GPU tests run on whatever torch.cuda finds (CUDA or ROCm).
Skips when the small caches (state_seq/cache_scale/tiny, mini5k) are missing.

    pytest state_seq/tests/test_gru_fast.py
"""
import argparse
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(SS)); sys.path.insert(0, SS)

import gru_fast as GF  # noqa: E402
import train_rnn as R  # noqa: E402
from train_mlp import TrainStates, build_encoder, epoch_order  # noqa: E402

TINY = os.path.join(SS, 'cache_scale', 'tiny')
MINI = os.path.join(SS, 'cache_scale', 'mini5k')
needs = lambda c: pytest.mark.skipif(not os.path.isdir(os.path.join(c, 'train')), reason=f'{c} missing')  # noqa: E731
DEVS = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])


def same_batch(a, b, keys):
    for k in keys:
        x, y = a[k], b[k]
        if torch.is_tensor(y):
            y = y.cpu()
        x = torch.as_tensor(np.asarray(x)) if not torch.is_tensor(x) else x
        assert torch.equal(x, torch.as_tensor(y).to(x.dtype)), k


def test_defaults_are_original_path():
    a = R.parse_args([])
    assert R.fast_cfg(a) == dict(data=0, mode='orig', amp='none', bucket=0)
    assert R.fast_cfg(argparse.Namespace()) == R.fast_cfg(a)  # callers' namespaces without the new flags
    order = np.arange(1000)
    assert [list(x) for x in GF.bucketed_order(order, lambda g: g, 256, 0, 0)] == \
           [list(order[s:s + 256]) for s in range(0, 1000, 256)]


def test_bucketed_order_is_a_permutation():
    order = np.random.default_rng(0).permutation(5000)
    bs = GF.bucketed_order(order, lambda g: (g * 7919) % 613, 64, 8, 1)
    assert sorted(np.concatenate(bs).tolist()) == list(range(5000))
    assert all(len(b) <= 64 for b in bs)


@needs(TINY)
@pytest.mark.parametrize('dev', DEVS)
def test_gpugames_matches_games_wp(dev):
    st = TrainStates(TINY)
    tr = R.Games('train', 'teacher_logit', swap=True, cache=TINY, states=st)
    g = GF.GpuGames(tr, torch.device(dev))
    games = epoch_order(tr.size, 0, 0)[:64]
    assert (games >= tr.G).any() and (games < tr.G).any()
    for ml in (0, 50):
        a, b = tr.batch(games, ml), g.batch(games, ml)
        same_batch(a, b, ['idx', 'lens', 'x', 'extra', 'y', 'base'])


@needs(TINY)
@pytest.mark.parametrize('dev', DEVS)
def test_gpugames_subset_view(dev):
    sub = np.arange(0, 300, 3)
    va = R.Games('val', 'teacher_logit', cache=TINY, games=sub[sub < 100])
    g = GF.GpuGames(va, torch.device(dev))
    games = np.arange(va.G)[::-1]
    same_batch(va.batch(games), g.batch(games), ['idx', 'lens', 'x', 'extra', 'y', 'base'])


@needs(MINI)
@pytest.mark.parametrize('dev', DEVS)
def test_gpugames_matches_games_lagged(dev):
    st = TrainStates(MINI)
    tr = R.Games('train', 'teacher_logit', swap=True, cache=MINI, states=st, extras='lagged', intents='__none__')
    assert tr.ev is not None
    g = GF.GpuGames(tr, torch.device(dev))
    games = epoch_order(tr.size, 1, 0)[:48]
    a, b = tr.batch(games), g.batch(games)
    same_batch(a, b, ['idx', 'lens', 'extra', 'y', 'base', 'ev', 'dtb'])
    assert torch.allclose(a['x'], b['x'].cpu(), atol=1e-5)  # snail extrapolation: same math, maybe other order


@needs(TINY)
def test_gpugames_refuses_sidecars():
    tr = R.Games('train', 'teacher_logit', swap=True, cache=TINY, states=TrainStates(TINY), extras='lagged')
    if tr.intents is None and tr.rates is None and tr.heat is None:
        pytest.skip('tiny has no sidecars')
    with pytest.raises(ValueError):
        GF.GpuGames(tr, torch.device('cpu'))


def _seq_forward_check(dev, mode, tol):
    st = TrainStates(TINY)
    tr = R.Games('train', 'teacher_logit', swap=True, cache=TINY, states=st)
    torch.manual_seed(0)
    m = R.SeqModel('2b', build_encoder('std', st), hidden=64).to(dev).eval()
    with torch.no_grad():
        for p in m.head.parameters():
            p.normal_(0, 0.05)
    games = epoch_order(tr.size, 0, 0)[:32]
    ref_fast = dict(data=0, mode='orig', amp='none', bucket=0)
    with torch.no_grad():
        ref, _, _ = R.run_model(m, tr.batch(games), torch.device(dev), ref_fast)
        for data in (0, 1):
            src = GF.GpuGames(tr, torch.device(dev)) if data else tr
            got, _, _ = R.run_model(m, src.batch(games), torch.device(dev), dict(ref_fast, data=data, mode=mode))
            assert torch.allclose(ref, got, atol=tol, rtol=tol), (data, float((ref - got).abs().max()))


@needs(TINY)
@pytest.mark.parametrize('dev', DEVS)
@pytest.mark.parametrize('mode', ['packed', 'padded'])
def test_seq_forward_matches(dev, mode):
    # GPUs: cuDNN/MIOpen choose kernels per shape, and NVIDIA cuDNN runs the GRU in TF32 by default
    _seq_forward_check(dev, mode, 1e-5 if dev == 'cpu' else 1e-4)


@pytest.mark.skipif(not (torch.cuda.is_available() and torch.version.cuda), reason='needs an NVIDIA GPU')
@needs(TINY)
@pytest.mark.parametrize('mode', ['packed', 'padded'])
def test_seq_forward_matches_cuda_no_tf32(mode):
    """With TF32 off, the CUDA fast path matches the original path to fp32 precision."""
    old = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    try:
        _seq_forward_check('cuda', mode, 1e-5)
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = old


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')
@needs(TINY)
@pytest.mark.parametrize('amp', ['fp16', 'bf16'])
def test_train_one_amp_runs(amp):
    st = TrainStates(TINY)
    tr = R.Games('train', 'teacher_logit', swap=True, cache=TINY, states=st)
    va = R.Games('val', 'teacher_logit', cache=TINY)
    a = R.parse_args(['--cache', TINY, '--hidden', '32', '--max-epochs', '1', '--fast-data', '1',
                      '--rnn-mode', 'padded', '--amp', amp, '--bucket', '4', '--batch-games', '64'])
    a.aux = '1a'
    model, info = R.train_one('2b', 0, tr, va, build_encoder('std', st), a)
    assert np.isfinite(info['val_logloss']) and info['fast']['amp'] == amp
    assert np.isfinite(R.predict_games(model, va)).all()

"""train_gru_fast.py against train_rnn.py on the real pool cache (needs a GPU and cache_scale/cv_n25000)."""
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import seat_roles  # noqa: E402

CACHE = os.path.join(os.path.dirname(HERE), 'cache_scale', 'cv_n25000')
pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and os.path.isdir(CACHE)), reason='needs GPU + cache')


@pytest.fixture(scope='module')
def data():
    import train_gru_fast as GF
    return GF.GpuGames(CACHE)


def test_batches_cover_every_game_once(data):
    import train_gru_fast as GF
    games = np.arange(2 * data.G)
    bs = GF.batches(data.len_np, games, 45_000, 48, np.random.default_rng(0))
    assert np.array_equal(np.sort(np.concatenate(bs)), games)
    cells = np.array([len(b) * data.len_np[b % data.G].max() for b in bs])
    real = sum(data.len_np[b % data.G].sum() for b in bs)
    assert cells.max() <= 45_000 and real / cells.sum() > 0.9


def test_inputs_targets_and_model_match_train_rnn(data):
    import train_gru_fast as GF
    import train_mlp as M
    import train_rnn as RN
    states = M.TrainStates(CACHE, split='all')
    ref = RN.Games('all', None, swap=True, cache=CACHE, states=states, extras='lagged')
    games = np.r_[np.arange(20), data.G + np.arange(10, 40)]
    r, b = ref.batch(games), data.batch(games)
    m = b['mask'].T  # reference rows are game-major
    flat = lambda v: v.transpose(0, 1)[m].cpu()  # noqa: E731
    assert torch.allclose(flat(b['x']), r['x'], atol=1e-5)
    assert torch.equal(flat(b['e']), r['extra']) and torch.equal(flat(b['y']), r['y'])
    assert torch.equal(flat(b['cls']), r['ev']) and torch.equal(flat(b['dtb']), r['dtb'])
    # train_rnn swaps teams by seat name, which is the same as flipping gold_on_left: role order undoes both
    g = data.gol.cpu().numpy()[games % data.G] ^ (games >= data.G)
    role = torch.as_tensor(seat_roles.ROLE_FROM_PID_SLOT[np.repeat(g, r['lens'])])
    assert torch.equal(flat(b['act']).long(), r['int_next'].long().gather(1, role)) and torch.equal(flat(b['end']), r['int_end'])
    enc = M.Standardize(*(t.cpu().numpy() for t in data.standardizer(np.arange(data.G))))
    torch.manual_seed(0)
    a = RN.SeqModel('2a', enc, 64, 3).cuda()
    f = GF.FastGRU(enc.mu, enc.sd, 64, 3).cuda()
    f.load_state_dict(GF.from_seqmodel_state(a.state_dict()))
    assert all(torch.equal(v, a.state_dict()[k]) for k, v in GF.to_seqmodel_state(f.state_dict()).items())
    with torch.no_grad():
        # float64: packed and padded cuDNN calls round differently in float32 (~1e-4 on these logits)
        za = a.double()(r['x'].cuda().double(), r['extra'].cuda().double(), r['lens'])[0].cpu()
        zf = flat(f.double()(dict(b, x=b['x'].double(), e=b['e'].double()))[0])
    assert torch.allclose(za, zf, atol=1e-10, rtol=0)

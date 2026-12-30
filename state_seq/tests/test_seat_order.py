"""Role order of the player slots: the gold_on_left fill rule, and the swap of role-ordered targets on synthetic games."""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); SS = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(SS)); sys.path.insert(0, SS)
import build_gold_on_left as BG  # noqa: E402
import seat_roles as R  # noqa: E402
import session_memory as SM  # noqa: E402
from build_intents import slot_of  # noqa: E402
from build_session_stats import SEATS  # noqa: E402


def test_nearest_known_game_on_the_cabinet():
    cab = np.array([1, 1, 1, 1, 2, 2, 3]); t = np.array([0., 10, 11, 20, 5, 6, 0])
    known = np.array([1, 0, 0, 1, 0, 1, 0], bool); val = np.array([1, 0, 0, 0, 0, 1, 0], bool)
    v, ok = BG.nearest(cab, t, known, val)
    assert ok.tolist() == [True] * 6 + [False]
    assert v[:6].tolist() == [True, True, False, False, True, True]
    v, ok = BG.nearest(cab, t, known, val, leave_out=True)
    assert ok[[0, 3, 5]].tolist() == [True, True, False] and v[[0, 3]].tolist() == [False, True]


def test_session_stats_in_role_order(tmp_path, monkeypatch):
    stats = np.zeros((2, 10, 1), np.uint8); stats[:, :, 0] = SEATS      # each seat's count is its pid
    np.save(tmp_path / 'stats.npy', stats); np.savez(tmp_path / 'games.npz', game_id=np.array([7, 3]))
    np.savez(tmp_path / 'gold_on_left.npz', game_id=np.array([3, 7]), gold_on_left=np.array([True, False]))
    monkeypatch.setattr(SM, 'SESS', str(tmp_path))

    class D:
        seat_order = 'role'
    got = SM.seat_stats(D)[:, :, 0]
    for row, gol in ((0, False), (1, True)):
        assert got[row].tolist() == [2] + [R.role_pid(0, r, gol) for r in range(4)] + [1] + [R.role_pid(1, r, gol) for r in range(4)]


def test_target_slots_match_the_pid_map():
    """The slot table of train_gru_fast.GpuGames: slot j of a swapped game holds the other team's player of the same role."""
    from train_gru_fast import SLOT_SWAP
    P = R.ROLE_FROM_PID_SLOT; slots = np.stack([P, P[:, SLOT_SWAP]], 1)
    a = torch.arange(10)[None, None]
    for g in (0, 1):
        plain, swapped = (a.gather(2, torch.as_tensor(slots[g, s])[None, None])[0, 0].tolist() for s in (0, 1))
        for team in (0, 1):
            for r in range(4):
                assert plain[5 * team + 1 + r] == slot_of(R.role_pid(team, r, bool(g)))
                assert swapped[5 * team + 1 + r] == slot_of(R.role_pid(1 - team, r, bool(g)))
        assert (swapped[0], swapped[5]) == (5, 0)

"""Seat roles (seat_roles.py).   pytest tests/test_seat_roles.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import preprocess  # noqa: E402
import seat_roles as R  # noqa: E402


def _slot(pid: int) -> int:
    return (5 if pid % 2 else 0) + (0 if pid <= 2 else 1 + (pid - 3) // 2)


def test_known_seats():
    # blue on the left: blue Stripes (4) and gold Checkers (9) are the outside seats on their own hive's side
    assert [R.worker_role(p, False) for p in (4, 6, 8, 10)] == [0, 1, 2, 3]
    assert [R.worker_role(p, False) for p in (9, 7, 5, 3)] == [0, 1, 2, 3]
    assert [R.worker_role(p, True) for p in (10, 8, 6, 4)] == [0, 1, 2, 3]
    assert [R.worker_role(p, True) for p in (3, 5, 7, 9)] == [0, 1, 2, 3]


def test_role_pid_inverts():
    for g in (False, True):
        for p in range(3, 11):
            assert R.role_pid(p % 2, R.worker_role(p, g), g) == p


def test_swap_pid():
    mirror = {1: 2, 2: 1, 4: 9, 9: 4, 6: 7, 7: 6, 8: 5, 5: 8, 10: 3, 3: 10}
    for g in (False, True):
        for p in range(1, 11):
            assert R.swap_pid(p, g, g) == mirror[p]
            assert R.swap_pid(p, g, not g) == preprocess.swap_pid(p)   # the event swap flips gold_on_left


def test_slot_order():
    for g in (0, 1):
        perm = R.ROLE_FROM_PID_SLOT[g]
        assert (perm[perm] == np.arange(10)).all()
        for team in (0, 1):
            for role in range(4):
                assert perm[5 * team + 1 + role] == _slot(R.role_pid(team, role, bool(g)))
        # swapping in role order == mapping each pid to its partner in the same frame
        x = np.arange(10)
        got = x[perm][R.SLOT_SWAP][perm]
        for p in range(1, 11):
            assert got[_slot(p)] == _slot(R.swap_pid(p, bool(g), bool(g)))

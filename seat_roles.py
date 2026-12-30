"""Worker seat roles: which side of the screen a seat stands on, and whether it is an outside seat of its cabinet.

Seats have habits (the seat farthest from the opponent rides the snail, ...), and what sets them is not the seat's name
but two binary facts:

  side    own / opp      the seat is on the own-hive half of its cabinet, or on the half next to the opponent
  place   outside / in   the seat is at the end of the cabinet, or next to the queen

Stripes, Abs, (queen), Skull, Checkers stand left to right on both cabinets, and the team whose hive is on the left of
the screen stands on the left. So Stripes is own/outside for the team on the left and opp/outside for the team on the
right, and gold_on_left (in the mapstart event and the header byte of every encoded game) says which team is which.

  role   name          team on the left   team on the right
  0      own_outside   Stripes            Checkers
  1      own_inside    Abs                Skull
  2      opp_inside    Skull              Abs
  3      opp_outside   Checkers           Stripes

Team swap. In role order the swap is "same role, other team", whatever gold_on_left is. In pids it depends on whether
the swapped game keeps gold_on_left (mirror the seats: 4 <-> 9, 6 <-> 7, 8 <-> 5, 10 <-> 3) or flips it, as
preprocess.swap_event_stream does (keep the seat names: 4 <-> 3, 6 <-> 5, 8 <-> 7, 10 <-> 9).

Slots are the 10-player order of state_seq: 0 blue queen, 1-4 blue workers, 5 gold queen, 6-9 gold workers. "pid" slots
have the workers by worker index (pid - 3) // 2, "role" slots by role. Evidence: state_seq/SEAT_ROLES.md.
"""
import numpy as np
import numpy.typing as npt

ROLES = ('own_outside', 'own_inside', 'opp_inside', 'opp_outside')
IS_OPP_SIDE = np.array([0, 0, 1, 1], np.int8)   # by role
IS_OUTSIDE = np.array([1, 0, 0, 1], np.int8)    # by role


def worker_role(pid: int, gold_on_left: bool) -> int:
    """Role (index into ROLES) of a worker pid (3-10)."""
    if not 3 <= pid <= 10:
        raise ValueError(f'pid {pid} is not a worker')
    widx = (pid - 3) // 2
    team_on_left = (pid % 2 == 1) == bool(gold_on_left)
    return widx if team_on_left else 3 - widx


def role_pid(team: int, role: int, gold_on_left: bool) -> int:
    """The pid of a team's (0 blue, 1 gold) worker with this role: the inverse of worker_role."""
    team_on_left = (team == 1) == bool(gold_on_left)
    widx = role if team_on_left else 3 - role
    return 3 + 2 * widx + (1 - team)


def swap_pid(pid: int, gold_on_left: bool, swapped_gold_on_left: bool) -> int:
    """The pid that plays pid's part after a team swap, given gold_on_left before and after."""
    if pid <= 2:
        return 3 - pid
    return role_pid(1 - pid % 2, worker_role(pid, gold_on_left), swapped_gold_on_left)


# ROLE_FROM_PID_SLOT[gold_on_left][s]: the pid slot that holds role slot s, so role_ordered = pid_ordered[..., ROLE_FROM_PID_SLOT[g]].
# Each row is its own inverse.
ROLE_FROM_PID_SLOT: npt.NDArray[np.int64] = np.array([[0, 1, 2, 3, 4, 5, 9, 8, 7, 6],     # blue on the left
                                                      [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]])    # gold on the left
SLOT_SWAP: npt.NDArray[np.int64] = np.r_[5:10, 0:5]   # team swap of role-ordered slots

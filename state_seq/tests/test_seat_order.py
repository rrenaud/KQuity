"""The session table on a synthetic events file: gold_on_left from the gamestart event, and seats in role order."""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__)); SS = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(SS)); sys.path.insert(0, SS)
import build_session_stats as BS  # noqa: E402
import seat_roles as R  # noqa: E402
import session_memory as SM  # noqa: E402


def test_one_file_reads_the_flag_and_orders_seats_by_role(tmp_path):
    rows = ['id,timestamp,event_type,values,game_id']; i = 0
    for game, gol in ((3, True), (7, False)):
        ev = [('gamestart', f'map_day,{gol},0,False')] + [('carryFood', str(p)) for p in range(3, 11) for _ in range(p)]
        for kind, v in ev:
            i += 1; rows.append(f'{i},2026-01-01 00:00:00+00,{kind},"{{{v}}}",{game}')
    f = tmp_path / 'gameevents_000.csv'; f.write_text('\n'.join(rows))
    gid, gol, n = BS.one_file(f)
    assert gid.tolist() == [3, 7] and gol.tolist() == [True, False]
    for k in range(2):      # each worker picked up as many berries as its pid
        want = [0] + [R.role_pid(0, r, gol[k]) for r in range(4)] + [0] + [R.role_pid(1, r, gol[k]) for r in range(4)]
        assert n[k, :, BS.S['pickup']].tolist() == want


def test_an_old_session_table_is_refused(tmp_path, monkeypatch):
    import numpy as np
    np.savez(tmp_path / 'games.npz', game_id=np.array([7, 3]))
    monkeypatch.setattr(SM, 'SESS', str(tmp_path))
    with pytest.raises(SystemExit, match='build_session_stats'):
        SM.game_table()

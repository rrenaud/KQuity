"""Tests for the per-player intent targets (state_seq/build_intents.py).

    pytest state_seq/tests/test_intents.py
"""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(HERE)
REPO = os.path.dirname(SS)
sys.path.insert(0, REPO); sys.path.insert(0, SS)

import build_intents as BI  # noqa: E402
import event_codec as EC  # noqa: E402
import packed_games  # noqa: E402

CACHE = os.path.join(SS, 'cache_scale', 'n2000')
HAVE = os.path.isdir(os.path.join(CACHE, 'val', 'intents'))


def test_slots():
    assert [BI.slot_of(p) for p in range(1, 11)] == [5, 0, 6, 1, 7, 2, 8, 3, 9, 4]
    # the swap partner of pid p is the same role on the other team
    for p in range(1, 11):
        q = p + 1 if p % 2 else p - 1
        assert BI.SLOT_SWAP[BI.slot_of(p)] == BI.slot_of(q)
    assert (BI.SLOT_SWAP[BI.SLOT_SWAP] == np.arange(10)).all()


def test_gates_team_relative():
    info = json.load(open(os.path.join(REPO, 'map_structure_info.json')))['map_day']['maiden_info']
    # maiden indices are in the gold-on-left frame: idx 0 = speed gate on gold's half, 1 = on blue's half
    assert BI.ACTIONS[BI.gate_action(0, info, 1)] == 'speed_own'
    assert BI.ACTIONS[BI.gate_action(0, info, 0)] == 'speed_opp'
    assert BI.ACTIONS[BI.gate_action(1, info, 0)] == 'speed_own'
    assert BI.ACTIONS[BI.gate_action(3, info, 0)] == 'war_mid'
    assert BI.gate_action(2, info, 0) != BI.gate_action(2, info, 1)


def test_end_swap():
    assert (BI.END_SWAP[BI.END_SWAP] == np.arange(BI.N_END)).all()
    for i, k in enumerate(BI.END_NAMES):
        t, c = k.split('_')
        assert BI.END_NAMES[BI.END_SWAP[i]] == {'blue': 'gold', 'gold': 'blue'}[t] + '_' + c


def _games(n=5):
    from build_data import QF, data_path
    out = []
    for g, e in packed_games.read_packed_games(data_path(QF)):
        out.append(e)
        if len(out) == n:
            return out


def test_next_matches_brute_force():
    info = {k: v['maiden_info'] for k, v in json.load(open(os.path.join(REPO, 'map_structure_info.json'))).items()}
    for enc in _games():
        r = BI.walk_intents(enc, info)
        if r is None:
            continue
        ts, nxt, win, end = r
        assert 0 <= end < BI.N_END
        map_idx, _, _ = EC.game_version.unpack_header(enc[0])
        mi = info[EC.MAP_NAMES[map_idx]]
        acts, prev, pts = [], 0.0, []
        for rel_ts, op, payload, gs in EC.walk_game_events(enc):
            if rel_ts > 5.0:
                acts.append(BI.actions_of(op, payload, gs, mi)); pts.append(prev)
            prev = rel_ts
        n = len(acts)
        for t in range(0, n, 7):
            for s in range(10):
                fut = [a for u in range(t, n) for (ss, a) in acts[u] if ss == s]
                assert nxt[t, s] == (fut[0] if fut else 0)
                bits = 0
                for u in range(t, n):
                    if ts[u] <= pts[t] + BI.WINDOW + 1e-9:
                        bits |= sum(1 << a for ss, a in acts[u] if ss == s)
                assert win[t, s] == bits


@pytest.mark.skipif(not HAVE, reason='run build_intents.py --cache state_seq/cache_scale/n2000')
def test_sidecar_shapes():
    for split in ('train', 'val'):
        nxt = np.load(os.path.join(CACHE, split, 'intents', 'int_next.npy'))
        off = np.load(os.path.join(CACHE, split, 'game_offsets.npy'))
        assert nxt.shape == (off[-1], 10) and nxt.max() < BI.K
        # the last row of every game: its event is the victory, so nobody acts after -> 'none' unless that
        # player acts in the final event itself
        assert (nxt[off[1:] - 1] == 0).mean() > 0.9


def test_queen_tags():
    info = json.load(open(os.path.join(REPO, 'map_structure_info.json')))['map_day']['maiden_info']
    # bless payload = (midx << 1) | is_blue; maiden 1 is the speed gate on blue's half (gold-on-left frame)
    assert BI.actions_of(EC.OP_BLESS_MAIDEN, (1 << 1) | 1, None, info) == [(0, BI.A['tag_speed_own'])]
    assert BI.actions_of(EC.OP_BLESS_MAIDEN, (1 << 1) | 0, None, info) == [(5, BI.A['tag_speed_opp'])]
    assert BI.actions_of(EC.OP_BLESS_MAIDEN, (3 << 1) | 0, None, info) == [(5, BI.A['tag_war_mid'])]

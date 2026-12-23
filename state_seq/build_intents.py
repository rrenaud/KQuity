#!/usr/bin/env python3
"""Per-player intent targets: what each of the 10 players does next, ignoring order across players and timing.

Next-event prediction (build_events.py) asks which of ~170 events per game comes next and when. Much of that is
noise: when two workers both head for berries, which one picks up first is close to a coin flip. These targets
collapse the event stream to one short-term goal per player instead:

  int_next  int8  (n, 10)  the player's next action from row t on (event t included), whenever it comes:
                           no clock, and other players' events don't matter.
  int_end   int8  (n,)     how the game ends: winner (0 blue, 1 gold) * 3 + condition (0 military, 1 economic,
                           2 snail), the same for every row of a game. Not a player action, so it is a separate
                           head (aux kind intent_end = int_next + this); swap: END_SWAP.
  int_win   uint32 (n, 10)  bitmask of the player's actions in a short window: events t, t+1, ... with
                           ts <= ts_{t-1} + WINDOW (anchored at the previous event, which the inputs may know).

Row t of a cache split is the state just before event t (see build_events.py), so event t is the first future
event. Targets are written to <cache>/<split>/intents/ and aligned with the cache exactly like the event
sidecars (same walk, same rel_ts > 5 filter, same timestamp check).

Players are in slot order: 0 blue queen, 1-4 blue workers, 5 gold queen, 6-9 gold workers (worker slot = the
features' worker index, (pid - 3) // 2). Under symmetry.swap_teams the slots roll by 5 and actions are unchanged.

Actions (ACTIONS). Gates are team-relative, because the features are: "own" is the side of the player's own hive.
  none         no further action before the game ends (int_next only)
  pickup       carry_food
  deposit      berry into own hive
  kick_own / kick_opp   berry kicked into the kicker's own / the opponent's hive
  speed_own / speed_opp           speed gate on own / opponent's half
  war_own / war_mid / war_opp     warrior gate on own half / centre / opponent's half
  snail_on     gets on the snail
  snail_eat    eats a player as the rider
  kill_queen / kill_soldier / kill_worker
  die          killed (in combat or eaten)
  tag_*        a queen tags (blesses) a gate: speed own / opp, warrior own / mid / opp. The bless payload has no
               player, but only queens tag gates, so the colour names the queen.

usage: python state_seq/build_intents.py --cache state_seq/cache_scale/n25000 [--splits train,val,tourn_old]
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO); sys.path.insert(0, HERE)
import packed_games  # noqa: E402
import event_codec as EC  # noqa: E402
from build_data import data_path, load_split  # noqa: E402
from build_events import SOURCES, TS_TOL  # noqa: E402

ACTIONS = ('none', 'pickup', 'deposit', 'kick_own', 'kick_opp', 'speed_own', 'speed_opp', 'war_own', 'war_mid',
           'war_opp', 'snail_on', 'snail_eat', 'kill_queen', 'kill_soldier', 'kill_worker', 'die',
           'tag_speed_own', 'tag_speed_opp', 'tag_war_own', 'tag_war_mid', 'tag_war_opp')
A = {k: i for i, k in enumerate(ACTIONS)}
K = len(ACTIONS)
N_PLAYERS = 10
WINDOW = 4.0
INT_ARRAYS = ('int_next', 'int_win', 'int_end')
END_NAMES = tuple(f'{t}_{c}' for t in ('blue', 'gold') for c in ('military', 'economic', 'snail'))
N_END = len(END_NAMES)
END_SWAP = np.array([3, 4, 5, 0, 1, 2])  # winner flips, condition stays
SLOT_SWAP = np.r_[5:10, 0:5]  # slot j of the swapped state = slot SLOT_SWAP[j] of the original
SLOT_NAMES = tuple(f'{t}_{r}' for t in ('blue', 'gold') for r in ('queen', 'w1', 'w2', 'w3', 'w4'))
CENTRE_X = 960


def slot_of(pid):
    """pid 1..10 -> slot (team 0 blue = even pid)."""
    team = pid % 2
    role = 0 if pid <= 2 else 1 + (pid - 3) // 2
    return (0 if team == 0 else 5) + role


def gate_action(midx, maiden_info, team, prefix=''):
    """Team-relative gate class. The codec's maiden index is in the gold-on-left frame: for gold_on_left=False
    games it mirrors the screen x before the lookup (fast_materialize._build_map_lookups), so in maiden_info
    coordinates gold's hive is always on the left, whatever the game's gold_on_left."""
    mtype, x, _ = maiden_info[midx]
    if x == CENTRE_X:
        side = 'mid'
    else:
        own_left = team == 1
        side = 'own' if (x < CENTRE_X) == own_left else 'opp'
    return A[prefix + ('speed_' if mtype == 'maiden_speed' else 'war_') + side]


def actions_of(op, payload, gs, maiden_info):
    """[(slot, action)] for one event, from the state BEFORE its mutation."""
    if op == EC.OP_CARRY_FOOD:
        return [(slot_of(payload & 0xF), A['pickup'])]
    if op == EC.OP_BERRY_DEPOSIT:
        return [(slot_of(payload & 0xF), A['deposit'])]
    if op == EC.OP_BERRY_KICK_IN:
        pid = (payload >> 1) & 0xF
        return [(slot_of(pid), A['kick_own'] if payload & 1 else A['kick_opp'])]
    if op == EC.OP_USE_MAIDEN:
        midx, pid = payload >> 4, payload & 0xF
        return [(slot_of(pid), gate_action(midx, maiden_info, pid % 2))]
    if op == EC.OP_BLESS_MAIDEN:
        # the payload has no player, but only queens tag gates: the colour names the queen (blue 1 -> team 0)
        team = 0 if payload & 1 else 1
        return [(0 if team == 0 else 5, gate_action(payload >> 1, maiden_info, team, 'tag_'))]
    if op == EC.OP_GET_ON_SNAIL:
        return [(slot_of(payload & 0xF), A['snail_on'])]
    if op == EC.OP_SNAIL_EAT:
        return [(slot_of((payload >> 4) & 0xF), A['snail_eat']), (slot_of(payload & 0xF), A['die'])]
    if op == EC.OP_PLAYER_KILL:
        killer, killed = payload >> 4, payload & 0xF
        if killed <= 2:
            k = 'kill_queen'
        else:
            k = 'kill_soldier' if gs.teams[killed % 2].workers[(killed - 3) // 2].has_wings else 'kill_worker'
        return [(slot_of(killer), A[k]), (slot_of(killed), A['die'])]
    return []


def walk_intents(encoded, info_by_map):
    """(ts of kept rows, int_next, int_win) or None (no victory / decode failure, as in build_events)."""
    map_idx, _, _ = EC.game_version.unpack_header(encoded[0])
    maiden_info = info_by_map[EC.MAP_NAMES[map_idx]]
    ts, acts, prev_ts_l = [], [], []
    prev_ts, victory, end = 0.0, False, None
    try:
        for rel_ts, op, payload, gs in EC.walk_game_events(encoded):
            if rel_ts > 5.0:
                ts.append(rel_ts); prev_ts_l.append(prev_ts)
                acts.append(actions_of(op, payload, gs, maiden_info))
            if op == EC.OP_VICTORY and end is None:
                end = (payload >> 2) * 3 + (payload & 0x3)  # winner team (0 blue, 1 gold) x condition
            victory |= op == EC.OP_VICTORY
            prev_ts = rel_ts
    except Exception:
        return None
    if not victory:
        return None
    n = len(ts)
    nxt = np.zeros((n, N_PLAYERS), np.int8)
    cur = np.zeros(N_PLAYERS, np.int8)  # A['none'] = 0
    for t in range(n - 1, -1, -1):
        for s, a in acts[t]:
            cur[s] = a
        nxt[t] = cur
    win = np.zeros((n, N_PLAYERS), np.uint32)
    tsa = np.asarray(ts)
    j = 0
    for t in range(n):  # events u >= t with ts_u <= prev_ts_t + WINDOW (prev_ts is nondecreasing in t)
        j = max(j, t)
        while j < n and tsa[j] <= prev_ts_l[t] + WINDOW + 1e-9:
            j += 1
        for u in range(t, j):
            for s, a in acts[u]:
                win[t, s] |= 1 << a
    return np.asarray(ts), nxt, win, end


def _chunk(args):
    path, wanted = args
    wanted = set(int(x) for x in wanted)
    info = {k: v['maiden_info'] for k, v in json.load(open(os.path.join(REPO, 'map_structure_info.json'))).items()}
    return {g: walk_intents(e, info) for g, e in packed_games.read_packed_games(path) if g in wanted}


def build_split(cache, name, workers):
    d = load_split(name, ['game_offsets', 'game_ids', 'timestamps'], out=cache)
    off = np.asarray(d['game_offsets']); gids = np.asarray(d['game_ids'])[off[:-1]]
    ts_cache = np.asarray(d['timestamps'], np.float64)
    path = data_path(SOURCES[name])
    chunks = np.array_split(gids, max(1, min(len(gids) // 500, 4 * workers)))
    walked = {}
    with Pool(workers) as pool:
        for r in pool.imap_unordered(_chunk, [(path, c) for c in chunks if len(c)]):
            walked.update(r)
    n = int(off[-1])
    out = {'int_next': np.zeros((n, N_PLAYERS), np.int8), 'int_win': np.zeros((n, N_PLAYERS), np.uint32),
           'int_end': np.zeros(n, np.int8)}
    bad = []
    for i, g in enumerate(gids):
        r = walked.get(int(g))
        s, e = off[i], off[i + 1]
        if r is None or len(r[0]) != e - s or np.abs(r[0] - ts_cache[s:e]).max() > TS_TOL:
            bad.append(int(g)); continue
        out['int_next'][s:e] = r[1]; out['int_win'][s:e] = r[2]; out['int_end'][s:e] = r[3]
    return out, bad


def summarize(arrs):
    nxt, win = arrs['int_next'], arrs['int_win']
    roles = {'queen': [0, 5], 'worker': [1, 2, 3, 4, 6, 7, 8, 9]}
    out = {}
    for r, sl in roles.items():
        f = np.bincount(nxt[:, sl].ravel(), minlength=K) / nxt[:, sl].size
        w = np.array([((win[:, sl] >> a) & 1).mean() for a in range(K)])
        out[r] = {'next': {ACTIONS[a]: round(float(f[a]), 5) for a in range(K)},
                  'window': {ACTIONS[a]: round(float(w[a]), 5) for a in range(K)}}
    out['end'] = {k: round(float(f), 5) for k, f in zip(END_NAMES, np.bincount(arrs['int_end'], minlength=N_END) / len(arrs['int_end']))}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', required=True)
    ap.add_argument('--splits', default='train,val,tourn_old')
    ap.add_argument('--workers', type=int, default=min(os.cpu_count() or 1, 16))
    a = ap.parse_args(argv)
    meta_path = os.path.join(a.cache, 'intents_meta.json')
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {'splits': {}}
    meta.update(actions=ACTIONS, window=WINDOW, slots=SLOT_NAMES)
    for name in a.splits.split(','):
        t0 = time.time()
        arrs, bad = build_split(a.cache, name, a.workers)
        info = dict(states=len(arrs['int_next']), bad_games=len(bad), bad_examples=bad[:5],
                    seconds=round(time.time() - t0, 1))
        outd = os.path.join(a.cache, name, 'intents')
        if bad:
            info['aligned'] = False
            print(f'{name}: {len(bad)} games disagree with the cache; no sidecar', flush=True)
        else:
            info['aligned'] = True
            os.makedirs(outd, exist_ok=True)
            for k, v in arrs.items():
                np.save(os.path.join(outd, k + '.npy'), v)
            info['freq'] = summarize(arrs)
            print(f'{name}: {info["states"]} states, {info["seconds"]} s', flush=True)
            print('  end    ', info['freq']['end'])
            for r, f in ((r, f) for r, f in info['freq'].items() if r != 'end'):
                print(f'  {r:<7} next  ' + ' '.join(f'{k}={v:.3f}' for k, v in f['next'].items() if v >= 0.001))
                print(f'  {r:<7} win   ' + ' '.join(f'{k}={v:.3f}' for k, v in f['window'].items() if v >= 0.001))
        meta['splits'][name] = info
        json.dump(meta, open(meta_path, 'w'), indent=1)


if __name__ == '__main__':
    main()

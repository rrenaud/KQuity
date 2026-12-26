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
  tag_*        a queen tags a gate: speed own / opp, warrior own / mid / opp. The tag event (blessMaiden) payload has no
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
# Opt-in finer kills (speed_kills=True, sidecar intents_sk/): a kill of a warrior or worker that has speed gets its own
# class, appended so the first 21 indices keep their meaning. Mapping 21 -> kill_soldier, 22 -> kill_worker recovers
# the plain targets exactly.
ACTIONS_SK = ACTIONS + ('kill_speed_soldier', 'kill_speed_worker')
A_SK = {k: i for i, k in enumerate(ACTIONS_SK)}
SK_PARENT = {A_SK['kill_speed_soldier']: A['kill_soldier'], A_SK['kill_speed_worker']: A['kill_worker']}
# Opt-in deaths by killer as well (death_types=True, sidecar intents_skd/): 'die' (index 15) becomes die_by_soldier
# (a warrior without speed), and the other killers are appended. Queens are never eaten, so die_by_snail is workers only.
ACTIONS_SKD = tuple('die_by_soldier' if x == 'die' else x for x in ACTIONS_SK) + (
    'die_by_queen', 'die_by_speed_soldier', 'die_by_snail')
A_SKD = {k: i for i, k in enumerate(ACTIONS_SKD)}
SKD_PARENT = {**SK_PARENT, **{A_SKD[k]: A['die'] for k in ('die_by_queen', 'die_by_speed_soldier', 'die_by_snail')}}
# Opt-in bump assists as well (assists=..., sidecar intents_skdb/, build_bump_assists.py): 'bump_assist' for the
# opponent who bumped (glance) the victim within 1 s before a kill or snail eat and is not the killer, at the kill's
# row. A new action, not a split: its parent is None (the GRU's intent head starts it at a small fixed prior).
ACTIONS_SKDB = ACTIONS_SKD + ('bump_assist',)
A_SKDB = {k: i for i, k in enumerate(ACTIONS_SKDB)}
SKDB_PARENT = {**SKD_PARENT, A_SKDB['bump_assist']: None}
# target set (sidecar directory) -> (actions, {new class: the 21-action class it splits, or None for a new action})
# And snail repels (glances=..., sidecar intents_skdbr/): 'snail_repel' for an opposing drone (worker without wings)
# who bumps (glance) the snail rider within REPEL_WINDOW of the rider getting on, at the first row at or after the
# glance. Also a new action.
ACTIONS_SKDBR = ACTIONS_SKDB + ('snail_repel',)
A_SKDBR = {k: i for i, k in enumerate(ACTIONS_SKDBR)}
SKDBR_PARENT = {**SKDB_PARENT, A_SKDBR['snail_repel']: None}
REPEL_WINDOW = 100   # centiseconds
# Or snail resists instead (glance_mode='resist', sidecar intents_skdbs/): 'snail_resist' for a snail rider who bumps
# (glance) an opposing queen or warrior while riding or within RESIST_AFTER of getting off, and is not killed within
# RESIST_SURVIVE after it.
ACTIONS_SKDBS = ACTIONS_SKDB + ('snail_resist',)
A_SKDBS = {k: i for i, k in enumerate(ACTIONS_SKDBS)}
SKDBS_PARENT = {**SKDB_PARENT, A_SKDBS['snail_resist']: None}
RESIST_SURVIVE = 100   # centiseconds
RESIST_AFTER = 100     # centiseconds
# And gate delays (gate_delays=..., sidecar intents_skdbg/): 'gate_delay' for a drone who bumps an opposing player out
# of a gate they had started to use (build_bump_assists.py), at the first row at or after the bump.
ACTIONS_SKDBG = ACTIONS_SKDBS + ('gate_delay',)
A_SKDBG = {k: i for i, k in enumerate(ACTIONS_SKDBG)}
SKDBG_PARENT = {**SKDBS_PARENT, A_SKDBG['gate_delay']: None}
ACTION_SETS = {'intents': (ACTIONS, {}), 'intents_sk': (ACTIONS_SK, SK_PARENT), 'intents_skd': (ACTIONS_SKD, SKD_PARENT),
               'intents_skdb': (ACTIONS_SKDB, SKDB_PARENT), 'intents_skdbr': (ACTIONS_SKDBR, SKDBR_PARENT),
               'intents_skdbs': (ACTIONS_SKDBS, SKDBS_PARENT), 'intents_skdbg': (ACTIONS_SKDBG, SKDBG_PARENT)}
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


def actions_of(op, payload, gs, maiden_info, speed_kills=False, death_types=False):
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
        return [(slot_of((payload >> 4) & 0xF), A['snail_eat']),
                (slot_of(payload & 0xF), A_SKD['die_by_snail'] if death_types else A['die'])]
    if op == EC.OP_PLAYER_KILL:
        killer, killed = payload >> 4, payload & 0xF
        die = A['die']
        if death_types:  # by the killer's form; a killer worker without wings would also count as a soldier
            if killer <= 2:
                die = A_SKD['die_by_queen']
            else:
                kw = gs.teams[killer % 2].workers[(killer - 3) // 2]
                die = A_SKD['die_by_speed_soldier'] if kw.has_speed else A_SKD['die_by_soldier']
        if killed <= 2:
            k = A['kill_queen']
        else:
            w = gs.teams[killed % 2].workers[(killed - 3) // 2]
            k = A['kill_soldier'] if w.has_wings else A['kill_worker']
            if speed_kills and w.has_speed:
                k = A_SK['kill_speed_soldier' if w.has_wings else 'kill_speed_worker']
        return [(slot_of(killer), k), (slot_of(killed), die)]
    return []


def walk_intents(encoded, info_by_map, speed_kills=False, death_types=False, assists=None, matched=None, glances=None,
                 repels=None, glance_mode='repel', gate_delays=None, delays=None):
    """(ts of kept rows, int_next, int_win) or None (no victory / decode failure, as in build_events).
    assists: {(cs, op, killer, victim): assister pid} for this game (build_bump_assists.py); a kill or eat within
    2 cs of a key adds 'bump_assist' for the assister. matched: a set that collects the keys used.
    glances: [(cs, a, b)] sorted (build_bump_assists.py); adds 'snail_repel' (see SKDBR) at the first event at or
    after each qualifying glance. repels: a list that collects (cs, drone pid, rider pid) of those credited.
    glance_mode 'resist': 'snail_resist' (see SKDBS) instead; repels then collects (cs, rider pid, opponent pid).
    gate_delays: [(cs, bumper, victim)] sorted; adds 'gate_delay' for the bumper if a drone. delays collects those."""
    gi, rider, on_cs, last_rider, off_cs, di = 0, None, 0, None, -10 ** 9, 0
    resists, deaths = [], {}     # resist: (row, slot, glance cs, rider pid); deaths: pid -> death cs list
    map_idx, _, _ = EC.game_version.unpack_header(encoded[0])
    maiden_info = info_by_map[EC.MAP_NAMES[map_idx]]
    ts, acts, prev_ts_l = [], [], []
    prev_ts, victory, end = 0.0, False, None
    try:
        for rel_ts, op, payload, gs in EC.walk_game_events(encoded):
            rep = []
            cs = int(round(rel_ts * 100))
            while gate_delays is not None and di < len(gate_delays) and gate_delays[di][0] <= cs:
                gc, bu, vi = gate_delays[di]; di += 1
                if bu > 2 and not gs.teams[bu % 2].workers[(bu - 3) // 2].has_wings:
                    rep.append((slot_of(bu), A_SKDBG['gate_delay']))
                    if delays is not None:
                        delays.append((gc, bu, vi))
            if glances is not None:
                if op == EC.OP_GET_ON_SNAIL:          # a glance at the same centisecond as the mount comes after it
                    rider, on_cs = payload & 0xF, cs
                while gi < len(glances) and glances[gi][0] <= cs:
                    gc, a_, b_ = glances[gi]; gi += 1
                    if glance_mode == 'resist':
                        for rp in {rider, last_rider if gc - off_cs <= RESIST_AFTER else None} - {None}:
                            if rp not in (a_, b_) or (rp == rider and gc < on_cs):
                                continue
                            o = b_ if a_ == rp else a_
                            if o % 2 != rp % 2 and (o <= 2 or gs.teams[o % 2].workers[(o - 3) // 2].has_wings):
                                resists.append((len(ts) if rel_ts > 5.0 else -1, slot_of(rp), gc, rp, o))
                        continue
                    if rider is None or rider not in (a_, b_) or gc - on_cs > REPEL_WINDOW or gc < on_cs:
                        continue
                    o = b_ if a_ == rider else a_
                    if o % 2 != rider % 2 and o > 2 and not gs.teams[o % 2].workers[(o - 3) // 2].has_wings:
                        rep.append((slot_of(o), A_SKDBR['snail_repel']))
                        if repels is not None:
                            repels.append((gc, o, rider))
                if op == EC.OP_PLAYER_KILL:
                    deaths.setdefault(payload & 0xF, []).append(cs)
                if op in (EC.OP_GET_OFF_SNAIL, EC.OP_SNAIL_ESCAPE) or (op == EC.OP_PLAYER_KILL and (payload & 0xF) == rider):
                    if rider is not None and op != EC.OP_PLAYER_KILL:
                        last_rider, off_cs = rider, cs
                    rider = None
                elif op == EC.OP_SNAIL_EAT and ((payload >> 4) & 0xF) != rider:
                    rider, on_cs = (payload >> 4) & 0xF, cs
            if rel_ts > 5.0:
                ts.append(rel_ts); prev_ts_l.append(prev_ts)
                acts.append(rep + actions_of(op, payload, gs, maiden_info, speed_kills, death_types))
                if assists and op in (EC.OP_PLAYER_KILL, EC.OP_SNAIL_EAT):
                    kv = ((payload >> 4) & 0xF, payload & 0xF)   # eat: (snail_x << 8) | (rider << 4) | eaten
                    cs = int(round(rel_ts * 100))
                    for c in (cs, cs - 1, cs + 1, cs - 2, cs + 2):
                        key = (c, op) + kv
                        if key in assists:
                            acts[-1].append((slot_of(assists[key]), A_SKDB['bump_assist']))
                            if matched is not None:
                                matched.add(key)
                            break
            if op == EC.OP_VICTORY and end is None:
                end = (payload >> 2) * 3 + (payload & 0x3)  # winner team (0 blue, 1 gold) x condition
            victory |= op == EC.OP_VICTORY
            prev_ts = rel_ts
    except Exception:
        return None
    if not victory:
        return None
    for row, s, gc, rp, o in resists:   # the rider must survive the bump
        if row < 0 or any(gc <= d <= gc + RESIST_SURVIVE for d in deaths.get(rp, ())):
            continue
        acts[row].insert(0, (s, A_SKDBS['snail_resist']))
        if repels is not None:
            repels.append((gc, rp, o))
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

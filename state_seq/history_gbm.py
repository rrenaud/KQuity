#!/usr/bin/env python3
"""Is there win-probability information in the game's history that the state features miss?

Base inputs: the preferred CatBoost-54 features (fixed berries_avail + the two berry-difficulty counts,
<cache>/<split>/features54.npy from build_features54.py). Boosted-tree arms, all with the CatBoost-54
recipe (depth 7, lr 0.05, keep 10% of train states, symmetry augmentation; --booster lgbm: 255 leaves,
lr 0.1) on the same states of the 200K cache, early-stopped on 5% of train games held out of the fit:
  L0  the 54 state features (the CatBoost-54 recipe refit on this train split)
  L1  + clock: ts_{t-1}, log dt_{t-1}, events so far
  L2  + event history: per team, counts so far and in the last 30 s of kills (queen / soldier / worker),
      deposits, kick-ins, pickups, gates taken, gate uses (speed / warrior), snail mounts / eats / escapes,
      and seconds since the team's last queen kill, soldier kill and deposit
  K   L1 + combat momentum: per team, kills (queen / soldier / worker, by the killing team) in the last
      2 / 5 / 10 s, seconds since each kill type, gates taken and warrior-gate uses in the last 5 s
      (no berry features)
  L3K L3 + the combat group
  L3  + lagged state: queen lives, berries, warriors, berry-difficulty counts, gates, snail position and
      berries available, 15 s and 30 s before ts_{t-1}
Row t is the state before event t, so history uses events 0..t-1 only (never event t or ts_t).

Diagnostic (--residual): regress the 2b GRU's correction (2b logit - teacher logit) on val from
L3's features (half the val games fit, half test): which features explain what the GRU learned.

Events come from the build_events.py sidecars; tourn2026 (no aligned sidecar) is walked directly and its 28
misaligned games get NaN history (LightGBM treats it as missing).

References in the report: the cache's LightGBM-52 teacher, the shipped CatBoost-54 (models/catboost_berryfix; it
was trained on the top 200K quality-filtered games, so val is probably in its training set: compare on the
tournaments) and the 2b GRU.

usage: python state_seq/history_gbm.py [--cache state_seq/cache_scale/n200000] [--arms L0,L1,L2,L3] [--residual]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, REPO)
import build_events as BE  # noqa: E402
from build_data import data_path, load_split  # noqa: E402
from symmetry import swap_teams  # noqa: E402

EC = BE.EC
WIN = 30.0
# (name, op, sub or None)
EV_KINDS = [('kill_queen', EC.OP_PLAYER_KILL, 0), ('kill_soldier', EC.OP_PLAYER_KILL, 1),
            ('kill_worker', EC.OP_PLAYER_KILL, 2), ('deposit', EC.OP_BERRY_DEPOSIT, None),
            ('kick_own', EC.OP_BERRY_KICK_IN, 0), ('kick_opp', EC.OP_BERRY_KICK_IN, 1),
            ('pickup', EC.OP_CARRY_FOOD, None), ('gate_take', EC.OP_BLESS_MAIDEN, None),
            ('gate_use_speed', EC.OP_USE_MAIDEN, 0), ('gate_use_warrior', EC.OP_USE_MAIDEN, 1),
            ('snail_on', EC.OP_GET_ON_SNAIL, None), ('snail_eat', EC.OP_SNAIL_EAT, None),
            ('snail_escape', EC.OP_SNAIL_ESCAPE, None)]
SINCE = ['kill_queen', 'kill_soldier', 'deposit']
# lagged state: (name, column(s) blue, gold) team-paired, plus signed / neutral scalars
LAG_PAIRS = [('eggs', 0, 20), ('food', 1, 21), ('vanilla_w', 2, 22), ('speed_w', 3, 23), ('berry_diff', 52, 53)]
LAG_SIGNED = [('gates', [40, 41, 42, 43, 44]), ('snail_pos', [49])]  # sum of maiden states; snail: sign flips
LAG_NEUTRAL = [('berries_avail', 51)]
LAGS = (15.0, 30.0)
# combat momentum: short windows of kills (by the killing team) and warrior-gate activity
SHORT_WINS = (2.0, 5.0, 10.0)
SHORT_KINDS = ['kill_queen', 'kill_soldier', 'kill_worker']
SHORT_GATE = ['gate_take', 'gate_use_warrior']
SHORT_GATE_WIN = 5.0


VICTIM_WEIGHT = {3: 2.0, 2: 1.0, 4: 1.0}  # upgrades lost = has_speed + has_wings: speed warrior 2, warrior 1, speed drone 1
EMA_HALF_LIVES = (5.0, 15.0, 45.0, 90.0)


def _victim_chunk(args):
    """Per kept event (rel_ts > 5): victim code (0 not a kill, 1 queen, 2 warrior, 3 speed warrior,
    4 speed worker, 5 worker), from the state before the kill."""
    import packed_games
    path, wanted = args
    wanted = set(int(x) for x in wanted)
    out = {}
    for g, enc in packed_games.read_packed_games(path):
        if g not in wanted:
            continue
        codes, tss = [], []
        try:
            for rel_ts, opc, payload, gs in EC.walk_game_events(enc):
                if rel_ts <= 5.0:
                    continue
                c = 0
                if opc == EC.OP_PLAYER_KILL:
                    killed = payload & 0xF
                    if killed <= 2:
                        c = 1
                    else:
                        w = gs.teams[killed % 2].workers[(killed - 3) // 2]
                        c = (3 if w.has_speed else 2) if w.has_wings else (4 if w.has_speed else 5)
                codes.append(c); tss.append(rel_ts)
        except Exception:
            continue
        out[g] = (np.asarray(codes, np.int8), np.asarray(tss))
    return out


def kill_victims(cache, split, ts, off, workers=16):
    """Victim code per row (-1 for games whose walk does not align with the cache)."""
    from multiprocessing import Pool
    p = os.path.join(cache, split, 'events', 'kill_victim.npy')
    if os.path.exists(p):
        return np.load(p)
    gids = np.asarray(load_split(split, ['game_ids'], out=cache)['game_ids'])[off[:-1]]
    chunks = [c for c in np.array_split(gids, max(1, min(len(gids) // 500, 4 * workers))) if len(c)]
    walked = {}
    with Pool(workers) as pool:
        for d in pool.imap_unordered(_victim_chunk, [(data_path(BE.SOURCES[split]), c) for c in chunks]):
            walked.update(d)
    v = np.full(int(off[-1]), -1, np.int8)
    for i, g in enumerate(gids):
        r = walked.get(int(g)); s, e = off[i], off[i + 1]
        if r is not None and len(r[1]) == e - s and np.abs(r[1] - ts[s:e]).max() <= BE.TS_TOL:
            v[s:e] = r[0]
    if os.path.isdir(os.path.dirname(p)):
        np.save(p, v)
    return v


def upgraded_kill_ema(v, team, ts, ts_prev, gidx, h):
    """Per row t: sum over the team's earlier kills j in the game of weight(victim_j) * 2^-((ts_prev_t - ts_j) / h)
    (h = inf: the plain cumulative sum). Recursion over the weighted kills only."""
    wt = np.zeros(len(v)); m = team
    for c, x in VICTIM_WEIGHT.items():
        wt[(v == c) & m] = x
    kj = np.flatnonzero(wt > 0)
    S = np.empty(len(kj))
    prev_s, prev_t, prev_g = 0.0, 0.0, -1
    tk, gk, wk = ts[kj], gidx[kj], wt[kj]
    decay = np.isfinite(h)
    for i in range(len(kj)):
        if gk[i] != prev_g:
            prev_s = 0.0
        elif decay:
            prev_s *= 2.0 ** (-(tk[i] - prev_t) / h)
        prev_s += wk[i]; prev_t = tk[i]; prev_g = gk[i]
        S[i] = prev_s
    # last weighted kill strictly before row t, in the same game
    pos = np.searchsorted(kj, np.arange(len(v)), side='left') - 1
    valid = pos >= 0
    valid[valid] &= gk[pos[valid]] == gidx[valid]
    out = np.zeros(len(v))
    pv = pos[valid]
    out[valid] = S[pv] * (2.0 ** (-(ts_prev[valid] - tk[pv]) / h) if decay else 1.0)
    return out


def split_events(cache, split, ts, off):
    """ev_op, ev_team, ev_sub per row (op -1 where unknown)."""
    d = os.path.join(cache, split, 'events')
    if os.path.isdir(d):
        return tuple(np.load(os.path.join(d, k + '.npy')).astype(np.int16) for k in ('ev_op', 'ev_team', 'ev_sub'))
    gids = np.asarray(load_split(split, ['game_ids'], out=cache)['game_ids'])[off[:-1]]
    walked = BE.walk_split(data_path(BE.SOURCES[split]), gids, 16)
    n = int(off[-1])
    op = np.full(n, -1, np.int16); team = np.zeros(n, np.int16); sub = np.zeros(n, np.int16)
    bad = 0
    for i, g in enumerate(gids):
        r = walked.get(int(g)); s, e = off[i], off[i + 1]
        if r is None or len(r['ts']) != e - s or np.abs(np.asarray(r['ts']) - ts[s:e]).max() > BE.TS_TOL:
            bad += 1; continue
        op[s:e] = r['ev_op']; team[s:e] = r['ev_team']; sub[s:e] = r['ev_sub']
    print(f'{split}: walked events, {bad} misaligned games get NaN history', flush=True)
    return op, team, sub


def history_features(cache, split, rows=None):
    """(features (n_rows, k), names, pair permutation for the team swap, sign vector). rows: subset to return."""
    d = load_split(split, ['game_offsets', 'timestamps', 'features54'], out=cache)
    off = np.asarray(d['game_offsets']); ts = np.asarray(d['timestamps'], np.float64)
    n = int(off[-1]); L = np.diff(off)
    gidx = np.repeat(np.arange(len(L)), L)
    start = off[:-1][gidx]
    pos = np.arange(n) - start
    op, team, sub = split_events(cache, split, ts, off)
    bad_game = np.bincount(gidx, weights=(op < 0)).astype(bool)
    bad = bad_game[gidx]
    ts_prev = np.where(pos > 0, np.r_[0.0, ts[:-1]], np.minimum(ts, 5.0))
    dt_lag = np.where(pos > 1, ts_prev - np.r_[0.0, 0.0, ts[:-2]], 0.0)
    # window start: first row j of the game with ts_j >= ts_prev - WIN (rows j < t are the events so far)
    key = gidx * 1e5 + ts
    wstart = {w: np.searchsorted(key, gidx * 1e5 + ts_prev - w, side='left') for w in (WIN,) + LAGS + SHORT_WINS}
    cols, names, pairs, signs = [], [], [], []

    def add(name, v, sign=1.0):
        cols.append(np.asarray(v, np.float32)[rows] if rows is not None else np.asarray(v, np.float32))
        names.append(name); signs.append(sign)

    add('clock_prev', ts_prev); add('log_dt_lag', np.log(dt_lag + 0.01)); add('n_events', pos)
    base = len(cols)
    for tm in (0, 1):
        for nm, o, s in EV_KINDS:
            m = (op == o) & (team == tm) & ((sub == s) if s is not None else True)
            c = np.cumsum(m) - m  # exclusive: events before row t (global), then make per game
            c0 = c[start]
            cum = c - c0
            idx_w = wstart[WIN]
            win = c - c[idx_w]  # events in rows [idx_w, t): c[idx_w] counts the events before row idx_w
            add(f'{nm}_{"bg"[tm]}', np.where(bad, np.nan, cum))
            add(f'{nm}_30s_{"bg"[tm]}', np.where(bad, np.nan, win))
        for nm in SINCE:
            o, s = next((o, s) for k, o, s in EV_KINDS if k == nm)
            m = (op == o) & (team == tm) & ((sub == s) if s is not None else True)
            # time of the team's last such event before row t in the same game (games offset by 1e5 s)
            ev_t = np.where(m, gidx * 1e5 + ts, -np.inf)
            run = np.maximum.accumulate(np.r_[-np.inf, ev_t[:-1]])
            valid = run >= gidx * 1e5
            since = np.where(valid, ts_prev - (run - gidx * 1e5), ts_prev + 30.0)
            add(f'since_{nm}_{"bg"[tm]}', np.where(bad, np.nan, np.minimum(since, 400.0)))
    k_team = (len(cols) - base) // 2
    hist_end = len(cols)
    # lagged state at time ts_prev - lag: the state before the first event at or after it (row wstart)
    X = d['features54']
    lag_pairs = []
    for lag in LAGS:
        j = wstart[lag]
        jr = j if rows is None else j[rows]
        Xl = np.asarray(X[jr], np.float32)
        for nm, cb, cg in LAG_PAIRS:
            lag_pairs.append((len(cols), len(cols) + 1))
            cols.append(Xl[:, cb]); names.append(f'{nm}_{int(lag)}s_b'); signs.append(1.0)
            cols.append(Xl[:, cg]); names.append(f'{nm}_{int(lag)}s_g'); signs.append(1.0)
        for nm, cs in LAG_SIGNED:
            cols.append(Xl[:, cs].sum(1)); names.append(f'{nm}_{int(lag)}s'); signs.append(-1.0)
        for nm, c in LAG_NEUTRAL:
            cols.append(Xl[:, c]); names.append(f'{nm}_{int(lag)}s'); signs.append(1.0)
    lag_end = len(cols)
    # combat: per team, kills in the last 2 / 5 / 10 s, seconds since each kill type, gate activity in 5 s
    kind = {k: (o, s_) for k, o, s_ in EV_KINDS}
    short_base = len(cols)
    for tm in (0, 1):
        for nm in SHORT_KINDS + SHORT_GATE:
            o, s_ = kind[nm]
            m = (op == o) & (team == tm) & ((sub == s_) if s_ is not None else True)
            c = np.cumsum(m) - m
            for w in (SHORT_WINS if nm in SHORT_KINDS else (SHORT_GATE_WIN,)):
                add(f'{nm}_{int(w)}s_{"bg"[tm]}', np.where(bad, np.nan, c - c[wstart[w]]))
            if nm in SHORT_KINDS:
                ev_t = np.where(m, gidx * 1e5 + ts, -np.inf)
                run = np.maximum.accumulate(np.r_[-np.inf, ev_t[:-1]])
                since = np.where(run >= gidx * 1e5, ts_prev - (run - gidx * 1e5), ts_prev + 30.0)
                add(f'since_{nm}_c_{"bg"[tm]}', np.where(bad, np.nan, np.minimum(since, 400.0)))
    k_short = (len(cols) - short_base) // 2
    # gate-use ratios (smoothed, antisymmetric under the team swap) and total gate uses
    # decayed count of upgrades destroyed (speed + wings of each victim) by each team, several half-lives
    ema_base = len(cols)
    vict = kill_victims(cache, split, ts, off)
    bad_v = np.bincount(gidx, weights=(vict < 0)).astype(bool)[gidx]
    ema_pairs = []
    for h in EMA_HALF_LIVES + (np.inf,):
        tag = 'cum' if not np.isfinite(h) else f'{int(h)}'
        ema_pairs.append((len(cols), len(cols) + 1))
        for tm in (0, 1):
            e = upgraded_kill_ema(vict, (op == EC.OP_PLAYER_KILL) & (team == tm), ts, ts_prev, gidx, h)
            add(f'uplost_ema{tag}_{"bg"[tm]}', np.where(bad | bad_v, np.nan, e))
    ratio_base = len(cols)
    ix = {nm: i for i, nm in enumerate(names)}
    g = {k: cols[ix[k]].astype(np.float64) for k in ('gate_use_speed_b', 'gate_use_speed_g',
                                                      'gate_use_warrior_b', 'gate_use_warrior_g')}
    sp_b, sp_g, wa_b, wa_g = g['gate_use_speed_b'], g['gate_use_speed_g'], g['gate_use_warrior_b'], g['gate_use_warrior_g']
    for nm, v in (('lr_gates', np.log((sp_b + wa_b + 1) / (sp_g + wa_g + 1))),
                  ('lr_speed', np.log((sp_b + 1) / (sp_g + 1))), ('lr_warrior', np.log((wa_b + 1) / (wa_g + 1)))):
        cols.append(v.astype(np.float32)); names.append(nm); signs.append(-1.0)
    cols.append((sp_b + sp_g + wa_b + wa_g).astype(np.float32)); names.append('tot_gates'); signs.append(1.0)
    # own-team upgrade mix: smoothed speed share (speed + 1) / (speed + warrior + 2), and the team's gate uses
    own_pairs = []
    for nm, vb, vg in (('speed_share', (sp_b + 1) / (sp_b + wa_b + 2), (sp_g + 1) / (sp_g + wa_g + 2)),
                       ('gate_uses', sp_b + wa_b, sp_g + wa_g)):
        own_pairs.append((len(cols), len(cols) + 1))
        cols.append(vb.astype(np.float32)); names.append(f'{nm}_b'); signs.append(1.0)
        cols.append(vg.astype(np.float32)); names.append(f'{nm}_g'); signs.append(1.0)
    # net upgrades (gate uses - upgrades destroyed by the other team) and total gate uses, per team
    ix = {nm: i for i, nm in enumerate(names)}
    net_pairs = []
    bought = {t: cols[ix[f'gate_use_speed_{t}']].astype(np.float64) + cols[ix[f'gate_use_warrior_{t}']] for t in 'bg'}
    lost = {'b': cols[ix['uplost_emacum_g']].astype(np.float64), 'g': cols[ix['uplost_emacum_b']].astype(np.float64)}
    minutes = np.asarray(ts_prev if rows is None else ts_prev[rows], np.float64) / 60
    for nm, f in (('upg_net', lambda t: bought[t] - lost[t]), ('upg_bought', lambda t: bought[t]),
                  ('uplost_pm', lambda t: cols[ix[f'uplost_emacum_{t}']] / (minutes + 0.5))):
        net_pairs.append((len(cols), len(cols) + 1))
        for t in 'bg':
            cols.append(f(t).astype(np.float32)); names.append(f'{nm}_{t}'); signs.append(1.0)
    F = np.stack(cols, 1)
    perm = np.arange(F.shape[1])
    for i in range(k_short):
        perm[short_base + i], perm[short_base + k_short + i] = short_base + k_short + i, short_base + i
    for i in range(k_team):  # blue block <-> gold block
        perm[base + i], perm[base + k_team + i] = base + k_team + i, base + i
    for a, b in lag_pairs + own_pairs + ema_pairs + net_pairs:
        perm[a], perm[b] = b, a
    groups = dict(clock=list(range(0, base)), events=list(range(base, hist_end)),
                  lagged=list(range(hist_end, lag_end)), combat=list(range(short_base, ema_base)),
                  ema=list(range(ema_base, ratio_base)), ratio=list(range(ratio_base, F.shape[1])))
    return F, names, perm, np.asarray(signs, np.float32), groups


# Compact arms for the ablation (history_cv.py): L1 (clock) plus the named features; a name without a team
# suffix takes both teams' columns (<name>_b, <name>_g), or the single column of that exact name.
COMPACT = {
    'C1': ['since_kill_queen_c', 'since_kill_soldier_c', 'since_kill_worker_c'],
    'C2': ['since_kill_queen_c', 'since_kill_soldier_c', 'since_kill_worker_c', 'kill_worker_10s'],
    'C3': ['since_kill_queen_c', 'kill_worker_10s'],
    'C5': ['since_kill_queen_c', 'since_kill_soldier_c', 'since_kill_worker_c', 'kill_worker_10s',
           'gate_use_speed', 'gate_use_warrior', 'kill_worker_30s'],
    'G2': ['gate_use_speed', 'gate_use_warrior'],
    'G4': ['gate_use_speed', 'gate_use_warrior', 'since_kill_soldier_c', 'since_kill_queen_c'],
    'G5': ['gate_use_speed', 'gate_use_warrior', 'since_kill_soldier_c', 'since_kill_queen_c', 'kill_worker_30s'],
    'G4n': ['gate_use_speed', 'gate_use_warrior', 'since_kill_soldier_c', 'since_kill_queen_c'],
    'R1': ['lr_gates'],
    'R2': ['lr_speed', 'lr_warrior'],
    'R3': ['lr_speed', 'lr_warrior', 'tot_gates'],
    'R4n': ['lr_speed', 'lr_warrior', 'tot_gates', 'since_kill_soldier_c', 'since_kill_queen_c'],
    'O2': ['speed_share'],
    'O4': ['speed_share', 'gate_uses'],
    'O4n': ['speed_share', 'gate_uses', 'since_kill_soldier_c', 'since_kill_queen_c'],
    'G4nE5': ['gate_use_speed', 'gate_use_warrior', 'since_kill_soldier_c', 'since_kill_queen_c', 'uplost_ema5'],
    'G4nE15': ['gate_use_speed', 'gate_use_warrior', 'since_kill_soldier_c', 'since_kill_queen_c', 'uplost_ema15'],
    'G4nE45': ['gate_use_speed', 'gate_use_warrior', 'since_kill_soldier_c', 'since_kill_queen_c', 'uplost_ema45'],
    'G4nEc': ['gate_use_speed', 'gate_use_warrior', 'since_kill_soldier_c', 'since_kill_queen_c', 'uplost_emacum'],
    'G4nEall': ['gate_use_speed', 'gate_use_warrior', 'since_kill_soldier_c', 'since_kill_queen_c', 'uplost_ema5',
                'uplost_ema15', 'uplost_ema45', 'uplost_emacum'],
    'Nnet': ['upg_net', 'since_kill_soldier_c', 'since_kill_queen_c'],
    'Nlost': ['uplost_emacum', 'since_kill_soldier_c', 'since_kill_queen_c'],
    'Nbl': ['upg_bought', 'uplost_emacum', 'since_kill_soldier_c', 'since_kill_queen_c'],
    'Nl45': ['uplost_ema45', 'since_kill_soldier_c', 'since_kill_queen_c'],
    'Nl90': ['uplost_ema90', 'since_kill_soldier_c', 'since_kill_queen_c'],
    'Nlpm': ['uplost_pm', 'since_kill_soldier_c', 'since_kill_queen_c'],
    'C6': ['since_kill_queen_c', 'since_kill_soldier_c', 'since_kill_worker_c', 'kill_worker_10s',
           'gate_use_speed', 'gate_use_warrior', 'kill_worker_30s', 'eggs_15s', 'gates_15s', 'deposit_30s'],
}


NO_CLOCK = {'Nl45', 'Nl90', 'Nlpm', 'Nnet', 'Nlost', 'Nbl', 'G4n', 'R4n', 'O4n', 'G4nE5', 'G4nE15', 'G4nE45', 'G4nEc', 'G4nEall'}  # without the 3 clock features


def compact_cols(arm, groups, names):
    idx = {n: i for i, n in enumerate(names)}
    cols = [] if arm in NO_CLOCK else list(groups['clock'])
    for base in COMPACT[arm]:
        hit = [idx[base + t] for t in ('_b', '_g') if base + t in idx] or ([idx[base]] if base in idx else [])
        assert hit, f'{arm}: unknown feature {base}'
        cols += hit
    return cols


def arm_cols(arm, groups, names=None):
    if arm in COMPACT:
        return compact_cols(arm, groups, names)
    g = {'L0': [], 'L1': ['clock'], 'L2': ['clock', 'events'], 'L3': ['clock', 'events', 'lagged'],
         'K': ['clock', 'combat'], 'L3K': ['clock', 'events', 'lagged', 'combat']}[arm]
    return [c for k in g for c in groups[k]]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default=os.path.join(HERE, 'cache_scale', 'n200000'))
    ap.add_argument('--arms', default='L0,L1,L2,L3')
    ap.add_argument('--tag', default='hist_cb54_n200000')
    ap.add_argument('--booster', default='catboost', choices=['catboost', 'lgbm'])
    ap.add_argument('--max-rounds', type=int, default=4000)
    ap.add_argument('--threads', type=int, default=24)
    ap.add_argument('--seeds', default='0')
    ap.add_argument('--residual', action='store_true', help='also run the GRU-residual diagnostic')
    ap.add_argument('--gru-tag', default='ne_n200000_step2')
    ap.add_argument('--gru-arm', default='2b-ne')
    a = ap.parse_args(argv)
    os.chdir(REPO)  # event_codec opens map_structure_info.json relative to the repo root
    from evaluate import evaluate, write_report
    t0 = time.time()
    progress = os.environ.get('CW_JOB_PROGRESS')

    def note(msg, frac):
        print(f'[{time.time() - t0:.0f}s] {msg}', flush=True)
        if progress:
            open(progress, 'a').write(json.dumps({'t': time.time(), 'frac': frac, 'msg': msg}) + '\n')

    out_dir = os.path.join(HERE, 'runs', a.tag)
    os.makedirs(out_dir, exist_ok=True)
    tr = load_split('train', ['game_offsets', 'labels', 'features54'], out=a.cache)
    off = np.asarray(tr['game_offsets']); n = int(off[-1]); G = len(off) - 1
    gidx = np.repeat(np.arange(G), np.diff(off))
    keep = np.random.default_rng(1).random(n) >= 0.9  # 10% of states, as the CatBoost-54 / teacher recipes
    es_game = np.random.default_rng(7).random(G) < 0.05
    rows = np.flatnonzero(keep)
    note(f'train: {len(rows)} kept states of {n}', 0.01)
    H, names, perm, signs, groups = history_features(a.cache, 'train', rows)
    X54 = np.asarray(tr['features54'][rows], np.float32); y = np.asarray(tr['labels'][rows]).astype(np.float32)
    es = es_game[gidx[rows]]
    note(f'history features: {H.shape[1]} ({", ".join(f"{k} {len(v)}" for k, v in groups.items())})', 0.1)
    evs = {}
    for sp in ('val', 'tourn2026', 'tourn_old'):
        Hs, *_ = history_features(a.cache, sp)
        evs[sp] = (np.asarray(load_split(sp, ['features54'], out=a.cache)['features54'], np.float32), Hs)
    note('eval history features done', 0.15)
    arms = a.arms.split(',')
    preds, info = {}, {}
    seeds = [int(x) for x in a.seeds.split(',')]
    jobs = [(arm, sd) for arm in arms for sd in seeds]
    for k, (arm, seed) in enumerate(jobs):
        cols = arm_cols(arm, groups)
        run = f'{arm}_s{seed}'

        def mat(X, Hh, swap=False):
            if swap:
                Xs, _ = swap_teams(X, np.zeros(len(X), np.int8))
                Hs = Hh[:, perm] * signs
                return np.hstack([Xs, Hs[:, cols]])
            return np.hstack([X, Hh[:, cols]])

        fit, val_ = ~es, es
        Xf = np.vstack([mat(X54[fit], H[fit]), mat(X54[fit], H[fit], swap=True)])
        yf = np.r_[y[fit], 1 - y[fit]]
        Xe = np.vstack([mat(X54[val_], H[val_]), mat(X54[val_], H[val_], swap=True)])
        ye = np.r_[y[val_], 1 - y[val_]]
        fnames = [f'f{i}' for i in range(54)] + [names[c] for c in cols]
        if a.booster == 'catboost':
            from catboost import CatBoostClassifier
            b = CatBoostClassifier(iterations=a.max_rounds, depth=7, learning_rate=0.05, loss_function='Logloss',
                                   thread_count=a.threads, random_seed=seed, allow_writing_files=False,
                                   early_stopping_rounds=40)
            b.fit(Xf, yf, eval_set=(Xe, ye), verbose=200)
            b.save_model(os.path.join(out_dir, f'{run}.cbm'))
            imp = np.asarray(b.get_feature_importance(), np.float64)
            rounds, es_ll = int(b.best_iteration_) + 1, float(b.get_best_score()['validation']['Logloss'])
            predict = lambda X: np.asarray(b.predict(X, prediction_type='RawFormulaVal'))  # noqa: E731
        else:
            import lightgbm as lgb
            params = dict(objective='binary', metric='binary_logloss', num_leaves=255, learning_rate=0.1,
                          num_threads=a.threads, verbose=-1, seed=seed)
            dtr = lgb.Dataset(Xf, yf, feature_name=fnames, free_raw_data=True)
            b = lgb.train(params, dtr, num_boost_round=a.max_rounds, valid_sets=[lgb.Dataset(Xe, ye, reference=dtr)],
                          callbacks=[lgb.early_stopping(50, verbose=False)])
            b.save_model(os.path.join(out_dir, f'{run}.mdl'))
            imp = b.feature_importance('gain').astype(np.float64)
            rounds, es_ll = b.best_iteration, b.best_score['valid_0']['binary_logloss']
            predict = lambda X: b.predict(X, raw_score=True, num_iteration=b.best_iteration)  # noqa: E731
        del Xf, Xe
        top = sorted(zip(fnames, (imp / imp.sum()).tolist()), key=lambda t: -t[1])[:25]
        info[run] = dict(rounds=rounds, es_logloss=es_ll, n_features=len(fnames), top_gain=top,
                         group_gain={g: float(sum(imp[54 + i] for i, c in enumerate(cols) if c in groups[g])
                                              / imp.sum()) for g in groups})
        p_ = {sp: predict(mat(Xs, Hs)) for sp, (Xs, Hs) in evs.items()}
        preds.setdefault(arm, []).append(p_)
        np.savez(os.path.join(out_dir, f'{run}.npz'), **p_)
        note(f'{run}: {rounds} rounds, held-out train log loss {es_ll:.5f}', 0.15 + 0.8 * (k + 1) / len(jobs))
    json.dump(info, open(os.path.join(out_dir, 'info.json'), 'w'), indent=1)
    load_preds = lambda tag, name, split: np.load(os.path.join(HERE, "runs", tag, f"{name}.npz"))[split]  # noqa: E731
    summ = json.load(open(os.path.join(HERE, 'runs', a.gru_tag, 'summary.json')))
    results = []
    from win_model import load_win_model
    shipped = load_win_model(os.path.join(REPO, 'models', 'catboost_berryfix', 'model.cbm'))
    for sp in ('tourn2026', 'tourn_old', 'val'):
        armd = {arm: [p_[sp] for p_ in preds[arm]] for arm in arms}
        armd['cb54-shipped'] = [shipped.predict(evs[sp][0], raw_score=True)]
        armd['2b-gru'] = [load_preds(a.gru_tag, r, sp) for r in summ[a.gru_arm]['runs']]
        refs = tuple(r for r in ('L1',) if r in armd)
        results.append(evaluate(armd, sp, refs=refs, cache=a.cache))
    hdr = (f'{a.tag}: {a.booster} on the CatBoost-54 inputs (fixed berries + difficulty) plus history features, '
           f'early-stopped on held-out train games, seeds {a.seeds}. Rounds: ' + ', '.join(f'{k} {v["rounds"]}' for k, v in info.items())
           + f'.\nteacher = the cache\'s size-matched LightGBM-52 (pre-fix features); cb54-shipped = '
           'models/catboost_berryfix (val is probably in its training set); '
           f'2b-gru = {a.gru_tag}/{a.gru_arm} (GRU on the teacher, pre-fix features).\n'
           'tourn2026: 27 games with one extra cache row use the neighbouring codec row; 1 game the codec drops '
           'keeps pre-fix features.')
    write_report(results, a.tag, refs=('L1',),
                 header=hdr)
    for run, v in info.items():
        print(run, 'gain by group', {k: f'{x:.1%}' for k, x in v['group_gain'].items()})
        print('  top:', ', '.join(f'{n} {g:.1%}' for n, g in v['top_gain'][:15]))
    if a.residual:
        residual(a, evs['val'], names, groups)
    note('done', 1.0)


def residual(a, ev, names, groups):
    """Regress the GRU's correction on val features: R^2 on held-out val games, and what explains it."""
    import lightgbm as lgb
    load_preds = lambda tag, name, split: np.load(os.path.join(HERE, "runs", tag, f"{name}.npz"))[split]  # noqa: E731
    summ = json.load(open(os.path.join(HERE, 'runs', a.gru_tag, 'summary.json')))
    d = load_split('val', ['game_offsets', 'teacher_logit'], out=a.cache)
    off = np.asarray(d['game_offsets'])
    g = np.repeat(np.arange(len(off) - 1), np.diff(off))
    r = np.mean([load_preds(a.gru_tag, x, 'val') for x in summ[a.gru_arm]['runs']], 0) - np.asarray(d['teacher_logit'])
    X54, H = ev
    half = (np.random.default_rng(3).random(len(off) - 1) < 0.5)[g]
    out = {}
    for arm in ('L0', 'L1', 'L2', 'L3'):
        cols = arm_cols(arm, groups)
        X = np.hstack([X54, H[:, cols]])
        fn = [f'f{i}' for i in range(54)] + [names[c] for c in cols]
        b = lgb.train(dict(objective='regression', num_leaves=63, learning_rate=0.05, num_threads=a.threads,
                           verbose=-1, min_data_in_leaf=200), lgb.Dataset(X[half], r[half], feature_name=fn),
                      num_boost_round=500)
        p = b.predict(X[~half])
        r2 = 1 - np.mean((r[~half] - p) ** 2) / np.var(r[~half])
        imp = b.feature_importance('gain')
        out[arm] = dict(r2=float(r2), top=sorted(zip(fn, (imp / imp.sum()).tolist()), key=lambda t: -t[1])[:15])
        print(f'residual R^2 on held-out val games, {arm} features: {r2:.3f}; top: '
              + ', '.join(f'{n} {v:.1%}' for n, v in out[arm]['top'][:10]), flush=True)
    print(f'residual SD {np.std(r):.3f} logits', flush=True)
    json.dump(out, open(os.path.join(HERE, 'runs', a.tag, 'residual.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()

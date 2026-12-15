"""How often events flip back within a few seconds, and how the model reacts (see README.md#thrashing). Run from the repo root."""
import sys, numpy as np, collections
sys.path.insert(0, '.')
import packed_games as pg
from event_codec import walk_game_events, OP_BLESS_MAIDEN, OP_GET_ON_SNAIL, OP_SNAIL_EAT, OP_PLAYER_KILL
from constants import ContestableState
D = '/tmp/thr'
pred = np.load(f'{D}/val_pred.npy'); gids = np.load(f'{D}/val_game_ids.npy'); lab = np.load(f'{D}/val_labels.npy'); tss = np.load(f'{D}/val_timestamps.npy')
starts = {}; 
u, idx = np.unique(gids, return_index=True); starts = dict(zip(u.tolist(), idx.tolist()))
W = 5.0
recs = []  # (type, thrash, game_row_start, k, ts, game_end_row)
game_secs = 0.0; n_games = 0
for gid, enc in pg.read_packed_games(f'{D}/val.kqg'):
    if gid not in starts: continue
    r0 = starts[gid]; n_games += 1
    last_gate = {}       # gate -> (ts, color)
    last_push = None     # (ts, team)
    last_qd = [None, None]; last_wd = [None, None]
    k = -1; events = []
    for ts, op, pl, st in walk_game_events(enc):
        if ts > 5.0: k += 1
        if op == OP_BLESS_MAIDEN:
            m = pl >> 1; col = ContestableState.BLUE if pl & 1 else ContestableState.GOLD
            if st.maiden_states[m] != col:
                prev = last_gate.get(m)
                th = prev is not None and prev[1] != col and ts - prev[0] <= W and st.maiden_states[m] != ContestableState.NEUTRAL
                events.append(('gate', th, k, ts)); last_gate[m] = (ts, col)
        elif op in (OP_GET_ON_SNAIL, OP_SNAIL_EAT):
            team = ((pl & 0xF) if op == OP_GET_ON_SNAIL else ((pl >> 4) & 0xF)) % 2
            th = last_push is not None and last_push[1] != team and ts - last_push[0] <= W
            events.append(('snail', th, k, ts)); last_push = (ts, team)
        elif op == OP_PLAYER_KILL:
            killed = pl & 0xF; t = killed % 2
            if killed <= 2:
                o = last_qd[1 - t]; th = o is not None and ts - o <= W
                events.append(('queen', th, k, ts)); last_qd[t] = ts
            elif st.teams[t].workers[(killed - 3) // 2].has_wings:
                o = last_wd[1 - t]; th = o is not None and ts - o <= 3.0
                events.append(('warrior', th, k, ts)); last_wd[t] = ts
    game_secs += ts
    n_rows = k + 1
    for typ, th, kk, ts in events:
        if ts > 5.0 and kk + 1 < n_rows:
            recs.append((typ, th, r0, kk, ts, r0 + n_rows))
print(f'{n_games} games, {game_secs/n_games:.0f}s mean length')
def ll(p, y): return -(y*np.log(p) + (1-y)*np.log(1-p))
L = ll(np.clip(pred,1e-7,1-1e-7), lab)
out = collections.defaultdict(list)
for typ, th, r0, k, ts, rend in recs:
    i = r0 + k; jump = pred[i+1] - pred[i]
    # drift: p 10 s after the event (or final outcome if game ends) minus p just after
    j = i + 1
    while j < rend and tss[j] < ts + 10: j += 1
    p10 = pred[j] if j < rend else float(lab[i])
    win = slice(i+1, j)
    out[(typ, th)].append((jump, p10 - pred[i+1], L[win].sum(), j - i - 1, (np.diff(pred[i:j+1 if j < rend else j])**2).sum()))
print(f'{"type":8s} {"thrash":6s} {"n":>7s} {"per game":>8s} {"|jump|":>7s} {"slope drift~jump":>17s} {"LL next10s":>10s}')
for key in sorted(out):
    a = np.array(out[key]); jump, drift, lls, cnt, sq = a.T
    slope = np.polyfit(jump, drift, 1)[0]
    # bootstrap slope CI
    rng = np.random.default_rng(0); bs = []
    for _ in range(300):
        s = rng.integers(0, len(a), len(a)); bs.append(np.polyfit(jump[s], drift[s], 1)[0])
    print(f'{key[0]:8s} {str(key[1]):6s} {len(a):7d} {len(a)/n_games:8.2f} {np.abs(jump).mean():7.4f} {slope:+.3f} [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}] {lls.sum()/max(cnt.sum(),1):10.4f}')
print('overall LL', L.mean())
qv_total = 0.0
for g0 in starts.values(): pass
d = np.diff(pred); same = gids[1:] == gids[:-1]
qv_total = (d[same]**2).sum()
for key in sorted(out):
    a = np.array(out[key]); print(key, 'share of in-game QV from the event jumps', round((a[:,0]**2).sum()/qv_total, 4))
# gate: is reversion explained by flip-back? split drift by whether gate is re-flipped within 10s is implicit; report mean jump size by thrash

"""Gate-age eval: log loss (game bootstrap), martingale R and gate jump reversal for kq predict outputs.

Expects /tmp/thr/{val,hold}_{base,gate}_{42,7}_*.npy from `kq predict` (see README.md#gate-age); run from the repo root."""
import sys, numpy as np
sys.path.insert(0, '/home/claude/kquity')
import packed_games as pg
from event_codec import walk_game_events, OP_BLESS_MAIDEN
from constants import ContestableState
D = '/tmp/thr'
def events(prefix, kqg):
    g = np.load(f'{D}/{prefix}_game_ids.npy'); u, idx = np.unique(g, return_index=True); starts = dict(zip(u.tolist(), idx.tolist()))
    ts = np.load(f'{D}/{prefix}_timestamps.npy'); out = []
    for gid, enc in pg.read_packed_games(kqg):
        if gid not in starts: continue
        r0 = starts[gid]; k = -1; ev = []
        for t, op, pl, st in walk_game_events(enc):
            if t > 5.0: k += 1
            if op == OP_BLESS_MAIDEN and t > 5.0:
                col = ContestableState.BLUE if pl & 1 else ContestableState.GOLD
                if st.maiden_states[pl >> 1] != col: ev.append((r0 + k, t))
        out += [(i, t, r0 + k + 1) for i, t in ev if i + 1 < r0 + k + 1]
    return out
def metrics(prefix, v, ev):
    p = np.clip(np.load(f'{D}/{prefix}_{v}_pred.npy'), 1e-7, 1 - 1e-7); y = np.load(f'{D}/{prefix}_{v}_labels.npy').astype(float)
    g = np.load(f'{D}/{prefix}_{v}_game_ids.npy'); ts = np.load(f'{D}/{prefix}_{v}_timestamps.npy')
    ll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    first = np.r_[True, g[1:] != g[:-1]]; last = np.r_[g[1:] != g[:-1], True]
    d = np.diff(p); d[~(g[1:] == g[:-1])] = 0
    qv = (d ** 2).sum() + ((y[last] - p[last]) ** 2).sum(); R = qv / (p[first] * (1 - p[first])).sum()
    J = []; Dr = []
    for i, t, end in ev:
        j = i + 1
        while j < end and ts[j] < t + 10: j += 1
        J.append(p[i + 1] - p[i]); Dr.append((p[j] if j < end else y[i]) - p[i + 1])
    J = np.array(J); Dr = np.array(Dr)
    return ll, g, R, np.polyfit(J, Dr, 1)[0], np.abs(J).mean()
H = '/home/claude/kq_hivemind_data/late_tournament_games/encoded/all_games.kqg'
for prefix, kqg in [('val', f'{D}/val.kqg'), ('hold', H)]:
    ev = events(f'{prefix}_base_42', kqg)
    for seed in (42, 7):
        lb, g, Rb, sb, jb = metrics(prefix, f'base_{seed}', ev)
        lg, _, Rg, sg, jg = metrics(prefix, f'gate_{seed}', ev)
        ug, gi = np.unique(g, return_inverse=True); cnt = np.bincount(gi); dd = np.bincount(gi, lg - lb)
        Wt = np.random.default_rng(0).multinomial(len(ug), np.ones(len(ug)) / len(ug), size=1000); est = (Wt @ dd) / (Wt @ cnt)
        print(f'{prefix} seed {seed}: LL base {lb.mean():.5f} gate {lg.mean():.5f} d={dd.sum()/cnt.sum():+.5f} [{np.percentile(est,2.5):+.5f},{np.percentile(est,97.5):+.5f}] | R {Rb:.3f} -> {Rg:.3f} | gate reversal slope {sb:+.3f} -> {sg:+.3f} | |jump| {jb:.4f} -> {jg:.4f}')

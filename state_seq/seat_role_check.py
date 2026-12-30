#!/usr/bin/env python3
"""Do the two seat facts of seat_roles.py (own / opponent side, outside / inside) explain what worker seats do?

Tournament games only (game.csv tournament_id or tournament_match_id set) from the packed datasets in KQ_hivemind_data
(logged_in_games and quality_filtered, whichever has the game). Per worker seat and game: snail mounts and riding time,
berries, first upgrade (plain warrior / speed), the form (drone, speed drone, vanilla warrior, speed warrior) at fixed
times, kills. Intervals resample whole tournaments.

Writes results_seat_roles.json / .txt, and plots/seat_roles_forms.png (form over time by role).

usage: python state_seq/seat_role_check.py --data ~/projects/KQ_hivemind_data [--workers 28] [--limit N]
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
import event_codec as EC  # noqa: E402
import packed_games  # noqa: E402
import seat_roles as R  # noqa: E402
from game_version import unpack_header  # noqa: E402

GRID = np.arange(5, 181, 5)          # seconds at which the form is sampled (games still running)
EARLY = 30.0
FORMS = ('drone', 'speed drone', 'vanilla warrior', 'speed warrior')
STATS = ('snail_mounts', 'snail_ride_s', 'berries', 'kills', 'speed_warrior_kills', 'first_up_wings', 'vanilla_by_30s',
         'team_first_warrior', 'team_first_speed_warrior', 'got_speed', 'warrior_s', 'speed_warrior_s')
SI = {k: i for i, k in enumerate(STATS)}


def walk(b):
    """((8, len(STATS)) by pid 3..10, (8, len(GRID)) form index or -1 after the game ended)."""
    A = np.zeros((11, len(STATS))); form = np.zeros((11, len(GRID)), np.int8)
    mtypes = EC._MAIDEN_TYPES[EC.MAP_NAMES[unpack_header(b[0])[0]]]
    sp, wg, up = [0] * 11, [0] * 11, [0] * 11
    first_w, first_sw = [0, 0], [0, 0]
    rider, last, j = 0, 0.0, 0
    for ts, op, p, _ in EC.walk_game_events(b):
        while j < len(GRID) and GRID[j] < ts:         # state on [last, ts)
            form[:, j] = [2 * w + s for w, s in zip(wg, sp)]; j += 1
        dt = ts - last; last = ts
        if rider:
            A[rider, SI['snail_ride_s']] += dt
        for q in range(3, 11):
            if wg[q]:
                A[q, SI['speed_warrior_s' if sp[q] else 'warrior_s']] += dt
        if op == EC.OP_GET_ON_SNAIL:
            rider = p & 15; A[rider, SI['snail_mounts']] += 1
        elif op in (EC.OP_GET_OFF_SNAIL, EC.OP_VICTORY):
            rider = 0
        elif op == EC.OP_BERRY_DEPOSIT:
            A[p & 15, SI['berries']] += 1
        elif op == EC.OP_USE_MAIDEN:
            q, t = p & 15, p & 1
            speed = mtypes[p >> 4] == 'maiden_speed'
            if not up[q]:
                up[q] = 1; A[q, SI['first_up_wings']] = not speed
            if speed:
                sp[q] = 1; A[q, SI['got_speed']] = 1
            else:
                wg[q] = 1
                if not sp[q] and ts <= EARLY:
                    A[q, SI['vanilla_by_30s']] = 1
                if not first_w[t]:
                    first_w[t] = 1; A[q, SI['team_first_warrior']] = 1
            if sp[q] and wg[q] and not first_sw[t]:
                first_sw[t] = 1; A[q, SI['team_first_speed_warrior']] = 1
        elif op == EC.OP_PLAYER_KILL:
            k, d = p >> 4 & 15, p & 15
            A[k, SI['kills']] += 1; A[k, SI['speed_warrior_kills']] += sp[k] and wg[k]
            sp[d] = wg[d] = 0
            if rider == d:
                rider = 0
    form[:, j:] = -1
    return A[3:], form[3:]


def chunk(c):
    out = []
    for g, b in c:
        try:
            A, F = walk(b)
        except Exception as e:   # reported by the caller
            out.append((g, repr(e))); continue
        out.append((g, unpack_header(b[0])[1], unpack_header(b[0])[0], A.astype(np.float32), F))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True); ap.add_argument('--workers', type=int, default=28)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args(argv)
    d = pd.read_csv(os.path.join(a.data, 'unfiltered_partitioned', 'game.csv'),
                    usecols=['id', 'start_time', 'cabinet_id', 'tournament_id', 'tournament_match_id'])
    d = d[d.tournament_id.notna() | d.tournament_match_id.notna()].drop_duplicates('id').set_index('id')
    n_all, found = len(d), {}
    want = set(d.index)
    for name in ('logged_in_games', 'quality_filtered'):
        for g, b in packed_games.read_packed_games(os.path.join(a.data, name, 'encoded', 'all_games.kqg')):
            if g in want:
                found.setdefault(g, b)
    items = sorted(found.items())[:a.limit or None]
    with Pool(a.workers) as pool:
        res = [r for c in pool.imap(chunk, [items[i::4 * a.workers] for i in range(4 * a.workers)]) for r in c]
    bad = [r for r in res if len(r) == 2]; res = [r for r in res if len(r) > 2]
    gid = np.array([r[0] for r in res]); gol = np.array([int(r[1]) for r in res])
    A = np.stack([r[3] for r in res]).astype(np.float64); F = np.stack([r[4] for r in res])   # (G, 8, S), (G, 8, T)
    t = d.loc[gid]
    grp = np.where(t.tournament_id.notna(), t.tournament_id, -1 - t.cabinet_id).astype(np.int64)
    ug, ci = np.unique(grp, return_inverse=True)
    pids = np.arange(3, 11)
    role = np.array([[R.worker_role(p, bool(g)) for p in pids] for g in (0, 1)])               # (gol, pid)
    rg = role[gol]                                                                              # (G, 8)

    # per game x role sums (two seats per role), then tournament sums for the bootstrap
    G, S = len(gid), len(STATS)
    AR = np.zeros((G, 4, S)); np.add.at(AR, (np.arange(G)[:, None], rg), A); AR /= 2
    T = np.zeros((len(ug), 4, S)); np.add.at(T, ci, AR); nT = np.bincount(ci)
    W = np.random.default_rng(0).multinomial(len(ug), np.full(len(ug), 1 / len(ug)), 2000)
    boot = np.einsum('bt,trs->brs', W, T) / (W @ nT)[:, None, None]
    mean = AR.mean(0)
    ci95 = lambda x: np.percentile(x, [2.5, 97.5], 0)  # noqa: E731
    # 2 x 2: side effect, place effect, interaction (own/outside, own/inside, opp/inside, opp/outside)
    con = {'opp - own side': np.array([-1, -1, 1, 1]) / 2, 'outside - inside': np.array([1, -1, -1, 1]) / 2,
           'interaction': np.array([1, -1, 1, -1]) / 2}
    out = dict(tournament_games=n_all, used=G, errors=len(bad), clusters=len(ug), gold_on_left=int(gol.sum()), roles=R.ROLES, stats={}, cells={})
    L = [f'{G} of {n_all} tournament games ({len(ug)} tournaments, {gol.sum()} games with gold on the left, {len(bad)} unreadable)', '',
         'per seat and game, by role [95% interval, tournaments resampled]']
    L.append(f'{"":26}' + ''.join(f'{r:>25}' for r in R.ROLES))
    for s, k in enumerate(STATS):
        lo, hi = ci95(boot[:, :, s])
        L.append(f'{k:26}' + ''.join(f'{f"{mean[r, s]:.3f} [{lo[r]:.3f}, {hi[r]:.3f}]":>25}' for r in range(4)))
        out['stats'][k] = dict(mean=mean[:, s].tolist(), lo=lo.tolist(), hi=hi.tolist(),
                               contrasts={c: [float(mean[:, s] @ w), *map(float, ci95(boot[:, :, s] @ w))] for c, w in con.items()})
    L += ['', '2 x 2 contrasts']
    L.append(f'{"":26}' + ''.join(f'{c:>28}' for c in con))
    for k in STATS:
        L.append(f'{k:26}' + ''.join('{:>28}'.format('{:+.3f} [{:+.3f}, {:+.3f}]'.format(*out['stats'][k]['contrasts'][c])) for c in con))

    # 16 cells: team x seat x gold_on_left. How much of the variance between cells does each labelling explain?
    cell = np.stack([A[gol == g].mean(0) for g in (0, 1)])                                     # (gol, pid, S)
    n_g = np.bincount(gol, minlength=2)
    widx = (pids - 3) // 2; blue = pids % 2 == 0
    labels = {'seat name': np.stack([widx] * 2), 'team x seat name': np.stack([pids] * 2),
              'mirrored seat, no gold_on_left': np.stack([np.where(blue, widx, 3 - widx)] * 2),
              'side only': R.IS_OPP_SIDE[role], 'place only': R.IS_OUTSIDE[role], 'role': role}
    L += ['', f'share of the variance between the 16 cells (team x seat x gold_on_left; each gold_on_left weighted equally) explained by']
    L.append(f'{"":32}' + ''.join(f'{k[:15]:>17}' for k in STATS))
    # each frame's own level is not a seat effect: remove it
    Xc = (cell - cell.mean(1, keepdims=True)).reshape(16, S); tot = (Xc ** 2).sum(0)
    for name, lab in labels.items():
        lab = lab.reshape(16); res_ = Xc.copy()
        for v in np.unique(lab):
            res_[lab == v] -= Xc[lab == v].mean(0)
        r2 = 1 - (res_ ** 2).sum(0) / tot
        out['cells'][name] = dict(zip(STATS, r2.tolist())); L.append(f'{name:32}' + ''.join(f'{v:17.3f}' for v in r2))
    L += ['', 'the 16 cells (rows in role order)', f'{"":34}' + ''.join(f'{k[:15]:>17}' for k in STATS)]
    names = ('Stripes', 'Abs', 'Skull', 'Checkers')
    for g in (0, 1):
        for r in range(4):
            for q in np.flatnonzero(role[g] == r):
                L.append(f'{"gold" if g else "blue"} left  {R.ROLES[r]:12}{"blue" if blue[q] else "gold"} {names[widx[q]]:9}' + ''.join(f'{v:17.3f}' for v in cell[g, q]))
    out['cell_means'] = cell.tolist(); out['cell_games'] = n_g.tolist()

    # form over time by role
    share = np.zeros((4, 4, len(GRID))); band = np.zeros((2, 4, 4, len(GRID)))
    for r in range(4):
        m = rg == r
        for f in range(4):
            hit = np.zeros((len(ug), len(GRID))); np.add.at(hit, ci, ((F == f) & m[..., None]).sum(1))
            al = np.zeros((len(ug), len(GRID))); np.add.at(al, ci, ((F >= 0) & m[..., None]).sum(1))
            share[r, f] = hit.sum(0) / al.sum(0); band[:, r, f] = ci95((W @ hit) / np.maximum(W @ al, 1))
    # GRID form code is 2 * wings + speed: 0 drone, 1 speed drone, 2 vanilla warrior, 3 speed warrior
    out['forms'] = dict(grid=GRID.tolist(), forms=FORMS, share=share.tolist(), lo=band[0].tolist(), hi=band[1].tolist())
    L += ['', 'share of seats that are vanilla / speed warriors at t seconds']
    for f in (2, 3):
        L.append(f'{FORMS[f]:18}' + ''.join(f'{x:>8}' for x in (10, 15, 20, 30, 45, 60, 90, 120)))
        for r in range(4):
            L.append(f'  {R.ROLES[r]:16}' + ''.join(f'{share[r, f, list(GRID).index(x)]:8.3f}' for x in (10, 15, 20, 30, 45, 60, 90, 120)))
    txt = '\n'.join(L); print(txt)
    sfx = f'_limit{a.limit}' if a.limit else ''
    open(os.path.join(HERE, f'results_seat_roles{sfx}.txt'), 'w').write(txt + '\n')
    json.dump(out, open(os.path.join(HERE, f'results_seat_roles{sfx}.json'), 'w'), indent=1)
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    col = ('#2a78d6', '#1baf7a', '#eda100', '#4a3aa7')
    for x, f in zip(ax, (0, 2, 3)):
        for r in range(4):
            x.plot(GRID, 100 * share[r, f], color=col[r], lw=2, label=R.ROLES[r].replace('_', ', '))
            x.fill_between(GRID, 100 * band[0, r, f], 100 * band[1, r, f], color=col[r], alpha=.2, lw=0)
        x.set_title(FORMS[f].capitalize()); x.set_xlabel('Seconds into the game'); x.set_ylim(0); x.spines[['top', 'right']].set_visible(False); x.grid(alpha=.25)
    ax[0].set_ylabel('% of seats in this form'); ax[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, 'plots', f'seat_roles_forms{sfx}.png'), dpi=130)


if __name__ == '__main__':
    main()

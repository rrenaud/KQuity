#!/usr/bin/env python3
"""Per-slot berry hole statistics: how hard is each berry slot to run?

For every map and every one of the 12 berry slots (canonical index, same for both
teams because the right-side list mirrors the left-side list), computes:

  * last-hole stats: when a team has 11 filled, which slot is the empty one, how long
    it stays empty (Kaplan-Meier, censored at game end), how it is finally filled,
    and how often the team loses anyway;
  * kick-ins: berryKickIn into the slot, by the slot's own team vs the opponents;
  * first fill: which slot a team fills first, and mean fill order;
  * choice preference: at each berryDeposit, the slots still open are the drone's
    options. Preference index = times chosen / times expected if the drone picked
    uniformly among open slots (1.0 = no preference). Split by skill proxies.

Input is either a CSV glob (raw game events) or packed games files (.kqg) from encode_datasets.py.

    python berry_slot_analysis/berry_slots.py --csv 'tests/benchmark_events_*.csv.gz'
    python berry_slot_analysis/berry_slots.py --bin quality_filtered/encoded/all_games.kqg --jobs 4

Optional --skill-csv game_id,pid,skill (e.g. pregame KQTrueSkill mu) adds a
high/low skill split of drone choices by the depositing player's rating.
"""
import argparse
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)  # map_structure reads map_structure_info.json relative to cwd

import numpy as np
import pandas as pd

import event_codec as ec

MIN_LAST_N = 10
MAPS = ['map_day', 'map_dusk', 'map_night', 'map_twilight']
VICTORY_CONDS = {0: 'military', 1: 'economic', 2: 'snail'}


def slot_geometry():
    """Canonical (left-side) slot coordinates and readable labels per map.

    Column 1 is the column nearest the screen edge (farthest from map center);
    row 1 is the highest hole in that column (y increases upward).
    """
    info = json.load(open(os.path.join(ROOT, 'map_structure_info.json')))
    geo = {}
    for m in MAPS:
        pts = info[m]['left_berries']
        xs = sorted({p[0] for p in pts})
        labels = []
        for x, y in pts:
            col = xs.index(x) + 1
            col_ys = sorted((p[1] for p in pts if p[0] == x), reverse=True)
            labels.append(f'c{col}r{col_ys.index(y) + 1}')
        geo[m] = {'xy': pts, 'labels': labels}
    return geo


def iter_entries(args):
    if args.csv:
        games, order = ec._read_csv_games(args.csv)
        for gid in order:
            enc = ec.encode_game(games[gid])
            if enc is not None:
                yield gid, enc
    for path in args.bin or []:
        yield from ec.read_packed_games(path)


HOW = {'deposit': 0, 'kick_own': 1, 'kick_opp': 2}
HOW_NAMES = ['deposit', 'kick_own', 'kick_opp']


def parse_game(entry):
    """Walk one encoded game; return compact rows, or None if it has no victory.

    Returns (game_row, last_rows, fill_rows, dec_rows) as plain tuples so a worker
    pool can ship them back cheaply. Decision masks are 12-bit ints of open slots.
    """
    gid, data = entry
    header = data[0]
    map_name = ec.MAP_NAMES[(header >> 1) & 0x3]
    fills = {0: [], 1: []}          # team -> [(ts, slot, how, pid)]
    decisions = []                  # (team, pid, slot, open_mask_bits)
    bots = [0, 0]
    winner = cond = None
    end_ts = 0.0
    open_bits = {0: 0xFFF, 1: 0xFFF}
    for ts, op, payload, _state in ec.walk_game_events(data):
        end_ts = ts
        if op == ec.OP_SPAWN:
            pid = payload >> 1
            if pid > 2 and payload & 1:
                bots[pid % 2] += 1
        elif op == ec.OP_BERRY_DEPOSIT:
            slot, pid = payload >> 4, payload & 0xF
            team = pid % 2
            decisions.append((team, pid, slot, open_bits[team]))
            fills[team].append((ts, slot, 0, pid))
            open_bits[team] &= ~(1 << slot)
        elif op == ec.OP_BERRY_KICK_IN:
            slot, pid, own = payload >> 5, (payload >> 1) & 0xF, payload & 1
            team = pid % 2 if own else 1 - pid % 2
            fills[team].append((ts, slot, 1 if own else 2, pid))
            open_bits[team] &= ~(1 << slot)
        elif op == ec.OP_VICTORY:
            winner = payload >> 2
            cond = VICTORY_CONDS.get(payload & 0x3, 'other')
    if winner is None:
        return None
    full_cab = bots == [0, 0]
    game_row = (gid, map_name, cond, full_cab)
    last_rows, fill_rows = [], []
    for team in (0, 1):
        f = fills[team]
        won = int(winner == team)
        for rank, (ts, slot, how, pid) in enumerate(f):
            fill_rows.append((gid, map_name, team, slot, rank, how, pid <= 2, won))
        if len(f) >= 11:
            last = (set(range(12)) - {x[1] for x in f[:11]}).pop()
            done = len(f) >= 12
            last_rows.append((gid, map_name, team, last,
                              (f[11][0] if done else end_ts) - f[10][0], int(done),
                              HOW_NAMES[f[11][2]] if done else 'unfilled', won, cond, full_cab))
    n_deps = collections.Counter(d[1] for d in decisions)
    dec_rows = [(gid, map_name, team, pid, slot, bits, full_cab, n_deps[pid],
                 None)
                for team, pid, slot, bits in decisions]
    return game_row, last_rows, fill_rows, dec_rows


LAST_COLS = ['game_id', 'map', 'team', 'slot', 'wait', 'filled', 'how', 'won', 'cond', 'full_cab']
FILL_COLS = ['game_id', 'map', 'team', 'slot', 'rank', 'how', 'by_queen', 'won']
DEC_COLS = ['game_id', 'map', 'team', 'pid', 'slot', 'mask', 'full_cab', 'runner_deps', 'skill']


def collect(entries, jobs=1):
    games, last, fill, dec = [], [], [], []
    if jobs > 1:
        import multiprocessing as mp
        with mp.Pool(jobs) as pool:
            results = list(pool.imap(parse_game, entries, chunksize=256))
    else:
        results = (parse_game(e) for e in entries)
    for r in results:
        if r is None:
            continue
        g, l, f, d = r
        games.append(g); last.extend(l); fill.extend(f); dec.extend(d)
    games_df = pd.DataFrame(games, columns=['game_id', 'map', 'cond', 'full_cab'])
    fill_df = pd.DataFrame(fill, columns=FILL_COLS)
    fill_df['how'] = pd.Categorical.from_codes(fill_df['how'], HOW_NAMES)
    dec_df = pd.DataFrame(dec, columns=DEC_COLS)
    dec_df['n_open'] = [bin(m).count('1') for m in dec_df['mask']]
    return games_df, pd.DataFrame(last, columns=LAST_COLS), fill_df, dec_df


def km_median(durations, events):
    """Kaplan-Meier median survival time (None if the curve never drops to 0.5)."""
    d = np.asarray(durations, float)
    e = np.asarray(events, bool)
    order = np.argsort(d)
    d, e = d[order], e[order]
    n = len(d)
    s = 1.0
    for i, (t, ev) in enumerate(zip(d, e)):
        if ev:
            s *= 1 - 1 / (n - i)
            if s <= 0.5:
                return t
    return None


def preference(dec):
    """Per-slot preference index: chosen / expected-under-uniform-among-open."""
    chosen = np.bincount(dec['slot'].to_numpy(), minlength=12).astype(float)
    masks = dec['mask'].to_numpy(np.int64)
    inv_n = 1.0 / np.maximum(dec['n_open'].to_numpy(float), 1)
    expected = np.array([(((masks >> s) & 1) * inv_n).sum() for s in range(12)])
    with np.errstate(invalid='ignore', divide='ignore'):
        idx = chosen / expected
    # Poisson standard error on the ratio, treating expected as fixed
    se = np.sqrt(chosen) / np.maximum(expected, 1e-9)
    return idx, se, chosen, expected


def slot_tables(last, fill, dec, geo, n_games):
    out = {}
    for m in MAPS:
        L = last[last['map'] == m]
        F = fill[fill['map'] == m]
        D = dec[dec['map'] == m]
        team_games = 2 * n_games[m]
        t = pd.DataFrame({'slot': range(12), 'label': geo[m]['labels']})
        by_slot = dict(tuple(L.groupby('slot')))
        empty = L.iloc[:0]
        Ls = [by_slot.get(s, empty) for s in range(12)]
        # last hole
        t['last_n'] = [len(x) for x in Ls]
        t['last_share'] = t.last_n / max(len(L), 1)
        t['last_km_median_s'] = [km_median(x.wait, x.filled) if len(x) >= 5 else None for x in Ls]
        t['last_mean_wait_filled_s'] = [x[x.filled == 1].wait.mean() for x in Ls]
        t['last_fill_rate'] = [x.filled.mean() for x in Ls]
        t['last_loss_rate'] = [1 - x.won.mean() for x in Ls]
        t['last_loss_se'] = [np.sqrt(x.won.mean() * (1 - x.won.mean()) / len(x)) if len(x) else np.nan
                             for x in Ls]
        # fills by mechanism (deposit / kick by own team / kick by opponents), and kicker role
        ct = pd.crosstab(F.slot, F.how).reindex(index=range(12), columns=HOW_NAMES, fill_value=0)
        t['deposits'] = ct['deposit'].values
        for how in ('kick_own', 'kick_opp'):
            t[how] = ct[how].values
            t[how + '_per_1k'] = 1000 * t[how] / team_games
            kq = F[(F.how == how) & F.by_queen].slot.value_counts().reindex(range(12), fill_value=0)
            t[how + '_by_queen'] = kq.values
        t['fills'] = ct.sum(axis=1).values
        t['kick_share'] = (t.kick_own + t.kick_opp) / t.fills
        # first fill + order
        first = F[(F['rank'] == 0) & (F.how == 'deposit')]
        t['first_share'] = first.slot.value_counts(normalize=True).reindex(range(12), fill_value=0).values
        t['mean_fill_rank'] = (F.groupby('slot')['rank'].mean() + 1).reindex(range(12)).values
        t['fill_frac'] = t.fills / team_games
        # preference
        idx, se, ch, ex = preference(D)
        t['pref_all'], t['pref_all_se'] = idx, se
        for name, sub in (('pref_fullcab', D[D.full_cab]),
                          ('pref_runner', D[D.runner_deps >= 4]),
                          ('pref_casual', D[D.runner_deps <= 2])):
            i, s_, _, _ = preference(sub)
            t[name], t[name + '_se'] = i, s_
        if D.skill.notna().any():
            q = D.skill.quantile([0.25, 0.75]).values
            for name, sub in (('pref_skill_top25', D[D.skill >= q[1]]),
                              ('pref_skill_bot25', D[D.skill <= q[0]])):
                i, s_, _, _ = preference(sub)
                t[name], t[name + '_se'] = i, s_
        out[m] = t
    return out


def plot_maps(tables, geo, out_dir, n_games):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    seq = LinearSegmentedColormap.from_list('seq', ['#cce3fd', '#6aabf1', '#2370cd', '#0e3d7e'])
    div = LinearSegmentedColormap.from_list('div', ['#257de0', '#efefef', '#ec4647'])
    panels = [
        ('last_share', 'Share of 11/12 states\nwhere this is the last hole', seq, None, '{:.0%}'),
        ('last_km_median_s', 'Median seconds the last hole\nstays open (Kaplan-Meier)', seq, None, '{:.1f}'),
        ('last_loss_rate', 'Loss rate when this is\nthe last hole', seq, 'loss', '{:.0%}'),
        ('first_share', 'Share of first deposits', seq, None, '{:.0%}'),
        ('kick_own_per_1k', 'Own-team kick-ins\nper 1,000 team-games', seq, 'kick', '{:.1f}'),
        ('kick_opp_per_1k', 'Opponent kick-ins\nper 1,000 team-games', seq, 'kick', '{:.1f}'),
        ('pref_all', 'Drone preference when open\n(1.0 = uniform; red = preferred)', div, 'div', '{:.2f}'),
        ('mean_fill_rank', 'Mean fill order (1 = first)', seq, 'rank', '{:.1f}'),
    ]
    for m in MAPS:
        t = tables[m]
        xy = np.array(geo[m]['xy'], float)
        kick_max = max(t.kick_own_per_1k.max(), t.kick_opp_per_1k.max())  # shared scale
        fig, axes = plt.subplots(2, 4, figsize=(16, 7.4))
        for ax, (col, title, cmap, kind, fmt) in zip(axes.flat, panels):
            vals = t[col].astype(float).values.copy()
            if col in ('last_km_median_s', 'last_loss_rate'):
                vals[t.last_n.values < MIN_LAST_N] = np.nan  # too few samples to show
            fin = vals[np.isfinite(vals)]
            if kind == 'div':
                norm = TwoSlopeNorm(1.0, min(fin.min(), 0.99), max(fin.max(), 1.01))
            elif kind == 'kick':
                norm = matplotlib.colors.Normalize(0, kick_max)
            elif kind in ('loss', 'rank'):
                norm = matplotlib.colors.Normalize(fin.min() if len(fin) else 0, fin.max() if len(fin) else 1)
            else:
                norm = matplotlib.colors.Normalize(0, fin.max() if len(fin) else 1)
            ax.scatter(xy[:, 0], xy[:, 1], c=np.nan_to_num(vals, nan=0), cmap=cmap, norm=norm,
                       s=900, edgecolors='white', linewidths=2)
            nan = ~np.isfinite(vals)
            ax.scatter(xy[nan, 0], xy[nan, 1], c='#f2f2f2', s=900, edgecolors='white', linewidths=2)
            for (x, y), v in zip(xy, vals):
                txt = f'n<{MIN_LAST_N}' if not np.isfinite(v) else fmt.format(v)
                rgba = cmap(norm(v)) if np.isfinite(v) else (1, 1, 1, 1)
                lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                ax.text(x, y, txt, ha='center', va='center', fontsize=8 if np.isfinite(v) else 6.5,
                        color='white' if lum < 0.55 else '#222222')
            ax.set_title(title, fontsize=10)
            pad_x = (xy[:, 0].max() - xy[:, 0].min()) * 0.25 + 25
            pad_y = (xy[:, 1].max() - xy[:, 1].min()) * 0.18 + 20
            ax.set_xlim(xy[:, 0].min() - pad_x, xy[:, 0].max() + pad_x)
            ax.set_ylim(xy[:, 1].min() - pad_y, xy[:, 1].max() + pad_y)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color('#dddddd')
            ax.set_xlabel('outer column  ←      → toward map center', fontsize=8, color='#666666')
        fig.suptitle(f"{m.replace('map_', '').title()}: berry slots, left-side team view "
                     f"({n_games[m]:,} games)", fontsize=12)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f'slots_{m}.png'), dpi=110)
        plt.close(fig)


def boot_ci(L, stat, n=200, seed=0):
    """95% bootstrap CI of stat(L), resampling games (a game can hold two team rows)."""
    rng = np.random.default_rng(seed)
    L = L.sort_values('game_id')
    codes, starts = np.unique(L.game_id.to_numpy(), return_index=True)
    lens = np.diff(np.append(starts, len(L)))
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(codes), len(codes))
        rows = np.concatenate([np.arange(starts[i], starts[i] + lens[i]) for i in pick])
        v = stat(L.iloc[rows])
        if v is not None:
            vals.append(v)
    return np.percentile(vals, [2.5, 97.5]) if vals else (np.nan, np.nan)


def map_summary(last, fill, games_df):
    rows = []
    for m in MAPS:
        G = games_df[games_df['map'] == m]
        L = last[last['map'] == m]
        F = fill[fill['map'] == m]
        rows.append(dict(
            map=m.replace('map_', ''), games=len(G),
            econ_win_share=(G.cond == 'economic').mean(),
            team_reached_11=len(L) / (2 * len(G)),
            last_fill_rate=L.filled.mean(),
            last_km_median_s=km_median(L.wait, L.filled),
            last_km_median_ci=tuple(float(x) for x in np.round(boot_ci(L, lambda d: km_median(d.wait, d.filled)), 2)),
            last_loss_rate=1 - L.won.mean(),
            last_loss_rate_ci=tuple(float(x) for x in np.round(boot_ci(L, lambda d: 1 - d.won.mean()), 3)),
            last_filled_by_kick_own=(L.how == 'kick_own').mean(),
            last_filled_by_kick_opp=(L.how == 'kick_opp').mean(),
            own_kicks_per_game=(F.how == 'kick_own').sum() / len(G),
            opp_kicks_per_game=(F.how == 'kick_opp').sum() / len(G),
            kick_share_of_fills=F.how.isin(['kick_own', 'kick_opp']).mean(),
            queen_share_of_kicks=F[F.how != 'deposit'].by_queen.mean(),
        ))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv')
    ap.add_argument('--bin', nargs='*')
    ap.add_argument('--skill-csv', help='game_id,pid,skill')
    ap.add_argument('--out-dir', default=HERE)
    ap.add_argument('--jobs', type=int, default=os.cpu_count())
    args = ap.parse_args()

    geo = slot_geometry()
    games_df, last, fill, dec = collect(iter_entries(args), jobs=args.jobs)
    if args.skill_csv:
        sk = pd.read_csv(args.skill_csv, usecols=['game_id', 'pid', 'skill'])
        dec = dec.drop(columns='skill').merge(sk, on=['game_id', 'pid'], how='left')
    n_games = games_df['map'].value_counts().to_dict()
    print(f'{len(games_df)} games', n_games, file=sys.stderr)

    tables = slot_tables(last, fill, dec, geo, n_games)
    summ = map_summary(last, fill, games_df)

    os.makedirs(args.out_dir, exist_ok=True)
    summ.to_csv(os.path.join(args.out_dir, 'map_summary.csv'), index=False)
    for m, t in tables.items():
        t.to_csv(os.path.join(args.out_dir, f'slots_{m}.csv'), index=False)
    last.to_csv(os.path.join(args.out_dir, 'last_hole_events.csv.gz'), index=False)
    plot_maps(tables, geo, args.out_dir, n_games)

    pd.set_option('display.width', 250, 'display.max_columns', 40)
    print(summ.round(3).to_string(index=False))
    for m in MAPS:
        print('\n==', m)
        print(tables[m][['slot', 'label', 'last_n', 'last_share', 'last_km_median_s', 'last_fill_rate',
                         'last_loss_rate', 'kick_own', 'kick_opp', 'kick_own_by_queen', 'kick_opp_by_queen',
                         'first_share', 'mean_fill_rank', 'pref_all', 'pref_fullcab', 'pref_runner',
                         'pref_casual']].round(3).to_string(index=False))
    print('\nfull-cab games:', int(games_df.full_cab.sum()), file=sys.stderr)


if __name__ == '__main__':
    main()

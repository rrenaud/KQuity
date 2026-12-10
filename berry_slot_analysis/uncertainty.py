#!/usr/bin/env python3
"""Per-slot berry stats with uncertainty for every map (feeds berry_slots.html and the variations artifact).

    python berry_slot_analysis/uncertainty.py --bin /path/to/quality_filtered/encoded/all_games.kqg

Every interval is a game-level Poisson bootstrap (B=500): each game gets a Poisson(1) weight,
so the two teams' rows and all fills within a game move together. Writes
uncertainty_results/slots.csv (one row per map x slot, value + 95% lo/hi per metric) and
uncertainty_results/km.csv (Kaplan-Meier survival of the last open hole, with Greenwood bands).
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np
import pandas as pd

import berry_slots as bs
import event_codec as ec

MAPS = ['map_twilight', 'map_dusk', 'map_night', 'map_day']
B = 500


def weighted_km(wait, filled, w):
    """KM survival for each bootstrap weight row. wait/filled sorted by wait; w is (B, n)."""
    at_risk = np.cumsum(w[:, ::-1], axis=1)[:, ::-1]
    haz = np.where(filled[None, :], w / np.maximum(at_risk, 1e-12), 0.0)
    return np.cumprod(1 - haz, axis=1)


def km_median_from(S, t):
    hit = S <= 0.5
    idx = hit.argmax(axis=1)
    return np.where(hit.any(axis=1), t[idx], np.nan)


def ratio_ci(num, den, W, scale=1.0):
    """num, den: (G, 12) per-game sums. Returns point, lo, hi arrays of length 12."""
    pt = scale * num.sum(0) / np.maximum(den.sum(0), 1e-12)
    rep = scale * (W @ num) / np.maximum(W @ den, 1e-12)
    lo, hi = np.nanpercentile(rep, [2.5, 97.5], axis=0)
    return pt, lo, hi, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bin', required=True)
    ap.add_argument('--jobs', type=int, default=os.cpu_count())
    ap.add_argument('--out-dir', default=os.path.join(HERE, 'uncertainty_results'))
    args = ap.parse_args()
    keep = {ec.MAP_NAMES.index(m) for m in MAPS}
    entries = ((g, d) for g, d in ec.read_packed_games(args.bin) if ((d[0] >> 1) & 0x3) in keep)
    games, last, fill, dec = bs.collect(entries, jobs=args.jobs)
    print(games['map'].value_counts().to_dict(), file=sys.stderr)

    # hole positions on the cropped art, written by build_page.py
    pdata = json.load(open(os.path.join(HERE, 'img', 'geometry.json')))

    rng = np.random.default_rng(7)
    rows, km_rows, map_rows = [], [], []
    for m in MAPS:
        G = games[games['map'] == m].reset_index(drop=True)
        gidx = pd.Series(np.arange(len(G)), index=G.game_id)
        n = len(G)
        W = rng.poisson(1.0, size=(B, n)).astype(float)
        L = last[last['map'] == m].copy()
        F = fill[fill['map'] == m].copy()
        D = dec[dec['map'] == m].copy()
        for df in (L, F, D):
            df['g'] = gidx.loc[df.game_id].to_numpy()

        def per_game(df, slot_col='slot', val=None):
            a = np.zeros((n, 12))
            np.add.at(a, (df['g'].to_numpy(), df[slot_col].to_numpy()),
                      1.0 if val is None else np.asarray(val, float))
            return a

        out = {}
        # last-hole share & loss
        lcount = per_game(L)
        ltot = np.repeat(lcount.sum(1, keepdims=True), 12, 1)
        out['last_share'] = ratio_ci(lcount, ltot, W)
        lloss = per_game(L, val=1 - L['won'])
        out['last_loss'] = ratio_ci(lloss, lcount, W)
        # map-wide last-hole loss rate, and "excess losses" per 100 last-hole situations
        tot_loss = lloss.sum(1)
        tot_n = lcount.sum(1)
        map_loss_rep = (W @ tot_loss) / (W @ tot_n)
        rep_ex = 100 * ((W @ lloss) - (W @ lcount) * map_loss_rep[:, None]) / (W @ tot_n)[:, None]
        pt_ex = 100 * (lloss.sum(0) - lcount.sum(0) * tot_loss.sum() / tot_n.sum()) / tot_n.sum()
        out['excess_loss'] = (pt_ex, *np.percentile(rep_ex, [2.5, 97.5], axis=0), rep_ex)
        # first deposit
        first = F[(F['rank'] == 0) & (F.how == 'deposit')]
        fc = per_game(first)
        out['first_share'] = ratio_ci(fc, np.repeat(fc.sum(1, keepdims=True), 12, 1), W)
        # mean fill rank
        out['fill_rank'] = ratio_ci(per_game(F, val=F['rank'] + 1), per_game(F), W)
        # kicks per 1k team-games
        two = np.full((n, 12), 2.0)
        for how in ('kick_own', 'kick_opp'):
            out[how] = ratio_ci(per_game(F[F.how == how]), two, W, scale=1000)
        kown, kopp = per_game(F[F.how == 'kick_own']), per_game(F[F.how == 'kick_opp'])
        out['kick_all'] = ratio_ci(kown + kopp, two, W, scale=1000)
        # ours vs theirs: own team's share of the kick-ins into a hole, and map-wide
        out['kick_own_share'] = ratio_ci(kown, kown + kopp, W)
        ko, kt = kown.sum(1), (kown + kopp).sum(1)
        own_share_rep = (W @ ko) / (W @ kt)
        # preference = chosen / expected-under-uniform-among-open
        masks = D['mask'].to_numpy(np.int64)
        inv = 1.0 / np.maximum(D['n_open'].to_numpy(float), 1)
        for name, sub in (('pref_all', np.ones(len(D), bool)),
                          ('pref_runner', (D.runner_deps >= 4).to_numpy()),
                          ('pref_casual', (D.runner_deps <= 2).to_numpy())):
            Ds = D[sub]
            exp = np.zeros((n, 12))
            for s in range(12):
                np.add.at(exp[:, s], Ds['g'].to_numpy(), ((masks[sub] >> s) & 1) * inv[sub])
            out[name] = ratio_ci(per_game(Ds), exp, W)
        # KM median + curves
        grid = np.arange(0, 61, 1.0)
        km_med = np.full((3, 12), np.nan)
        for s in range(12):
            Ls = L[L.slot == s].sort_values('wait')
            if len(Ls) < bs.MIN_LAST_N:
                continue
            t = Ls.wait.to_numpy()
            e = Ls.filled.to_numpy().astype(bool)
            Wr = W[:, Ls.g.to_numpy()]
            S0 = weighted_km(t, e, np.ones((1, len(t))))[0]
            Sb = weighted_km(t, e, Wr)
            med = km_median_from(Sb, t)
            km_med[:, s] = [km_median_from(S0[None], t)[0], *np.nanpercentile(med, [2.5, 97.5])]
            # Greenwood band on the point curve, sampled on the grid
            at_risk = len(t) - np.arange(len(t))
            gw = np.cumsum(np.where(e, 1.0 / (at_risk * np.maximum(at_risk - 1, 1)), 0))
            pos = np.searchsorted(t, grid, side='right') - 1
            for tt, p in zip(grid, pos):
                sv = 1.0 if p < 0 else S0[p]
                se = 0.0 if p < 0 else sv * np.sqrt(gw[p])
                km_rows.append({'map': m, 'slot': s, 'label': pdata[m]['slots'][s]['label'], 't': tt,
                                'surv': round(sv, 4), 'lo': round(max(sv - 1.96 * se, 0), 4),
                                'hi': round(min(sv + 1.96 * se, 1), 4), 'at_risk': int(len(t) - (p + 1))})
        # map-level row
        S0 = weighted_km(np.sort(L.wait.to_numpy()), L.sort_values('wait').filled.to_numpy().astype(bool),
                         np.ones((1, len(L))))[0]
        map_rows.append({'map': m, 'games': n, 'last_n': int(len(L)),
                         'last_loss': round(tot_loss.sum() / tot_n.sum(), 4),
                         'last_loss_lo': round(np.percentile(map_loss_rep, 2.5), 4),
                         'last_loss_hi': round(np.percentile(map_loss_rep, 97.5), 4),
                         'km_median_s': round(float(km_median_from(S0[None], np.sort(L.wait.to_numpy()))[0]), 2),
                         'kicks_own': int(ko.sum()), 'kicks_opp': int(kopp.sum()),
                         'kick_own_share': round(ko.sum() / kt.sum(), 4),
                         'kick_own_share_lo': round(np.percentile(own_share_rep, 2.5), 4),
                         'kick_own_share_hi': round(np.percentile(own_share_rep, 97.5), 4),
                         'kick_own_opp_corr': round(float(np.corrcoef(kown.sum(0), kopp.sum(0))[0, 1]), 3)})
        for s in range(12):
            ps = pdata[m]['slots'][s]
            r = {'map': m, 'map_name': pdata[m]['name'], 'slot': s, 'label': ps['label'],
                 'x': ps['x'], 'y': ps['y'], 'last_n': int(lcount[:, s].sum()),
                 'fills': int(per_game(F)[:, s].sum())}
            for k, (pt, lo, hi, _) in out.items():
                nd = 1 if (k.startswith('kick') and k != 'kick_own_share') or k == 'excess_loss' else 4
                r[k], r[k + '_lo'], r[k + '_hi'] = (round(float(v), nd) for v in (pt[s], lo[s], hi[s]))
            r['km_median_s'], r['km_median_s_lo'], r['km_median_s_hi'] = (
                None if np.isnan(v) else round(float(v), 2) for v in km_med[:, s])
            if r['last_n'] < bs.MIN_LAST_N:
                for k in ('last_loss', 'excess_loss'):
                    r[k] = r[k + '_lo'] = r[k + '_hi'] = None
            rows.append(r)

        map_rows[-1].update({k: pdata[m][k] for k in ('name', 'w', 'h', 'r')})

    os.makedirs(args.out_dir, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, 'slots.csv'), index=False)
    pd.DataFrame(km_rows).to_csv(os.path.join(args.out_dir, 'km.csv'), index=False)
    pd.DataFrame(map_rows).to_csv(os.path.join(args.out_dir, 'maps.csv'), index=False)
    # JSON copies carry this script's own text, so the numbers can be checked and rerun
    code = open(os.path.abspath(__file__)).read()
    meta = [{'label': 'uncertainty.py', 'value': code, 'type': 'code', 'lang': 'python'},
            {'label': 'Input', 'value': 'quality_filtered/encoded/all_games.kqg (kq_hivemind_data), '
                                        'all four maps; hole positions from img/geometry.json (build_page.py)'},
            {'label': 'Bootstrap', 'value': f'game-level Poisson bootstrap, B={B}, seed 7'}]

    def clean(rs):
        return [{k: (None if isinstance(v, float) and np.isnan(v) else
                     (v.item() if hasattr(v, 'item') else v)) for k, v in r.items()} for r in rs]
    for name, rs in (('slots', rows), ('km', km_rows), ('maps', map_rows)):
        with open(os.path.join(args.out_dir, f'{name}.json'), 'w') as f:
            json.dump({'rows': clean(rs), 'meta': meta}, f, separators=(',', ':'))
    print(pd.DataFrame(rows)[pd.DataFrame(rows)['map'] == 'map_twilight'].to_string())
    print(pd.DataFrame(map_rows).to_string())


if __name__ == '__main__':
    main()

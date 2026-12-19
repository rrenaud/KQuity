"""Infer per-map berry totals from behavior: first ~90 s carry-free gap with no berry consumed.

Per game: K = berries consumed (deposit/kick-in/gate use) before the first 88-93 s stretch from the
last consume to the next carryFood with no carry in between.  If the map's berry
total is T, K == T at the first famine.  Usage: python famine_total.py OUT.csv
"""
import csv, datetime as dt, glob, gzip, multiprocessing as mp, sys

CONSUME = ('berryDeposit', 'berryKickIn', 'useMaiden')


def ts(s):
    return dt.datetime.fromisoformat(s.replace('+00', '+00:00')).timestamp()


def finish(g, rows):
    if g['K'] is not None:
        rows.append((g['game'], g['date'], g['map'], g['K'], round(g['gap'], 2), g['n']))


def scan(path):
    rows, g = [], None
    with gzip.open(path, 'rt') as f:
        for r in csv.DictReader(f):
            gid = r['game_id']
            if g is None or g['game'] != gid:
                if g is not None:
                    finish(g, rows)
                g = dict(game=gid, date=r['timestamp'][:10], map=None, n=0, last_carry=None,
                         last_consume=None, K=None, gap=None)
            if g['K'] is not None:
                continue
            et = r['event_type']
            if et == 'mapstart':
                g['map'] = r['values'][1:-1].split(',')[0]
            elif et in CONSUME:
                g['n'] += 1
                g['last_consume'] = ts(r['timestamp'])
            elif et == 'carryFood':
                t = ts(r['timestamp'])
                lcn, lcr = g['last_consume'], g['last_carry']
                # no carry since the last consume, then a carry ~90 s later
                if lcn is not None and 88 <= t - lcn <= 93 and (lcr is None or lcr <= lcn):
                    g['K'], g['gap'] = g['n'], t - lcn
                g['last_carry'] = t
    if g is not None:
        finish(g, rows)
    return rows


if __name__ == '__main__':
    files = sorted(glob.glob('unfiltered_partitioned/gameevents_*.csv.gz'))
    with mp.Pool(28) as pool, open(sys.argv[1], 'w', newline='') as fo:
        w = csv.writer(fo)
        w.writerow(['game_id', 'date', 'map', 'K', 'gap_s', 'n_consume'])
        for rows in pool.imap_unordered(scan, files):
            w.writerows(rows)

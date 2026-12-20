"""Famine respawn delay by date.

Replays berry consumption (berryDeposit, berryKickIn, useMaiden each remove one berry from
the map) per game.  When the count first hits 0 the map is in famine; the gap to the next
carryFood is respawn delay + pickup travel.  The lower edge of the gap distribution by date
shows whether the respawn delay differs between game versions.

Usage: python famine_gap.py OUT.csv   (reads unfiltered_partitioned/gameevents_*.csv.gz)
"""
import csv
import datetime as dt
import glob
import gzip
import multiprocessing as mp
import sys

TOTAL = {'map_day': 66, 'map_dusk': 66, 'map_night': 54, 'map_twilight': 60}
CONSUME = ('berryDeposit', 'berryKickIn', 'useMaiden')


def ts(s: str) -> float:
    return dt.datetime.fromisoformat(s.replace('+00', '+00:00')).timestamp()


def finish(g, rows):
    # g: dict(game, date, map, ba, t0 famine start or None, gap or None)
    if g['t0'] is not None:
        rows.append((g['game'], g['date'], g['map'], round(g['t0'] - g['start'], 2),
                     '' if g['gap'] is None else round(g['gap'], 2), g['n_consume']))


def scan(path):
    rows = []
    g = None
    with gzip.open(path, 'rt') as f:
        for r in csv.DictReader(f):
            gid = r['game_id']
            if g is None or g['game'] != gid:
                if g is not None:
                    finish(g, rows)
                g = dict(game=gid, date=r['timestamp'][:10], map=None, ba=None, t0=None,
                         gap=None, start=None, n_consume=0)
            et = r['event_type']
            if et == 'gamestart':
                g['start'] = ts(r['timestamp'])
            elif et == 'mapstart':
                g['map'] = r['values'][1:-1].split(',')[0]
                g['ba'] = TOTAL.get(g['map'])
            elif g['ba'] is None:
                continue
            elif et in CONSUME:
                g['n_consume'] += 1
                if g['t0'] is None:
                    g['ba'] -= 1
                    if g['ba'] == 0:
                        g['t0'] = ts(r['timestamp'])
            elif et == 'carryFood' and g['t0'] is not None and g['gap'] is None:
                g['gap'] = ts(r['timestamp']) - g['t0']
    if g is not None:
        finish(g, rows)
    return rows


if __name__ == '__main__':
    out = sys.argv[1]
    files = sorted(glob.glob('unfiltered_partitioned/gameevents_*.csv.gz'))
    with mp.Pool(28) as pool, open(out, 'w', newline='') as fo:
        w = csv.writer(fo)
        w.writerow(['game_id', 'date', 'map', 'famine_start_s', 'gap_s', 'n_consume'])
        for i, rows in enumerate(pool.imap_unordered(scan, files)):
            w.writerows(rows)
            if i % 50 == 0:
                print(i, len(files), flush=True)

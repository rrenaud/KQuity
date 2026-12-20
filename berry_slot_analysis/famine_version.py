"""Join the inferred famine berry total (famine_total.csv) with the mapstart/gamestart extra
field (candidate game version).  Usage: python famine_version.py famine_total.csv OUT.csv"""
import csv, glob, gzip, multiprocessing as mp, sys


def scan(path):
    out = {}
    with gzip.open(path, 'rt') as f:
        for r in csv.DictReader(f):
            if r['event_type'] in ('mapstart', 'gamestart'):
                out.setdefault(r['game_id'], {})[r['event_type']] = r['values'][1:-1]
    return out


if __name__ == '__main__':
    want = {r['game_id']: r for r in csv.DictReader(open(sys.argv[1]))}
    with mp.Pool(28) as pool:
        res = pool.map(scan, sorted(glob.glob('unfiltered_partitioned/gameevents_*.csv.gz')))
    with open(sys.argv[2], 'w', newline='') as fo:
        w = csv.writer(fo); w.writerow(['game_id', 'date', 'map', 'K', 'mapstart', 'gamestart'])
        for d in res:
            for gid, v in d.items():
                if gid in want:
                    r = want[gid]; w.writerow([gid, r['date'], r['map'], r['K'], v.get('mapstart'), v.get('gamestart')])

#!/usr/bin/env python3
"""Build the interactive berry-slot page (berry_slots.html) from qf_results/.

    python berry_slot_analysis/build_page.py

Writes berry_slot_analysis/berry_slots.html and berry_slot_analysis/img/<map>.png
(crops of the map art around the left-side berry stash).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import pandas as pd
from PIL import Image

import berry_slots as bs

RES = os.path.join(HERE, 'qf_results')
MAP_ART = {'map_day': 'Day.png', 'map_night': 'Night.png', 'map_dusk': 'Dusk.png', 'map_twilight': 'twilight.png'}
NICE = {'map_day': 'Day', 'map_night': 'Night', 'map_dusk': 'Dusk', 'map_twilight': 'Twilight'}
ORDER = ['map_twilight', 'map_dusk', 'map_day', 'map_night']
H = 1080  # game y is up; image y is down


def main():
    geo = bs.slot_geometry()
    summ = pd.read_csv(os.path.join(RES, 'map_summary.csv'))
    os.makedirs(os.path.join(HERE, 'img'), exist_ok=True)
    data = {}
    for m in ORDER:
        t = pd.read_csv(os.path.join(RES, f'slots_{m}.csv'))
        xy = geo[m]['xy']
        xs = [x for x, _ in xy]
        ys = [H - y for _, y in xy]
        pad_x, pad_y = 110, 80
        box = (max(min(xs) - pad_x, 0), max(min(ys) - pad_y, 0), min(max(xs) + pad_x, 1920), min(max(ys) + pad_y, H))
        Image.open(os.path.join(ROOT, 'death_heatmap_analysis/maps', MAP_ART[m])).crop(box).save(
            os.path.join(HERE, 'img', f'{m}.png'))
        # nearest-neighbour hole spacing sets the circle size
        d = min(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5 for i, a in enumerate(xy) for b in xy[i + 1:])
        s = summ[summ['map'] == NICE[m].lower()].iloc[0]
        rows = []
        for i, r in t.iterrows():
            row = {k: (None if pd.isna(v) else (round(float(v), 4) if isinstance(v, float) else v))
                   for k, v in r.items()}
            row['x'] = xy[i][0] - box[0]
            row['y'] = (H - xy[i][1]) - box[1]
            rows.append(row)
        data[m] = {
            'name': NICE[m], 'w': box[2] - box[0], 'h': box[3] - box[1], 'r': round(0.42 * d, 1),
            'img': f'img/{m}.png', 'slots': rows,
            'summary': {
                'games': int(s.games), 'econ_win_share': float(s.econ_win_share),
                'team_reached_11': float(s.team_reached_11), 'last_km_median_s': float(s.last_km_median_s),
                'last_loss_rate': float(s.last_loss_rate), 'own_kicks_per_game': float(s.own_kicks_per_game),
                'opp_kicks_per_game': float(s.opp_kicks_per_game), 'kick_share_of_fills': float(s.kick_share_of_fills),
                'last_fill_rate': float(s.last_fill_rate),
            },
        }
    html = open(os.path.join(HERE, 'page_template.html')).read()
    html = html.replace('/*__DATA__*/null', json.dumps(data, separators=(',', ':')))
    with open(os.path.join(HERE, 'berry_slots.html'), 'w') as f:
        f.write(html)
    print('wrote berry_slots.html')


if __name__ == '__main__':
    main()

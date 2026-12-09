#!/usr/bin/env python3
"""Build the interactive berry-slot page (berry_slots.html) from qf_results/.

    python berry_slot_analysis/build_page.py

Writes berry_slot_analysis/berry_slots.html, berry_slot_analysis/img/<map>.png
(crops of the map art around the left-side berry stash) and img/geometry.json (hole
positions on those crops). The page's intervals come from uncertainty_results/, which
uncertainty.py writes from img/geometry.json: run build_page.py, uncertainty.py, build_page.py.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import numpy as np
import pandas as pd
from PIL import Image

import berry_slots as bs

RES = os.path.join(HERE, 'qf_results')
MAP_ART = {'map_day': 'Day.png', 'map_night': 'Night.png', 'map_dusk': 'Dusk.png', 'map_twilight': 'twilight.png'}
NICE = {'map_day': 'Day', 'map_night': 'Night', 'map_dusk': 'Dusk', 'map_twilight': 'Twilight'}
ORDER = ['map_twilight', 'map_dusk', 'map_night', 'map_day']
# Widen the crop toward the map center so the picture shows which side faces the middle,
# since the hole patterns are left-right symmetric: Dusk's center barrier at x~960, the
# waterfall beside Night's stash (stash edge x~355), Day's center pole and a strip of the
# gold stash (x~945-1000).
CENTER_EDGE = {'map_dusk': 1015, 'map_night': 390, 'map_day': 1000}
OUTER_EDGE = {'map_day': 700}  # Day: a strip of sky outside the stash's outer wall
H = 1080  # game y is up; image y is down


def art_offset(art, pts, spacing):
    """(dx, dy) in image pixels that moves game-coordinate holes onto the hole sprites in the art.

    The map art is not exactly registered to game coordinates (Day and Night sit ~50 px
    higher). Coarse search on dy for the darkest fit, then refine both axes from the
    centroids of dark pixels around each hole.
    """
    g = np.asarray(art.convert('L'), float)
    img_pts = [(x, H - y) for x, y in pts]

    def darkness(dx, dy):
        return np.mean([g[y + dy - 2:y + dy + 3, x + dx - 2:x + dx + 3].mean() for x, y in img_pts])
    dy = min(range(-90, 41), key=lambda d: darkness(0, d))
    dx = 0
    w = int(spacing * 0.45)
    for _ in range(3):
        offs = []
        for x, y in img_pts:
            cx, cy = x + dx, y + dy
            win = g[cy - w:cy + w + 1, cx - w:cx + w + 1]
            ys_, xs_ = np.nonzero(win < 50)
            if len(xs_) > 5:
                offs.append((xs_.mean() - w + dx, ys_.mean() - w + dy))
        dx, dy = (int(round(np.median([o[0] for o in offs]))), int(round(np.median([o[1] for o in offs]))))
    return dx, dy


def trim_eggs(art, box, lowest_hole_y, gap=6):
    """Move the crop's bottom edge above the first row of egg-yellow pixels below the holes."""
    x0, y0, x1, y1 = box
    px = art.load()
    for y in range(lowest_hole_y + 12, y1):
        yellow = sum(1 for x in range(x0, x1)
                     if (lambda r, g, b: r > 190 and g > 160 and b < 190 and r - b > 40)(*px[x, y]))
        if yellow >= 2:
            return (x0, y0, x1, max(y - gap, lowest_hole_y + 20))
    return box


def main():
    geo = bs.slot_geometry()
    summ = pd.read_csv(os.path.join(RES, 'map_summary.csv'))
    os.makedirs(os.path.join(HERE, 'img'), exist_ok=True)
    data = {}
    for m in ORDER:
        t = pd.read_csv(os.path.join(RES, f'slots_{m}.csv'))
        art = Image.open(os.path.join(ROOT, 'death_heatmap_analysis/maps', MAP_ART[m])).convert('RGB')
        xy = geo[m]['xy']
        d = min(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5 for i, a in enumerate(xy) for b in xy[i + 1:])
        ox, oy = art_offset(art, xy, d)
        print(m, 'art offset', ox, oy)
        xs = [x + ox for x, _ in xy]
        ys = [H - y + oy for _, y in xy]
        pad_x, pad_y = int(1.7 * d), int(1.35 * d)  # margin scales with hole spacing
        box = (max(min(xs) - pad_x, 0), max(min(ys) - pad_y, 0), min(max(xs) + pad_x, 1920), min(max(ys) + pad_y, H))
        if m in CENTER_EDGE:
            box = (box[0], box[1], max(box[2], CENTER_EDGE[m]), box[3])
        if m in OUTER_EDGE:
            box = (min(box[0], OUTER_EDGE[m]), box[1], box[2], box[3])
        box = trim_eggs(art, box, max(ys))
        print(m, 'crop', box)
        art.crop(box).save(os.path.join(HERE, 'img', f'{m}.png'))
        s = summ[summ['map'] == NICE[m].lower()].iloc[0]
        rows = []
        for i, r in t.iterrows():
            row = {k: (None if pd.isna(v) else (round(float(v), 4) if isinstance(v, float) else v))
                   for k, v in r.items()}
            row['x'] = xs[i] - box[0]
            row['y'] = ys[i] - box[1]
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
    with open(os.path.join(HERE, 'img', 'geometry.json'), 'w') as f:
        json.dump(data, f, separators=(',', ':'))
    unc = {}
    for name in ('slots', 'km', 'maps'):
        path = os.path.join(HERE, 'uncertainty_results', f'{name}.json')
        unc[name] = json.load(open(path))['rows'] if os.path.exists(path) else []
    if not unc['slots'] or {r['map'] for r in unc['slots']} != set(ORDER):
        print('uncertainty_results/ is missing maps: run uncertainty.py, then build_page.py again', file=sys.stderr)
    data = {'maps': data, 'slots': unc['slots'], 'km': unc['km'], 'maps_rows': unc['maps']}
    html = open(os.path.join(HERE, 'page_template.html')).read()
    html = html.replace('/*__DATA__*/null', json.dumps(data, separators=(',', ':')))
    with open(os.path.join(HERE, 'berry_slots.html'), 'w') as f:
        f.write(html)
    print('wrote berry_slots.html')


if __name__ == '__main__':
    main()

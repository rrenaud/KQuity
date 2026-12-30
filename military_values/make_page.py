#!/usr/bin/env python3
"""Write the public piece-values page (military_values/piece_values.html) from report.py's tables.

The page is self-contained: the charts are SVG drawn here, with no scripts.

Usage:
  python -m military_values.report      # writes military_values/_cache/report/*.json
  python -m military_values.make_page
"""
from __future__ import annotations

import html
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.join(HERE, '_cache', 'report')
OUT = os.path.join(HERE, 'piece_values.html')

COLOR = {'Queen': 'var(--c1)', 'Speed warrior': 'var(--c2)', 'Vanilla warrior': 'var(--c3)'}


def load(name):
    return json.load(open(os.path.join(REPORT, f'{name}.json')))['rows']


def fmt(x):
    return f'{x:g}'


def line_chart(xs, series, label):
    """series: [(name, [y per x])]. Every value printed; series named at the line end."""
    W, H = 440, 250
    named = len(series) > 1
    ml, mr, mt, mb = 24, (118 if named else 24), 24, 34
    ymax = max(max(ys) for _, ys in series) * 1.12
    step = (W - ml - mr) / len(xs)
    X = lambda i: ml + step * (i + 0.5)
    Y = lambda v: mt + (H - mt - mb) * (1 - v / ymax)
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(label)}">',
           f'<line x1="{ml}" x2="{W - mr}" y1="{H - mb}" y2="{H - mb}" class="axis"/>']
    for i, x in enumerate(xs):
        out.append(f'<text x="{X(i):.1f}" y="{H - mb + 20}" text-anchor="middle" class="tick">{html.escape(x)}</text>')
    for name, ys in series:
        c = COLOR[name]
        pts = ' '.join(f'{X(i):.1f},{Y(v):.1f}' for i, v in enumerate(ys))
        out.append(f'<polyline points="{pts}" fill="none" style="stroke:{c}" stroke-width="2.5"/>')
        for i, v in enumerate(ys):
            out.append(f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="5" style="fill:{c}" class="dot"/>')
            out.append(f'<text x="{X(i):.1f}" y="{Y(v) - 11:.1f}" text-anchor="middle" class="val">{v:.1f}</text>')
        if named:
            out.append(f'<text x="{X(len(ys) - 1) + 12:.1f}" y="{Y(ys[-1]) + 4:.1f}" class="name">{html.escape(name)}</text>')
    out.append('</svg>')
    return '\n'.join(out)


def main():
    card = load('rule_card')
    warriors = load('warrior_count')
    lives = load('queen_lives')

    tiles = '\n'.join(
        f'<div class="tile"><span class="pname">{html.escape("Queen life" if r["piece"] == "Queen" else r["piece"])}</span>'
        f'<span class="big">{fmt(r["card"])}</span><span class="tw">Twilight {fmt(r["card_twilight"])}</span></div>'
        for r in card)

    names = ['Speed warrior', 'Vanilla warrior']
    xs = sorted({r['warriors'] for r in warriors})
    wchart = line_chart([f'{n} warrior{"s" if n > 1 else ""}' for n in xs],
                        [(n, [next(r['pp_lost'] for r in warriors if r['piece'] == n and r['warriors'] == x) for x in xs])
                         for n in names],
                        'Points lost when a warrior dies falls as its team has more warriors')
    lives = sorted(lives, key=lambda r: -r['lives_left'])
    qchart = line_chart([f'{r["life"]} life' for r in lives], [('Queen', [r['pp_lost'] for r in lives])],
                        'Points lost when the queen dies rises with each life')

    page = f'''<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Killer Queen piece values — KQuity</title>
<style>
:root {{ color-scheme: light dark;
  --plane:#f9f9f7; --surface:#fcfcfb; --ink:#0b0b0b; --ink2:#52514e; --mut:#898781; --line:#e1e0d9;
  --c1:#257de0; --c2:#f47230; --c3:#00a383; }}
@media (prefers-color-scheme: dark) {{ :root {{
  --plane:#0d0d0d; --surface:#1a1a19; --ink:#fff; --ink2:#c3c2b7; --mut:#898781; --line:#2c2c2a;
  --c1:#338ced; --c2:#e76624; --c3:#00a888; }} }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--plane); color:var(--ink); font-family:system-ui,-apple-system,"Segoe UI",sans-serif; line-height:1.5; }}
.wrap {{ max-width:900px; margin:0 auto; padding:40px 22px 80px; }}
h1 {{ font-size:30px; margin:0 0 6px; letter-spacing:-.01em; }}
h2 {{ font-size:18px; margin:0 0 2px; }}
.lede {{ color:var(--ink2); font-size:17px; margin:0 0 24px; max-width:68ch; }}
.box {{ background:var(--surface); border:1px solid var(--line); border-radius:12px; padding:18px 20px; }}
.tiles {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(130px,1fr)); gap:16px; }}
.tile {{ border-left:3px solid var(--line); padding-left:10px; }}
.pname {{ display:block; color:var(--ink2); font-size:14px; }}
.big {{ display:block; font-size:44px; line-height:1.1; font-variant-numeric:tabular-nums; }}
.tw {{ color:var(--mut); font-size:13px; }}
.two {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:20px; margin-top:20px; }}
.sub {{ color:var(--mut); font-size:14px; margin:0 0 8px; }}
svg {{ width:100%; height:auto; display:block; }}
svg .axis {{ stroke:var(--line); }}
svg .tick, svg .name {{ fill:var(--ink2); font-size:12px; }}
svg .val {{ fill:var(--ink); font-size:13px; font-variant-numeric:tabular-nums; }}
svg .dot {{ stroke:var(--surface); stroke-width:2; }}
.foot {{ color:var(--mut); font-size:13px; margin-top:28px; max-width:72ch; }}
.foot a {{ color:var(--ink2); }}
</style></head>
<body><div class="wrap">
<h1>Killer Queen piece values</h1>
<p class="lede">What a piece is worth: the win probability its team loses when it dies, in percentage points.
A drone is about 1% of a game.</p>

<div class="box"><div class="tiles">
{tiles}
</div></div>

<div class="two">
<div class="box"><h2>Warriors have diminishing returns</h2>
<p class="sub">Points lost when a warrior dies, by how many warriors its team had.</p>
{wchart}
</div>
<div class="box"><h2>Queen lives get dearer</h2>
<p class="sub">Points lost when the queen dies, by which life it was.</p>
{qchart}
</div>
</div>

<p class="foot">Measured on games from travel tournaments (weekend events with at least 16 teams) from 2022 to 2026,
with each game's win probability from the KQuity win model, scored by a copy of the model that never trained on that game.
The card values are rounded from the measured averages; Twilight is the one map that breaks the pattern.
Source: <a href="https://github.com/rrenaud/KQuity/tree/main/military_values">military_values/</a> and
<a href="https://github.com/rrenaud/KQuity/blob/main/Military_Piece_Values.ipynb">the notebook</a> with the full analysis.</p>
</div></body></html>
'''
    with open(OUT, 'w') as f:
        f.write(page)
    print(f'wrote {OUT}')


if __name__ == '__main__':
    main()

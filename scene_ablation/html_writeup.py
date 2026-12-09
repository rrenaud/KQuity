#!/usr/bin/env python3
"""Build the standalone scene-ablation writeup (scene_ablation/writeup.html) for GitHub Pages.

    python scene_ablation/html_writeup.py

Reads the committed results (results_scene.json, results_cabinet_fpkql.json,
group_quality.csv) through export_dashboard_data.py and writes one self-contained HTML
page with inline SVG charts. No network or JS libraries needed.

Polarity throughout: + (green) = a scene's games make tournament predictions better,
- (red) = worse. Numbers are percent of the baseline tournament log loss.
"""

import html
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
from scipy.stats import spearmanr

import export_dashboard_data as ed

OUT = os.path.join(HERE, 'writeup.html')
UP, DOWN, NOISE = 'var(--up)', 'var(--down)', 'var(--noise)'


def load_rows():
    with tempfile.TemporaryDirectory() as d:
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            sys.argv = ['x', d]
            ed.main()
        return {n: json.load(open(os.path.join(d, n + '.json')))['rows']
                for n in ('scenes', 'scene_seeds', 'random_drop', 'baselines', 'fpkql_cabinets')}


def esc(s):
    return html.escape(str(s))


def color(v, se):
    if v is None:
        return NOISE
    if se is not None and abs(v) < 2 * se:
        return NOISE
    return UP if v > 0 else DOWN


def fmt(v, d=2):
    return '–' if v is None else f'{v:+.{d}f}%'


def bar_chart(rows, key, label_key, *, se_key=None, dots=None, tick_key=None,
              lo=-0.2, hi=0.2, step=0.05, sub_key=None, width=760):
    """Horizontal diverging bar chart. rows already sorted top-to-bottom."""
    row_h, top, left, right = 30, 34, 170, 70
    plot_w = width - left - right
    h = top + row_h * len(rows) + 30
    x = lambda v: left + (max(lo, min(hi, v)) - lo) / (hi - lo) * plot_w
    o = [f'<svg viewBox="0 0 {width} {h}" role="img" class="chart">']
    t = lo
    while t <= hi + 1e-9:
        cls = 'zero' if abs(t) < 1e-9 else 'grid'
        o.append(f'<line class="{cls}" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top - 6}" y2="{h - 26}"/>')
        o.append(f'<text class="tick" x="{x(t):.1f}" y="{h - 10}" text-anchor="middle">{t:+.2f}%</text>')
        t += step
    o.append(f'<text class="cap" x="{left}" y="16">◀ games make predictions worse</text>')
    o.append(f'<text class="cap" x="{left + plot_w}" y="16" text-anchor="end">games make predictions better ▶</text>')
    for i, r in enumerate(rows):
        y = top + i * row_h
        v, se = r[key], r.get(se_key) if se_key else None
        c = color(v, se)
        lab = esc(r[label_key])
        o.append(f'<text class="lab" x="{left - 10}" y="{y + 15}" text-anchor="end">{lab}</text>')
        if sub_key:
            o.append(f'<text class="sublab" x="{left - 10}" y="{y + 26}" text-anchor="end">{esc(r[sub_key])}</text>')
        x0, x1 = sorted((x(0), x(v)))
        o.append(f'<rect x="{x0:.1f}" y="{y + 5}" width="{max(x1 - x0, 1):.1f}" height="16" rx="3" '
                 f'fill="{c}" opacity="0.85"><title>{lab}: {fmt(v, 3)}'
                 + (f' ± {se:.3f}' if se else '') + '</title></rect>')
        if se:
            o.append(f'<line class="err" x1="{x(v - se):.1f}" x2="{x(v + se):.1f}" y1="{y + 13}" y2="{y + 13}"/>')
        if dots:
            for dv in dots.get(r.get('scene'), []):
                o.append(f'<circle class="dot" cx="{x(dv):.1f}" cy="{y + 13}" r="2.6"/>')
        if tick_key and r.get(tick_key) is not None:
            tx = x(r[tick_key])
            o.append(f'<line class="typ" x1="{tx:.1f}" x2="{tx:.1f}" y1="{y + 2}" y2="{y + 24}"/>')
        o.append(f'<text class="val" x="{left + plot_w + 8}" y="{y + 17}">{fmt(v)}</text>')
    o.append('</svg>')
    return '\n'.join(o)


def own_vs_other(rows):
    width, row_h, top, left = 760, 46, 34, 170
    right = 70
    plot_w = width - left - right
    lo, hi = -0.15, 0.45
    h = top + row_h * len(rows) + 30
    x = lambda v: left + (v - lo) / (hi - lo) * plot_w
    o = [f'<svg viewBox="0 0 {width} {h}" role="img" class="chart">']
    for t in np.arange(lo, hi + 1e-9, 0.05):
        cls = 'zero' if abs(t) < 1e-9 else 'grid'
        o.append(f'<line class="{cls}" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top - 6}" y2="{h - 26}"/>')
        if round(t * 100) % 10 == 0:
            o.append(f'<text class="tick" x="{x(t):.1f}" y="{h - 10}" text-anchor="middle">{t:+.1f}%</text>')
    o.append(f'<text class="cap" x="{left}" y="16">◀ worse</text>')
    o.append(f'<text class="cap" x="{left + plot_w}" y="16" text-anchor="end">better ▶</text>')
    for i, r in enumerate(rows):
        y = top + i * row_h
        o.append(f'<text class="lab" x="{left - 10}" y="{y + 20}" text-anchor="end">{esc(r["scene_name"])}</text>')
        for j, (k, nm, op) in enumerate((('own_tourney_pct', f'own tournaments ({r["holdout_games"]} games)', 1.0),
                                         ('other_tourney_pct', 'everyone else\'s tournaments', 0.45))):
            v = r[k]
            c = UP if v > 0 else DOWN
            yy = y + 4 + j * 18
            x0, x1 = sorted((x(0), x(v)))
            o.append(f'<rect x="{x0:.1f}" y="{yy}" width="{max(x1 - x0, 1):.1f}" height="14" rx="3" '
                     f'fill="{c}" opacity="{op}"><title>{nm}: {fmt(v, 3)}</title></rect>')
            o.append(f'<text class="sublab" x="{max(x1, x(0)) + 6:.1f}" y="{yy + 11}">{fmt(v)} {esc(nm)}</text>')
    o.append('</svg>')
    return '\n'.join(o)


def scatter(rows, xkey, xlabel, xfmt):
    width, height, l, r, t, b = 760, 340, 60, 30, 20, 50
    xs = [q[xkey] for q in rows]
    ys = [q['beyond_typical_pct'] for q in rows]
    xlo, xhi = 0, max(xs) * 1.08
    ylo, yhi = -0.16, 0.12
    X = lambda v: l + (v - xlo) / (xhi - xlo) * (width - l - r)
    Y = lambda v: t + (yhi - v) / (yhi - ylo) * (height - t - b)
    o = [f'<svg viewBox="0 0 {width} {height}" role="img" class="chart">']
    for v in np.arange(-0.15, 0.1201, 0.05):
        cls = 'zero' if abs(v) < 1e-9 else 'grid'
        o.append(f'<line class="{cls}" x1="{l}" x2="{width - r}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>')
        o.append(f'<text class="tick" x="{l - 8}" y="{Y(v) + 4:.1f}" text-anchor="end">{v:+.2f}%</text>')
    for v in np.linspace(xlo, xhi, 6):
        o.append(f'<text class="tick" x="{X(v):.1f}" y="{height - 28}" text-anchor="middle">{xfmt(v)}</text>')
    o.append(f'<text class="cap" x="{(l + width - r) / 2}" y="{height - 8}" text-anchor="middle">{esc(xlabel)}</text>')
    for q in rows:
        c = color(q['beyond_typical_pct'], q['beyond_se'])
        o.append(f'<circle cx="{X(q[xkey]):.1f}" cy="{Y(q["beyond_typical_pct"]):.1f}" r="6" fill="{c}" '
                 f'opacity="0.85"><title>{esc(q["scene_name"])}: {xfmt(q[xkey])}, '
                 f'{fmt(q["beyond_typical_pct"], 3)}</title></circle>')
        o.append(f'<text class="sublab" x="{X(q[xkey]) + 9:.1f}" y="{Y(q["beyond_typical_pct"]) + 4:.1f}">'
                 f'{esc(q["scene_name"])}</text>')
    o.append('</svg>')
    return '\n'.join(o)


def main():
    R = load_rows()
    scenes = R['scenes']
    base = R['baselines']
    base_mean = np.mean([b['log_loss'] for b in base])
    n_train, n_hold = base[0]['train_games'], base[0]['holdout_games']
    by = {s['scene']: s for s in scenes}
    fp, sf, chi, pdx = by['fpkql'], by['sf'], by['chi'], by['kqpdx']
    dots = {}
    for s in R['scene_seeds']:
        dots.setdefault(s['scene'], []).append(s['help_pct'])

    scenes_sorted = sorted(scenes, key=lambda s: -s['help_pct'])
    for s in scenes_sorted:
        s['games_lab'] = f"{s['train_games']:,} games · {s['seeds']} runs"
    chart_scenes = bar_chart(scenes_sorted, 'help_pct', 'scene_name', se_key='se_pct', dots=dots,
                             tick_key='typical_help_pct', lo=-0.15, hi=0.2, step=0.05, sub_key='games_lab')

    # The yardstick is itself an average of noisy random drops; fold its error in.
    rd = R['random_drop'][1:]
    yard_se = float(np.mean([r['help_sd_pct'] / np.sqrt(r['seeds']) for r in rd]))
    for s in scenes:
        s['beyond_se'] = float(np.hypot(s['se_pct'], yard_se))
    beyond = sorted(scenes, key=lambda s: -s['beyond_typical_pct'])
    for s in beyond:
        s['typ_lab'] = f"typical: {fmt(s['typical_help_pct'])}"
    chart_beyond = bar_chart(beyond, 'beyond_typical_pct', 'scene_name', se_key='beyond_se',
                             lo=-0.15, hi=0.1, step=0.05, sub_key='typ_lab')

    chart_split = own_vs_other([sf, chi, pdx, fp])

    cabs = R['fpkql_cabinets']
    for c in cabs:
        c['games_lab'] = f"{c['train_games']:,} games"
    groups = [('all', 'Removing all of FPKQL'), ('all but one', 'Removing FPKQL but keeping one cabinet'),
              ('one cabinet', 'Removing one cabinet only')]
    cab_charts = ''.join(
        f'<h3>{t}</h3>' + bar_chart(sorted([c for c in cabs if c['kind'] == k], key=lambda c: -c['help_pct']),
                                    'help_pct', 'label', se_key='se_pct', lo=-0.15, hi=0.1, step=0.05,
                                    sub_key='games_lab')
        for k, t in groups)

    metrics = [('qf_pass_rate', 'Share of games passing the quality filter'),
               ('quality_pct', 'Median quality rank of passing games (percentile)'),
               ('logins_mean', 'Logged-in players per game'),
               ('full_10p', 'Share of games with all 10 players')]
    corr_rows = ''
    for k, nm in metrics:
        ok = [s for s in scenes if s[k] is not None]
        rho, p = spearmanr([s[k] for s in ok], [s['beyond_typical_pct'] for s in ok])
        corr_rows += f'<tr><td>{esc(nm)}</td><td>{rho:+.2f}</td><td>{p:.2f}</td></tr>'
    chart_quality = scatter(scenes, 'qf_pass_rate', 'Share of the scene\'s games that pass the quality filter',
                            lambda v: f'{v * 100:.0f}%')

    table = ''.join(
        f'<tr><td>{esc(s["scene_name"])}</td><td>{s["train_games"]:,}</td><td>{s["holdout_games"]}</td>'
        f'<td style="color:{color(s["help_pct"], s["se_pct"])}">{fmt(s["help_pct"], 3)}</td>'
        f'<td>{fmt(s["typical_help_pct"], 3)}</td>'
        f'<td style="color:{color(s["beyond_typical_pct"], s["beyond_se"])}">{fmt(s["beyond_typical_pct"], 3)}</td>'
        f'<td>±{s["se_pct"]:.3f}%</td><td>{fmt(s["own_tourney_pct"])}</td><td>{fmt(s["other_tourney_pct"])}</td>'
        f'<td>{s["qf_pass_rate"] * 100:.0f}%</td><td>{s["quality_pct"]:.0f}</td></tr>'
        for s in scenes_sorted)

    rand_txt = ', '.join(f"{r['games_dropped']:,} games: {fmt(r['help_pct'], 3)} (±{r['help_sd_pct']:.3f}% per run)"
                         for r in rd)

    page = TEMPLATE.format(
        n_train=f'{n_train:,}', n_hold=n_hold, base_mean=f'{base_mean:.4f}',
        fp_games=f"{fp['train_games']:,}", fp_all=f"{fp['n_all']:,}", fp_share=f"{fp['train_games'] / n_train * 100:.0f}",
        fp_help=fmt(fp['help_pct'], 3), fp_typ=fmt(fp['typical_help_pct'], 3), fp_beyond=fmt(fp['beyond_typical_pct'], 3),
        fp_own=fmt(fp['own_tourney_pct']), fp_other=fmt(fp['other_tourney_pct']),
        fp_pass=f"{fp['qf_pass_rate'] * 100:.0f}", sf_pass=f"{sf['qf_pass_rate'] * 100:.0f}",
        fp_q=f"{fp['quality_pct']:.0f}", sf_q=f"{sf['quality_pct']:.0f}",
        sf_help=fmt(sf['help_pct'], 3), chi_help=fmt(chi['help_pct'], 3), pdx_help=fmt(pdx['help_pct'], 3),
        pdx_typ=fmt(pdx['typical_help_pct'], 3), pdx_own=fmt(pdx['own_tourney_pct']),
        chart_scenes=chart_scenes, chart_beyond=chart_beyond, chart_split=chart_split,
        cab_charts=cab_charts, chart_quality=chart_quality, corr_rows=corr_rows, table=table,
        rand_txt=rand_txt, fp_seeds=', '.join(f'{v:+.3f}%' for v in dots['fpkql']),
    )
    with open(OUT, 'w') as f:
        f.write(page)
    print('wrote', OUT)


TEMPLATE = r'''<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Which scenes' games make tournament predictions better? — KQuity</title>
<style>
:root {{ color-scheme:light dark;
  --plane:#f9f9f7; --surface:#fcfcfb; --ink:#0b0b0b; --ink2:#52514e; --mut:#898781;
  --line:#e1e0d9; --axis:#9a998f; --ring:rgba(11,11,11,.10);
  --up:#0ca30c; --down:#d03b3b; --noise:#a9a8a0; }}
@media (prefers-color-scheme: dark) {{ :root {{
  --plane:#0d0d0d; --surface:#1a1a19; --ink:#fff; --ink2:#c3c2b7; --mut:#898781;
  --line:#2c2c2a; --axis:#6a6964; --ring:rgba(255,255,255,.10);
  --up:#2fbf2f; --down:#e06767; --noise:#5f5e59; }} }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--plane); color:var(--ink);
  font-family:system-ui,-apple-system,"Segoe UI",sans-serif; line-height:1.55; }}
.wrap {{ max-width:860px; margin:0 auto; padding:40px 22px 80px; }}
h1 {{ font-size:28px; margin:0 0 8px; letter-spacing:-.01em; line-height:1.2; }}
h2 {{ font-size:20px; margin:48px 0 6px; letter-spacing:-.01em; }}
h3 {{ font-size:15px; margin:22px 0 2px; color:var(--ink2); }}
p, li {{ max-width:72ch; }}
.lede {{ color:var(--ink2); font-size:17px; }}
.toc {{ font-size:14px; color:var(--mut); margin:18px 0 0; }}
.toc a {{ color:var(--ink2); }}
.box {{ background:var(--surface); border:1px solid var(--ring); border-radius:12px; padding:14px 18px; margin:20px 0; }}
.box h3 {{ margin-top:0; color:var(--ink); }}
.panel {{ background:var(--surface); border:1px solid var(--ring); border-radius:12px; padding:12px 14px 6px; margin:14px 0; }}
.chart {{ width:100%; height:auto; display:block; font-size:12px; }}
.chart .grid {{ stroke:var(--line); }} .chart .zero {{ stroke:var(--axis); stroke-width:1.4; }}
.chart .tick {{ fill:var(--mut); font-size:11px; }} .chart .cap {{ fill:var(--ink2); font-size:12px; }}
.chart .lab {{ fill:var(--ink); font-size:13px; font-weight:600; }}
.chart .sublab {{ fill:var(--mut); font-size:10.5px; }}
.chart .val {{ fill:var(--ink2); font-size:12px; font-variant-numeric:tabular-nums; }}
.chart .err {{ stroke:var(--ink); stroke-width:1.3; opacity:.55; }}
.chart .dot {{ fill:var(--ink); opacity:.55; }}
.chart .typ {{ stroke:var(--ink); stroke-width:2; stroke-dasharray:3 2; opacity:.7; }}
.legend {{ font-size:12.5px; color:var(--ink2); display:flex; gap:18px; flex-wrap:wrap; margin:4px 0 8px; }}
.sw {{ display:inline-block; width:12px; height:12px; border-radius:3px; vertical-align:-1px; margin-right:5px; }}
.up {{ color:var(--up); font-weight:600; }} .down {{ color:var(--down); font-weight:600; }}
table {{ border-collapse:collapse; font-size:12.5px; width:100%; font-variant-numeric:tabular-nums; }}
th, td {{ padding:5px 7px; border-bottom:1px solid var(--line); text-align:right; white-space:nowrap; }}
th:first-child, td:first-child {{ text-align:left; }}
th {{ color:var(--ink2); font-weight:600; font-size:11.5px; vertical-align:bottom; white-space:normal; }}
.scroll {{ overflow-x:auto; }}
details {{ margin-top:16px; }} summary {{ cursor:pointer; font-weight:600; }}
code {{ font-size:12.5px; background:var(--surface); border:1px solid var(--ring); border-radius:4px; padding:0 4px; }}
.meta {{ color:var(--mut); font-size:13px; margin-top:40px; }}
</style></head><body><div class="wrap">

<h1>Which scenes' games make tournament predictions better?</h1>
<p class="lede">KQuity's win-probability model learns from about {n_train} games from scenes all over.
We retrained it with one scene's games removed at a time and checked how well it predicted
{n_hold} real tournament games. Most scenes' games help, or don't matter much. Chicago's and
San Francisco's help most. <b>FPKQL is the one scene whose games made tournament predictions worse.</b></p>

<p class="toc"><a href="#how-to-read">How to read this</a> · <a href="#by-scene">Scene by scene</a> ·
<a href="#fpkql">What's going on with FPKQL?</a> · <a href="#cabinets">FPKQL cabinet by cabinet</a> ·
<a href="#quality">Is it game quality?</a> · <a href="#what-next">What to do about it</a> ·
<a href="#all-scenes">All scenes table</a> · <a href="#method">For the technically curious</a></p>

<div class="box" id="how-to-read">
<h3>How to read the numbers</h3>
<p>Every number on this page answers one question: <b>how much better do a scene's games make the model's
tournament predictions?</b></p>
<ul>
<li><span class="up">+ green</span>: keeping these games makes predictions <b>better</b>. Removing them hurts.</li>
<li><span class="down">− red</span>: keeping these games makes predictions <b>worse</b>. Removing them helps.</li>
<li><span style="color:var(--noise);font-weight:600">gray</span>: too close to zero to tell apart from luck.</li>
</ul>
<p>The percent is the change in prediction error (log loss) on the tournament games. These effects are small:
the biggest is about a tenth of a percent. That's expected. Removing a few thousand games out of
{n_train} barely changes a model. What matters is which way they point and whether the direction holds
up when we repeat the experiment.</p>
<p><b>The "typical games" yardstick.</b> Throwing away <i>any</i> games costs the model a little, because it
has less to learn from. So we also removed the same number of randomly chosen games. A scene whose bar lands
right on that yardstick is about as useful as typical games. A bar far to the right is more useful than
typical. A bar to the left of zero is worse than having nothing.</p>
</div>

<h2 id="by-scene">Scene by scene</h2>
<p>Each bar is a scene's effect, averaged over repeated runs. Dots are the individual runs. The dashed tick is what
removing the same number of random games would cost, i.e. what "typical games" are worth. The whisker is the
uncertainty in the average.</p>
<div class="legend"><span><span class="sw" style="background:var(--up)"></span>clearly better</span>
<span><span class="sw" style="background:var(--down)"></span>clearly worse</span>
<span><span class="sw" style="background:var(--noise)"></span>within noise</span>
<span>┆ typical games of the same count</span></div>
<div class="panel">{chart_scenes}</div>
<ul>
<li><b>San Francisco ({sf_help}) and Chicago ({chi_help})</b> are the most useful scenes. Every repeat run agrees,
and both land past the typical-games yardstick: Chicago clearly, San Francisco probably.</li>
<li><b>Portland ({pdx_help})</b> helps by about as much as typical games ({pdx_typ}). Most of that is on Portland's
own tournaments ({pdx_own}).</li>
<li><b>FPKQL ({fp_help})</b> is the only scene clearly on the wrong side of zero. All five runs agree:
{fp_seeds}. Random games of the same count would be worth {fp_typ}.</li>
<li>Everyone else is within noise. Madison is consistently a bit positive, but no more than typical games.
Small scenes have only a few thousand games, too few for their effect to rise above the run-to-run noise.</li>
</ul>

<h3>Compared to typical games</h3>
<p>The same results with the yardstick subtracted: how much better or worse a scene's games are than the same
number of typical games. The whisker now also includes the noise in the yardstick itself. FPKQL ends up
{fp_beyond} relative to typical, the only clear outlier on the low side. Chicago is the clear outlier on the high side.</p>
<div class="panel">{chart_beyond}</div>

<h2 id="fpkql">What's going on with FPKQL?</h2>
<p>FPKQL has a lot of games on Hivemind: {fp_all}. Only {fp_pass}% pass the quality filter, but that is still
{fp_games} games, or {fp_share}% of all the training data. That is more than any other scene.</p>
<p>Split the tournament games into a scene's <i>own</i> tournaments and <i>everyone else's</i>, and the picture
gets clearer:</p>
<div class="panel">{chart_split}</div>
<p>FPKQL's games make predictions <span class="up">better</span> for FPKQL's own tournaments ({fp_own}) and
<span class="down">worse</span> for everyone else's ({fp_other}). San Francisco and Chicago help both.</p>
<p>The best guess: FPKQL plays a bit differently from other scenes. With that many games, the model learns
FPKQL's habits and applies them everywhere. That helps when predicting FPKQL and hurts when predicting other
tournaments.</p>

<h2 id="cabinets">FPKQL cabinet by cabinet</h2>
<p>Is one FPKQL cabinet the problem? We tried removing all of FPKQL, all of it except one cabinet, and one
cabinet at a time (5 runs each).</p>
<div class="panel">{cab_charts}</div>
<ul>
<li><b>No single cabinet is the culprit.</b> Removing any one cabinet on its own is within noise.</li>
<li><b>It takes most of FPKQL together.</b> Every "all except one" run recovers only part of the effect
of removing everything.</li>
<li><b>kqntx is the closest thing to a lead.</b> It's the most negative cabinet alone, and keeping it is the
one choice that erases the effect. Neither result is conclusive by itself.</li>
<li><b>kqagg helps FPKQL's own tournaments.</b> Most of FPKQL's tournament games were played there.</li>
</ul>

<h2 id="quality">Is it game quality?</h2>
<p>A natural guess is that FPKQL's games are just lower quality. The data says no.</p>
<p>The quality filter already throws out casual and incomplete games. FPKQL passes only {fp_pass}% of its games
against {sf_pass}% for San Francisco. But the FPKQL games that <i>do</i> pass rank about as high in quality as
San Francisco's: median percentile {fp_q} for FPKQL vs {sf_q} for SF. FPKQL looks like a lot of casual play
plus a strong competitive core, and the filter already separates the two.</p>
<p>Across all 18 scenes, no quality measure predicts which scenes help. Rank correlation with "better than typical"
(1 = perfect, 0 = none; p below 0.05 would suggest a real pattern):</p>
<div class="panel"><table><tr><th>Scene quality measure</th><th>Correlation</th><th>p</th></tr>{corr_rows}</table></div>
<div class="panel">{chart_quality}</div>
<p><b>So per-scene quality isn't a useful knob.</b> What matters is <i>which</i> scene and <i>how much</i> of it.</p>

<h2 id="what-next">What to do about it</h2>
<ul>
<li><b>Don't drop FPKQL.</b> Its games help FPKQL's own tournaments, and the overall effect is small.</li>
<li><b>Cap or down-weight it instead.</b> FPKQL makes up about {fp_share}% of training data because it has so many
games. Limiting any one scene's share of the training data should keep the local benefit and remove most of the cost.</li>
<li><b>More SF/Chicago-style data would help most.</b> These scenes are the most useful per game.</li>
</ul>

<h2 id="all-scenes">All scenes</h2>
<div class="panel scroll"><table>
<tr><th>Scene</th><th>Training games</th><th>Own tournament games</th><th>Effect</th><th>Typical games</th>
<th>vs typical</th><th>±</th><th>Own tourneys</th><th>Others' tourneys</th><th>Pass filter</th><th>Quality pct</th></tr>
{table}</table></div>
<p style="font-size:13px;color:var(--mut)">Effect and the other percents: + = the scene's games make tournament predictions
better. ± is one standard error of the average over runs. Colors in "vs typical" also count the yardstick's own noise.</p>

<details id="method"><summary>For the technically curious</summary>
<ul>
<li><b>Model:</b> the preferred KQuity recipe: LightGBM, 100 leaves / 100 trees, blue/gold symmetry
augmentation, states sampled with drop_prob 0.9, trained on all {n_train} quality-filtered games that aren't in the
holdout.</li>
<li><b>Test set:</b> the {n_hold} <code>late_tournament_games</code> holdout games. Baseline log loss {base_mean}.
An effect of +0.10% means removing the scene raises log loss by 0.10% of that, i.e. the scene's games lower it.</li>
<li><b>Paired runs:</b> each seed materializes the training pool once. The baseline and every ablation then
train on row subsets of the same LightGBM Dataset, with identical sampled states and bin edges, so the
difference isolates the removed games. 3 seeds per scene, 5 for FPKQL, SF, Chicago and Portland.</li>
<li><b>Typical-games yardstick:</b> random drops of 1–25% of games, 5 seeds each, interpolated by count.
Random drops are noisy themselves: {rand_txt}.</li>
<li><b>Own vs others' tournaments:</b> per-game holdout losses are saved, so each effect can be split into
tournament games played in the scene vs everywhere else.</li>
<li><b>Scenes:</b> game → cabinet from Hivemind's game table, cabinet → scene from the public Hivemind API.
Only scenes with at least 1,000 training games were tested.</li>
<li><b>Code and raw results:</b> <a href="https://github.com/rrenaud/KQuity/tree/main/scene_ablation">scene_ablation/</a>
(<a href="https://github.com/rrenaud/KQuity/blob/main/scene_ablation/README.md">technical write-up</a>).
This page is generated by <code>scene_ablation/html_writeup.py</code>.</li>
</ul>
</details>

<p class="meta"><a href="../">← KQuity home</a></p>
</div></body></html>
'''

if __name__ == '__main__':
    main()

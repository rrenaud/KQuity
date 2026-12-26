#!/usr/bin/env python3
"""summary.json + runs/ + history.json -> index.html (the sheet)."""
import glob, html, json, math
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; S = json.load(open(H / 'summary.json')); HI = json.load(open(H / 'history.json'))
R = [json.load(open(f)) for f in sorted(glob.glob(str(H / 'runs/*.json')))]
A, L, P, K, T = S['arms'], S['ladder'], S['pairs'], S['skill'], 'tourn'
ref = S['ref'][T]['game']; COIN = 1000 * math.log(2); board = COIN - ref; e = html.escape
f1 = lambda v: f'{v:.0f}' if abs(v) >= 9.95 else f'{abs(v):.1f}' if abs(v) < .05 else f'{v:.1f}'.replace('-', '−')
arm = lambda a, k=T: (A[a][k]['d'], A[a][k]['h'])            # + = worse than ref = what the thing is worth
neg = lambda t: (-t[0], t[1]); dd = lambda x: (x['d'], x['h'])
dbl = -L['1'][T]['next_doubling']['d']                       # value of the last doubling
nx = lambda i: neg(dd(L[str(i)][T]['next_doubling'])); sym = lambda i: neg(dd(L[str(i)][T]['gain']))
n_ = lambda i: f"{L[str(i)]['n']:,}"

# ---- the sheet: (group, label, (value, half-width) , note)
rows = [
 ('board', 'Everything on the board: coin flip → full model', (board, None), 'ln 2 = 693 mn down to %.0f' % ref),
 ('who', 'TrueSkill, all ten players known', neg(dd(K['tourn/known10'])), f"{K['tourn/known10']['n']:,} tournament games"),
 ('who', 'TrueSkill, any rated tournament game', neg(dd(K['tourn/rated'])), f"{K['tourn/rated']['n']:,} games, 5+ known seats or an inferred lineup"),
 ('who', 'TrueSkill, averaged over every tournament game', neg(arm('skill')), 'a little under half have no rating'),
 ('data', f'128× the games: {n_(7)} → {n_(0)}', (L['7'][T]['sym'] - L['0'][T]['sym'], A['n7'][T]['h']), 'seven doublings'),
 ('who', 'Memory of the last few games on the cabinet, no logins', (10.28, .69), 'from the log: GRU, 5-fold CV, per state'),
 ('data', f'Symmetry augmentation at {n_(7)} games', sym(7), ''),
 ('data', f'Doubling the games at {n_(5)}', nx(5), ''),
 ('model', 'Early-stopped LightGBM, not 100 leaves × 100 trees', arm('fixed100x100'), 'learning rate 0.05, 43 leaves'),
 ('model', 'Berry difficulty + game history, 52 → 60 features', arm('feat52'), ''),
 ('data', f'Doubling the games at {n_(1)}', nx(1), 'the last doubling we have'),
 ('model', 'Berry difficulty alone, 52 → 54 features', neg(dd(P['berry_no_hist'][T])), ''),
 ('model', 'Game history alone, 54 → 60 features', arm('loo_hist_all'), ''),
 ('model', 'CatBoost instead of LightGBM', neg(arm('catboost')), ''),
 ('data', f'Symmetry augmentation at {n_(0)} games', arm('nosym'), ''),
 ('data', 'Quality filter, same number of games', arm('unfiltered'), 'tournament play only; it costs on casual games'),
 ('model', f"Averaging {S['blend']['lgb_seeds/tourn']['models']} LightGBM seeds", neg(dd(S['blend']['lgb_seeds/tourn'])), ''),
 ('data', 'Doubling states per game, 5% → 10%', arm('keep0.05'), 'half the rows, same games'),
 ('data', 'Doubling states per game, 10% → 20%', neg(arm('keep0.2')), ''),
 ('model', 'Averaging P over the colour-swapped state at inference', neg(dd(P['tta_ref'][T])), 'model already trained with augmentation'),
]
_g = json.load(open(H / 'gru_blend.json'))['cb+gru+aux']['d_all']
rows.append(('model', 'Averaging a GRU into CatBoost', (-_g[3], _g[4]), '5-fold CV on 211,896 mostly non-tournament games'))
rows.sort(key=lambda r: -r[2][0])
LO, HIx = math.log10(.1), math.log10(250)
X = lambda v: 100 * (math.log10(max(v, .1)) - LO) / (HIx - LO)
ticks = [.1, .3, 1, 3, 10, 30, 100]
GN = dict(board='The board', who='Who is playing', data='Data', model='Features and model')
def sheet_row(g, lab, v, note):
    d, h = v; lo, hi = (d - h, d + h) if h else (d, d)
    ci = f'<i class="ci" style="left:{X(lo):.2f}%;width:{max(X(hi)-X(lo),0):.2f}%"></i>' if h else ''
    tip = f'{lab}: {d:.2f} mn' + (f' [{lo:.2f}, {hi:.2f}]' if h else '')
    unc = ' unsure' if h and lo <= 0 else ''
    return (f'<div class="row g-{g}{unc}" data-tip="{e(tip)}" tabindex="0"><div class="lab">{e(lab)}{f"<small>{e(note)}</small>" if note else ""}</div>'
            f'<div class="val">{f1(d)}</div>'
            f'<div class="trk">{"".join(f"<b style=left:{X(t):.2f}%></b>" for t in ticks)}{ci}<u style="left:{X(d):.2f}%"></u></div></div>')
sheet = ''.join(sheet_row(*r) for r in rows)
axis = '<div class="row head"><div class="lab">Change</div><div class="val">mn</div><div class="trk">' + ''.join(f'<span style="left:{X(t):.2f}%">{t:g}</span>' for t in ticks) + '</div></div>'

# ---- feature groups
GB = json.load(open(H / 'gru_blend.json'))
FG = [('military', 'Military: wings and speed', 'part of Workers'), ('berries_all', 'Berries in the hive', 'raw and difficulty-adjusted counts'), ('workers_all', 'Workers', 'wings, speed, carried berries, bot flags'), ('eggs', 'Queen lives', 'eggs left, per team'),
      ('snail_pos', 'Snail position', ''), ('speed_all', 'Speed on workers', 'part of Workers'), ('gates', 'Gate control', ''), ('wings_all', 'Wings on workers', 'part of Workers'),
      ('hist_all', 'Recent history', 'kills and upgrades lost, last ~90 s'), ('berries_adj', 'Berry difficulty', 'given the raw count'), ('carrying_berry', 'Who carries a berry', 'part of Workers'),
      ('snail_vel', 'Snail velocity', ''), ('map', 'Which map', ''), ('berries_left', 'Berries left on the map', ''), ('berries_raw', 'Raw berry count', 'given the adjusted count'), ('bots', 'Bot flags', '')]
FG = sorted(FG, key=lambda x: -A['loo_' + x[0]][T]['d']); alone = lambda k: COIN - A['only_' + k]['abs'][T]
MX = 5 * math.ceil(max([alone(k) for k, *_ in FG] + [A['loo_' + k][T]['d'] for k, *_ in FG]) / 5)
def fg_row(k, lab, note):
    d, h = arm('loo_' + k); a = alone(k); a = 0. if abs(a) < .005 else a
    bar = lambda v, c, t: f'<div class="bar" data-tip="{e(t)}" tabindex="0"><s class="{c}" style="width:{max(v,0)/MX*86:.2f}%"></s><em>{f1(v)}</em></div>'
    return f'<div class="fg"><div class="lab">{e(lab)}{f"<small>{e(note)}</small>" if note else ""}</div>{bar(a, "s1", f"{lab} alone: {a:.2f} mn better than a coin flip")}{bar(d, "s2", f"{lab} removed: {d:.2f} ± {h:.2f} mn worse")}</div>'
fg = ''.join(fg_row(*x) for x in FG)

MP = S['maps']; mk = list(MP); MR = [('berries_all', 'Berries in the hive'), ('berries_adj', 'Berry difficulty only'), ('eggs', 'Queen lives'), ('workers_all', 'Workers'), ('military', 'Military: wings and speed'), ('snail_pos', 'Snail position'), ('gates', 'Gate control')]
mapt = '<tr><td>Games that end on berries</td>' + ''.join(f"<td>{100*MP[x]['berry_end']:.0f}%</td>" for x in mk) + '</tr>' + ''.join(f'<tr><td>{l}</td>' + ''.join(f"<td>{f1(MP[x]['loo_'+k]['d'])} <span class=\"pm\">± {f1(MP[x]['loo_'+k]['h'])}</span></td>" for x in mk) + '</tr>' for k, l in MR)
# ---- ladder chart
def curve(suf):
    out = []
    for i in range(7, -1, -1):
        a = ('ref' if i == 0 else f'n{i}') if not suf else ('nosym' if i == 0 else f'n{i}_nosym')
        v = [r['eval'][T]['game_mn'] for r in R if r['arm'] == a]; out.append((L[str(i)]['n'], np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0))
    return out
W_, H_, ml, mr, mt, mb = 720, 330, 46, 150, 14, 40; c1, c0 = curve(''), curve('n')
ymin, ymax = 500, 5 * math.ceil(max(m + s for _, m, s in c0) / 5); lx = lambda n: ml + (math.log2(n) - math.log2(c1[0][0])) / 7 * (W_ - ml - mr); ly = lambda v: mt + (ymax - v) / (ymax - ymin) * (H_ - mt - mb)
g = ''.join(f'<line class="grid" x1="{ml}" x2="{W_-mr}" y1="{ly(v):.1f}" y2="{ly(v):.1f}"/><text x="{ml-8}" y="{ly(v)+4:.1f}" text-anchor="end">{v}</text>' for v in range(ymin, ymax + 1, 10))
kf = lambda n: f'{n/1000:.1f}K' if n < 10000 else f'{n/1000:.0f}K'
g += ''.join(f'<text x="{lx(n):.1f}" y="{H_-18}" text-anchor="middle">{kf(n)}</text>' for n, *_ in c1) + f'<text x="{(ml+W_-mr)/2}" y="{H_-2}" text-anchor="middle">training games</text>'
for c, cl, nm in ((c0, 's2', 'No augmentation'), (c1, 's1', 'Augmented')):
    up = ' '.join(f'{lx(n):.1f},{ly(m+s):.1f}' for n, m, s in c); dn = ' '.join(f'{lx(n):.1f},{ly(m-s):.1f}' for n, m, s in reversed(c))
    g += f'<polygon class="band {cl}" points="{up} {dn}"/><polyline class="ln {cl}" points="{" ".join(f"{lx(n):.1f},{ly(m):.1f}" for n, m, _ in c)}"/>'
    g += ''.join(f'<g data-tip="{nm}, {n:,} games: {m:.1f} mn (seed SD {s:.1f})" tabindex="0"><circle class="hit" cx="{lx(n):.1f}" cy="{ly(m):.1f}" r="13"/><circle class="dot {cl}" cx="{lx(n):.1f}" cy="{ly(m):.1f}" r="4.5"/></g>' for n, m, s in c)
    y = ly(c[-1][1]) + (-8 if cl == 's2' else 16); g += f'<text class="end" x="{lx(c[-1][0])+12:.1f}" y="{y:.1f}">{nm} {c[-1][1]:.1f}</text>'
pm = lambda t: f'{t[0]:.1f} <span class="pm">± {t[1]:.1f}</span>'
lad = ''.join(f"<tr><td>{n_(i)}</td><td>{L[str(i)][T]['sym']:.1f}</td><td>{pm(nx(i)) if i else '–'}</td><td>{pm(sym(i))}</td></tr>" for i in range(7, -1, -1))

# ---- skill
def sk(k, lab):
    v = K[k]; return f"<tr><td>{lab}</td><td>{v['n']:,}</td><td>{v['pregame_only']:.0f}</td><td>{v['ref']:.0f}</td><td>{v['ref']+v['d']:.0f}</td><td>{pm(neg(dd(v)))}</td></tr>"
skt = sk('tourn/known10', 'Tournament, all 10 known') + sk('tourn/known5-9', 'Tournament, 5–9 known') + sk('competitive/known10', 'Other competitive, all 10 known') + sk('competitive/known5-9', 'Other competitive, 5–9 known')
bl = ['0–30 s', '30–60 s', '60–90 s', '90–120 s', '2–3 min', '3–5 min', '5 min +']; cr, cs = S['clock']['ref/tourn'], S['clock']['skill/tourn']
clk = ''.join(f'<tr><td>{b}</td><td>{100*w:.0f}%</td><td>{a:.0f}</td><td>{a-c:.0f}</td></tr>' for b, w, a, c in zip(bl, S['clock_share'], cr, cs))

# ---- noise
N = S['noise']; ps = N['paired_sd']; r2 = lambda x: f'{float(f"{x:.2g}"):,.0f}' if x < 1e4 else f'{round(x, -2):,.0f}'
need = lambda sd, d=1: r2((1.96 * sd / d) ** 2)               # games for a 95% half-width of d mn, games independent
deff = A['skill'][T]['se_games'] ** 2 * A['skill'][T]['n'] / ps['skill'] ** 2   # cabinet-day clustering of the TrueSkill gain
noi = ''.join(f'<tr><td>{a}</td><td>{sd:.0f}</td><td>{f1(d) if d else "–"}</td><td>{need(sd, d) if d else "–"}</td><td>{need(sd)}</td></tr>' for a, sd, d in (('Same recipe, new seed', N['reseed_sd'], 0), ('LightGBM → CatBoost', ps['catboost'], -arm('catboost')[0]), ('Drop the history columns', ps['loo_hist_all'], arm('loo_hist_all')[0]), ('Drop berry difficulty', ps['loo_berries_adj'], arm('loo_berries_adj')[0]), ('Add TrueSkill', ps['skill'], -arm('skill')[0]), ('Two unpaired evaluations', N['abs_sd'][T] * 2 ** .5, 0)))

# ---- inventory
def iv(h):
    d = -h['d']; c = f"[{-h['hi']:.1f}, {-h['lo']:.1f}]" if 'lo' in h else f"± {1.96*h['se']:.1f}" if 'se' in h else ''
    lo = -h['hi'] if 'lo' in h else d - 1.96 * h.get('se', 0); hi = -h['lo'] if 'lo' in h else d + 1.96 * h.get('se', 0)
    has = 'lo' in h or 'se' in h; v = 'unclear' if (has and lo <= 0 <= hi) or abs(d) < .15 else 'better' if d > 0 else 'worse'
    if not has and abs(d) < 1 and v != 'unclear': v = 'unclear'
    return f'<tr><td>{e(h["change"])}</td><td class="n">{"+" if d > 0 else "−"}{abs(d):.1f}</td><td class="n pm">{c.replace("-", "−")}</td><td><span class="tag {v}">{v}</span></td><td>{e(h["yard"])}</td><td><code>{e(h["src"])}</code></td></tr>'
inv = ''
for gn in dict.fromkeys(h['group'] for h in HI):
    inv += f'<tr class="grp"><th colspan="6">{gn}</th></tr>' + ''.join(iv(h) for h in sorted((h for h in HI if h['group'] == gn), key=lambda h: h['d']))
med = lambda a: float(np.median(A[a]['fit_s'])) if a in A else float(np.median([r['fit_seconds'] for r in R if r['arm'] == a]))
ctx = dict(sksd=f"{ps['skill']:.0f}", skall=f1(-arm('skill')[0]), skn=need(ps['skill'], arm('skill')[0]), skn_real=r2(deff * (1.96 * ps['skill'] / arm('skill')[0]) ** 2), deff=f'{deff:.1f}', mapt=mapt, refbit=f'{ref/COIN:.3f}', boardbit=f'{board/COIN:.2f}', btw=f"{MP['twilight']['loo_berries_all']['d']:.0f}", bday=f"{MP['day']['loo_berries_all']['d']:.0f}", mil=f1(arm('loo_military')[0]), carry=f1(arm('loo_carrying_berry')[0]), bots=f1(max(arm('loo_bots')[0],0)), blend=f1(-_g[0]), blendg=f1(-_g[3]), sheet=axis + sheet, fg=fg, chart=g, W=W_, H=H_, lad=lad, skt=skt, clk=clk, noi=noi, inv=inv, ref=f'{ref:.0f}', board=f'{board:.0f}', dbl=f'{dbl:.1f}',
    legend=''.join(f'<span class="g-{k}"><u></u>{v}</span>' for k, v in GN.items()), acc=f"{100*S['ref'][T]['acc']:.0f}", mult=f'{math.exp(ref/-1000)*100:.0f}',
    berryloo=f1(arm('loo_berries_all')[0]), eggloo=f1(arm('loo_eggs')[0]), rawloo=f1(arm('loo_berries_raw')[0]), adjloo=f1(arm('loo_berries_adj')[0]), histalone=f1(alone('hist_all')), histloo=f1(arm('loo_hist_all')[0]), gatealone=f1(alone('gates')), gateloo=f1(arm('loo_gates')[0]), workalone=f1(alone('workers_all')), workloo=f1(arm('loo_workers_all')[0]),
    abs_se=f"{N['abs_sd'][T]/10168**.5:.1f}", abs_se693=f"{N['abs_sd'][T]/693**.5:.0f}", seedspread=f"{max(N['ref_seed_means'][T])-min(N['ref_seed_means'][T]):.1f}", unfc=f1(-arm('unfiltered', 'casual')[0]), unft=f1(arm('unfiltered')[0]),
    hidden=f"{P['skill_hidden'][T]['d']:.1f}", halfstates=f1(arm('keep0.05')[0]), sk10=f1(-K['tourn/known10']['d']), skr=f1(-K['tourn/rated']['d']), skdbl=f"{-K['tourn/known10']['d']/dbl:.0f}", late=f1(48), sym0=f1(sym(0)[0]), sym7=f1(sym(7)[0]), hist52=f1(arm('feat52')[0]),
    t_lgb=f"{med('ref'):.0f}", t_cat=f"{med('catboost')/60:.0f}", n0=n_(0), n1=n_(1), n7=n_(7), half_new=f"{abs(P['new_vs_random_half'][T]['d']):.1f} ± {P['new_vs_random_half'][T]['h']:.1f}", runs=len(R), sk0=f'{cr[0]-cs[0]:.0f}', sk5=f'{cr[5]-cs[5]:.0f}')
t = (H / 'template.html').read_text()
for k, v in ctx.items(): t = t.replace('{{' + k + '}}', str(v))
assert '{{' not in t, t[t.index('{{'):][:60]
(H / 'index.html').write_text(t)
for r in rows: print(f'{r[2][0]:7.2f} ±{(r[2][1] or 0):.2f}  {r[2][0]/dbl:6.1f}x2  {r[1]}')
for k, l, _ in FG: print(f"{l:26s} alone {alone(k):6.2f}  loo {arm('loo_'+k)[0]:6.2f} ±{arm('loo_'+k)[1]:.2f}")

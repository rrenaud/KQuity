#!/usr/bin/env python3
"""summary.json + runs/ + history.json -> index.html (the sheet)."""
import glob, html, json, math
from pathlib import Path
import numpy as np
from run import G as COLS                                      # feature columns of each ablation group
H = Path(__file__).resolve().parent; S = json.load(open(H / 'summary.json')); HI = json.load(open(H / 'history.json'))
R = [json.load(open(f)) for f in sorted(glob.glob(str(H / 'runs/*.json')))]   # absent off the machine that ran them:
N_RUNS = len(R) or S['n_runs']                                                # then use what analyze.py stored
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
 ('data', f'128× the games: {n_(7)} → {n_(0)}', dd(S['x128'][T]), 'seven doublings'),
 ('data', f'Symmetry augmentation at {n_(7)} games', sym(7), ''),
 ('data', f'Doubling the games at {n_(5)}', nx(5), 'the third of the seven'),
 ('model', 'Early-stopped LightGBM, not 100 leaves × 100 trees', arm('fixed100x100'), 'learning rate 0.05, 43 leaves'),
 ('model', 'Berry difficulty + game history, 52 → 60 features', arm('feat52'), ''),
 ('data', f'Doubling the games at {n_(1)}', nx(1), 'the last of the seven'),
 ('model', 'Berry difficulty alone, 52 → 54 features', neg(dd(P['berry_no_hist'][T])), ''),
 ('model', 'Game history alone, 54 → 60 features', arm('loo_hist_all'), 'on top of berry difficulty'),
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
NG = json.load(open(H / 'new_gru_causal.json')); ng = lambda k, s='tourn': (-NG['pairs'][k][s]['d'], NG['pairs'][k][s]['h'])   # the session-memory GRU, trained before 2026-01-16, scored after; new_gru.json is the older random split
rows += [('model', 'New GRU instead of CatBoost-60', ng('new_vs_cb60'), 'the GRU alone ties CatBoost; the three additions below, in this order, make the difference†'),
         ('who', 'Memory of the last few games on the cabinet', ng('memory'), 'first; no logins needed†'),
         ('who', 'Ridge player strength', ng('ridge'), 'second, on top of memory†'),
         ('who', 'Each player’s past stats', ng('stats'), 'from earlier games only†'),
         ('who', 'A fitted term per player', ng('ridge_id_only'), 'on top of past stats†'),
         ('who', 'Attention across the ten seats’ stats', ng('attention'), 'third, on top of both†')]
OC = json.load(open(H / 'online_cost.json')); oc = lambda k, s='tourn': (-OC['pairs'][k][s]['d'], OC['pairs'][k][s]['h'])   # player/team/session inputs from earlier games only, same test games before and after
rows.append(('who', 'Making the GRU’s player and team inputs causal', oc('causal'), 'a cost, not a fourth part: the ' + f"{ng('new_vs_cb60')[0]:.0f}" + ' above already uses only the past‡'))
AX = json.load(open(H / 'gru_aux_cv.json'))['pairs']['aux']; ax = lambda s='tourn': (-AX[s]['d'], AX[s]['h'])   # state_seq/aux_losses_cv.md
rows.append(('model', 'Auxiliary losses: next event, players’ next intents, how the game ends', ax(), f"already in the new GRU; 5-fold CV, {AX['tourn']['n']:,} tournament games, 2 seeds"))
# rows that are parts of another row, in build-up order: they sit under it, indented
find = lambda t: next(r for r in rows if r[1].startswith(t)); KIDS = {
 'New GRU': ['Memory of', 'Ridge player', 'Attention across', 'Making the GRU', 'Auxiliary losses'], 'Ridge player': ['Each player’s', 'A fitted term'],
 '128×': [f'Doubling the games at {n_(5)}', f'Doubling the games at {n_(1)}'], 'Berry difficulty + game': ['Berry difficulty alone', 'Game history alone']}
part = {find(t)[1] for v in KIDS.values() for t in v}; DEPTH, order_ = {}, []
def place(r, d):
    DEPTH[r[1]] = d; order_.append(r)
    for k, v in KIDS.items():
        if r[1].startswith(k): [place(find(t), d + 1) for t in v]
for r in sorted((r for r in rows if r[1] not in part), key=lambda r: -r[2][0]): place(r, 0)
assert len(order_) == len(rows); rows = order_
as_ = lambda v: math.asinh(v / .5); LO, HIx = as_(-6), as_(250)   # log above ~1 mn on either side, linear through zero
X = lambda v: 100 * (as_(v) - LO) / (HIx - LO)
ticks = [-3, -1, 0, 1, 3, 10, 30, 100]; assert all(v[0] - (v[1] or 0) > -6 for _, _, v, _ in rows)
GN = dict(board='The board', who='Who is playing', data='Data', model='Features and model')
def sheet_row(g, lab, v, note):
    d, h = v; lo, hi = (d - h, d + h) if h else (d, d)
    ci = f'<i class="ci" style="left:{X(lo):.2f}%;width:{max(X(hi)-X(lo),0):.2f}%"></i>' if h else ''
    tip = (f'{lab}: {d:.2f} mn' + (f' [{lo:.2f}, {hi:.2f}]' if h else '')).replace('-', '−') if d < 0 else f'{lab}: {d:.2f} mn' + (f' [{lo:.2f}, {hi:.2f}]' if h else '')
    unc = ' unsure' if h and lo <= 0 <= hi else ''
    return (f'<div class="row g-{g}{unc}{" kid k%d" % DEPTH[lab] if DEPTH[lab] else ""}" data-tip="{e(tip)}" tabindex="0"><div class="lab">{e(lab)}{f"<small>{e(note)}</small>" if note else ""}</div>'
            f'<div class="val">{f1(d)}</div>'
            f'<div class="trk">{"".join(f"<b{'' if t else ' class=zero'} style=left:{X(t):.2f}%></b>" for t in ticks)}{ci}<u style="left:{X(d):.2f}%"></u></div></div>')
sheet = ''.join(sheet_row(*r) for r in rows)
axis = '<div class="row head"><div class="lab">Change</div><div class="val">mn</div><div class="trk">' + ''.join(f'<span style="left:{X(t):.2f}%">{f"{t:g}".replace("-", "−")}</span>' for t in ticks) + '</div></div>'

# ---- what the GRU additions are worth before and after the other one is in
cis_ = lambda t: f"{t[0]:.1f} mn, 95% interval {t[0]-t[1]:.1f} to {t[0]+t[1]:.1f}"
OV = [('Earlier games and player ratings', [('Memory of the last few games', 'memory', 'memory_given_strength', 'player strength'), ('Player strength (TrueSkill + past stats)', 'strength_no_memory', 'trueskill_stats', 'memory')]),
      ('Two ways to use player stats, both on top of memory', [('Ridge player strength', 'ridge', 'ridge_given_attention', 'seat attention'), ('Attention across the ten seats’ stats', 'attention_alone', 'attention', 'ridge player strength')])]
VW, VL, VR = 860, 290, 40; vx = lambda v: VL + v / 32 * (VW - VL - VR); VY = 20; ovs = ovt = ''
for ttl, rr in OV:
    ovs += f'<text class="end" x="0" y="{VY+6}">{e(ttl)}</text>'; VY += 34
    for lab, k0, k1, other in rr:
        (a, ah), (b, bh) = ng(k0), ng(k1); body = f'Without {other}: {cis_((a, ah))}\nOnce {other} is in: {cis_((b, bh))}'
        ovs += (f'<g class="ov" data-tip="{e(lab)}\n{e(body)}" tabindex="0" role="img" aria-label="{e(lab + ". " + body)}"><rect class="hit" x="0" y="{VY-20}" width="{VW}" height="42"/><text x="{VL-16}" y="{VY+4}" text-anchor="end" class="nm">{e(lab)}</text>'
                f'<path class="wh s2" d="M{vx(a-ah):.1f} {VY}H{vx(a+ah):.1f}"/><path class="wh s1" d="M{vx(max(b-bh,0)):.1f} {VY}H{vx(b+bh):.1f}"/><path class="drop" d="M{vx(a)-9:.1f} {VY}H{vx(b)+10:.1f}m6 -4l-6 4l6 4"/>'
                f'<circle class="dot s2" cx="{vx(a):.1f}" cy="{VY}" r="6"/><circle class="dot s1" cx="{vx(b):.1f}" cy="{VY}" r="6"/><text class="end" x="{vx(a):.1f}" y="{VY-11}" text-anchor="middle">{f1(a)}</text><text class="end" x="{vx(b):.1f}" y="{VY-11}" text-anchor="middle">{f1(b)}</text></g>')
        ovt += f'<tr><td>{e(lab)}</td><td>{e(other)}</td><td>{f1(a)} <span class="pm">± {f1(ah)}</span></td><td>{f1(b)} <span class="pm">± {f1(bh)}</span></td></tr>'; VY += 44
    VY += 6
VH = VY + 16; ovs = ''.join(f'<line class="grid" x1="{vx(v):.1f}" x2="{vx(v):.1f}" y1="34" y2="{VH-34}"/><text x="{vx(v):.1f}" y="{VH-16}" text-anchor="middle">{v}</text>' for v in (0, 10, 20, 30)) + f'<text x="{vx(16):.1f}" y="{VH-1}" text-anchor="middle">worth, mn</text>' + ovs

# ---- feature groups
# key: (label, family, what it is, label dx, dy, anchor)
FG = {
 'berries_all': ('Berries in the hive', 'berry', 'How many berries each team has scored, both the raw count and the count adjusted for how hard its open holes are.', 11, 4, 'start'),
 'berries_adj': ('Berry difficulty', 'berry', 'Berry count adjusted for how hard each open hole is to fill. Left out: the raw count stays in.', -11, 4, 'end'),
 'berries_raw': ('Raw berry count', 'berry', 'Berries scored, every hole counted the same. Left out: the difficulty-adjusted count stays in.', -11, 4, 'end'),
 'workers_all': ('Workers', 'work', 'Everything about the four workers on each team: wings, speed, carried berries and bot flags.', -11, 4, 'end'),
 'military': ('Military: wings and speed', 'work', 'Which workers have wings (warriors) and which have speed. Part of Workers.', -11, 4, 'end'),
 'speed_all': ('Speed on workers', 'work', 'Which workers have speed. Part of Workers.', 11, 4, 'start'),
 'wings_all': ('Wings on workers', 'work', 'Which workers are warriors. Part of Workers.', -11, 4, 'end'),
 'carrying_berry': ('Who carries a berry', 'work', 'Which workers are holding a berry. Part of Workers.', 11, 4, 'start'),
 'bots': ('Bot flags', 'work', 'Which workers are bots. Part of Workers.', -10, 4, 'end'),
 'eggs': ('Queen lives', 'other', 'Eggs left for each queen.', 0, -14, 'middle'),
 'snail_pos': ('Snail position', 'other', 'How far the snail is toward each goal.', 11, 4, 'start'),
 'snail_vel': ('Snail velocity', 'other', 'How fast the snail is moving, and which way.', 11, 4, 'start'),
 'gates': ('Gate control', 'other', 'Which team holds each warrior and speed gate.', -11, 4, 'end'),
 'hist_all': ('Recent history', 'other', 'For each team: upgrades lost lately, and seconds since it last killed a warrior and a queen.', 11, 4, 'start'),
 'map': ('Which map', 'other', 'Day, Night, Dusk or Twilight. Useless alone, since the maps are the same for both teams.', 11, 0, 'start'),
 'berries_left': ('Berries left on the map', 'other', 'Berries not yet used up. Useless alone, since both teams share them.', 4, 34, 'start'),
}
FAM = dict(berry=('Berries', 's2'), work=('Workers', 's1'), other=('Everything else', 's3'))
alone = lambda k: A['only_' + k]['alone']['d']; f1z = lambda v: f1(0. if abs(v) < .05 else v)
nf = lambda k: f"{len(COLS[k])} feature{'s' * (len(COLS[k]) > 1)}"
FO = sorted(FG, key=lambda k: -A['loo_' + k][T]['d'])
# scatter: x = worth alone (linear), y = cost to lose (asinh: linear near 0, log above ~1)
AW, AH, al, ar_, at, ab = 860, 520, 50, 14, 16, 46; X0, X1, Y0, Y1 = -10, 93, -.75, 52
ax = lambda v: al + (v - X0) / (X1 - X0) * (AW - al - ar_); ay = lambda v: at + (math.asinh(Y1) - math.asinh(v)) / (math.asinh(Y1) - math.asinh(Y0)) * (AH - at - ab)
ab_ = AH - ab; fgs = ''.join(f'<line class="grid{" zero" if v == 0 else ""}" x1="{al}" x2="{AW-ar_}" y1="{ay(v):.1f}" y2="{ay(v):.1f}"/><text x="{al-8}" y="{ay(v)+4:.1f}" text-anchor="end">{v}</text>' for v in (0, 1, 3, 10, 30))
fgs += ''.join(f'<line class="grid{" zero" if v == 0 else ""}" x1="{ax(v):.1f}" x2="{ax(v):.1f}" y1="{at}" y2="{ab_}"/><text x="{ax(v):.1f}" y="{ab_+18}" text-anchor="middle">{v}</text>' for v in range(0, 91, 20))
fgs += f'<text x="{(al+AW-ar_)/2}" y="{AH-4}" text-anchor="middle">worth on its own, mn better than a coin flip →</text><text transform="translate(12 {(at+ab_)/2}) rotate(-90)" text-anchor="middle">cost to leave out, mn →</text>'
fgs += '<polyline class="diag" points="' + ' '.join(f'{ax(v):.1f},{ay(v):.1f}' for v in [i / 4 for i in range(0, 201)]) + f'"/><text x="{ax(50)+8:.1f}" y="{ay(50)+5:.1f}">as costly to lose as it is worth alone</text>'
z1 = lambda v: f'{round(v, 1) + 0.:.1f}'.replace('-', '−'); cis = lambda t: f"{z1(t[0])} mn, 95% interval {z1(t[0]-t[1])} to {z1(t[0]+t[1])}"
def pt(k):
    lab, fam, desc, dx, dy, an = FG[k]; a = dd(A['only_' + k]['alone']); b = arm('loo_' + k); x, y, c = ax(a[0]), ay(b[0]), FAM[fam][1]
    lx_ = x + dx if an == 'middle' or abs(dy) > 9 else max(x + dx, ax(a[0] + a[1]) + 6) if an == 'start' else min(x + dx, ax(a[0] - a[1]) - 6)   # clear of the whisker
    body = f'{nf(k).capitalize()}. {desc}\nOn its own: {cis(a)}\nLeft out: {cis(b)}' + ('\nCould be no loss at all.' if b[0] - b[1] <= 0 else '')
    return (f'<g class="pt {c}{" unsure" if b[0]-b[1] <= 0 else ""}" data-x="{x:.1f}" data-y="{y:.1f}" data-h="{e(lab)}" data-tip="{e(body)}" tabindex="0" role="img" aria-label="{e(lab + ". " + body)}">'
            f'<path class="wh" d="M{ax(a[0]-a[1]):.1f} {y:.1f}H{ax(a[0]+a[1]):.1f}M{x:.1f} {ay(b[0]-b[1]):.1f}V{ay(b[0]+b[1]):.1f}"/><circle cx="{x:.1f}" cy="{y:.1f}" r="5.5"/><text x="{lx_:.1f}" y="{y+dy:.1f}" text-anchor="{an}">{e(lab)}</text></g>')
fgs += ''.join(pt(k) for k in reversed(FO))
fleg = ''.join(f'<span style="--c:var(--{c})"><u></u>{n}</span>' for n, c in FAM.values())
fgt = ''.join(f'<tr><td>{e(FG[k][0])}</td><td>{len(COLS[k])}</td>' + ''.join(f'<td>{f1z(t[0])} <span class="pm">± {f1(t[1])}</span></td>' for t in (dd(A['only_' + k]['alone']), arm('loo_' + k))) + '</tr>' for k in FO)

# ---- pairs left out together (pairs.py): what losing the row costs when the column is already gone
PJ = json.load(open(H / 'pairs.json')); PC = {}
for q in PJ['rows']: PC[q['a'], q['b']] = (q['a_given_b'], q); PC[q['b'], q['a']] = (q['b_given_a'], q)
PG = sorted(PJ['groups'], key=lambda k: -arm('loo_' + k)[0]); PS_ = {**{k: FG[k][0] for k in PG if k in FG}, 'snail_all': 'Snail'}; PH = {'berries_all': 'Berries', 'eggs': 'Queen lives', 'wings_all': 'Wings', 'speed_all': 'Speed', 'carrying_berry': 'Carried berries', 'gates': 'Gates', 'snail_all': 'Snail', 'hist_all': 'History'}
xmax = max(q['extra']['d'] for q in PJ['rows'])
def pc(a, b):
    if a == b: return '<td class="hc na"></td>'
    c, q = PC[a, b]; x = q['extra']; w = 55 * math.sqrt(abs(x['d']) / xmax); hue = 's1' if x['d'] > 0 else 'less'
    tip = f"{PH[a]}, once {PH[b].lower()} is gone\nCosts {cis((c['d'], c['h']))}\nWith everything else there: {f1z(arm('loo_' + a)[0])} mn\nDifference: {cis((x['d'], x['h']))}" + ('' if q['clear'] else '\nNot clearly different.')
    return f'<td class="hc{" conf" if q["clear"] else ""}" style="background:color-mix(in srgb,var(--{hue}) {w:.0f}%,var(--card))" data-tip="{e(tip)}" tabindex="0">{f1z(c["d"])}</td>'
pmx = '<thead><tr><th>Cost to lose, mn</th><th>nothing else gone</th>' + ''.join(f'<th>{PH[b]} gone</th>' for b in PG) + '</tr></thead><tbody>' + ''.join(f'<tr><td>{PH[a]}</td><td class="av">{f1z(arm("loo_" + a)[0])}</td>' + ''.join(pc(a, b) for b in PG) + '</tr>' for a in PG) + '</tbody>'
npair, nclear = len(PJ['rows']), sum(q['clear'] for q in PJ['rows'])
MP = S['maps']; mk = list(MP); MR = [('berries_all', 'All berry counts, raw and difficulty-adjusted'), ('berries_adj', 'Berry difficulty, keeping the raw count'), ('eggs', 'Queen lives'), ('workers_all', 'Workers'), ('military', 'Military: wings and speed'), ('snail_pos', 'Snail position'), ('gates', 'Gate control')]
mapt = '<tr><td>Games that end on berries</td><td></td>' + ''.join(f"<td>{100*MP[x]['berry_end']:.0f}%</td>" for x in mk) + '</tr>' + ''.join(f'<tr><td>{l}</td><td>{len(COLS[k])}</td>' + ''.join(f"<td>{f1(MP[x]['loo_'+k]['d'])} <span class=\"pm\">± {f1(MP[x]['loo_'+k]['h'])}</span></td>" for x in mk) + '</tr>' for k, l in MR)
# ---- which decisions depend on the map (interactions.py)
IX = json.load(open(next(H / f for f in ('interactions.json', 'interactions_quick.json') if (H / f).exists()))); IP, IW = IX['pops']['tourn'], IX['pops']['wide']; IR = {(r['a'], r['map']): r for r in IX['rows']}
IMAPS = IX['maps']; IN = {k: sum(v['n'] for v in IX['info'][k].values()) for k in IX['info']}; sgn = lambda v: ('+' if v > 0 else '−') + f'{abs(v):.1f}'
def heat_row(a):
    lab, _ = IX['dec'][a]; p, w = IP[a], IW[a]; o = f'<tr><td>{e(lab)}</td><td class="av">{f1z(p["mean"])}</td>'
    for i, m in enumerate(IMAPS):
        r = IR[a, m]; real = abs(r['dev']) > r['dev_h']; mix = min(78, 12 + 17 * math.sqrt(abs(r['dev']))) if real else 0
        tp = (f"Tournament: {f1z(p['effect'][i])} ± {f1(p['effect_h'][i])} mn here, {f1z(p['mean'])} on the average map\nDifference {sgn(r['dev'])} ± {f1(r['dev_h'])}\nOther competitive: difference {sgn(r['wdev'])} ± {f1(r['wdev_h'])}\n"
              + ('Found in tournament games and confirmed on the others.' if r['confirmed'] else 'Found in tournament games, not confirmed on the others.' if r['found'] else 'Could be chance, given how many cells there are.' if real else 'No clear difference from the average map.'))
        o += f'<td class="hc{" conf" if r["confirmed"] else ""}" tabindex="0" data-h="{e(lab)} on {m.capitalize()}" data-tip="{e(tp)}"' + (f' style="background:color-mix(in srgb,var(--{"more" if r["dev"] > 0 else "less"}) {mix:.0f}%,var(--card))"' if real else '') + f'>{("▲ " if r["dev"] > 0 else "▼ ") if real else ""}{f1z(p["effect"][i])}</td>'
    return o + '</tr>'
order = lambda kind: sorted((a for a in IX['dec'] if IX['dec'][a][1] == kind and a in IP and a in IW), key=lambda a: -max(abs(v) for v in IP[a]['dev']))
def heat(kind):
    return ''.join(heat_row(a) for a in order(kind))
heatmap = '<tr class="grp"><th colspan="6">Feature groups</th></tr>' + heat('feature') + '<tr class="grp"><th colspan="6">Other decisions</th></tr>' + heat('decision')
econ = ''.join(f'<td>{100*IX["info"]["tourn"][m]["econ"]:.0f}%</td>' for m in IMAPS); snl = ''.join(f'<td>{100*IX["info"]["tourn"][m]["snail"]:.0f}%</td>' for m in IMAPS)
# found cells, tournament vs the other games
FR = [r for r in IX['rows'] if r['found']]; FR.sort(key=lambda r: (not r['confirmed'], -abs(r['dev']))); XW, xl_, xr_, xt = 860, 250, 24, 26; XH = xt + 34 * len(FR) + 44; XM = math.asinh(45)
ixx = lambda v: xl_ + (math.asinh(max(-45, min(45, v))) + XM) / (2 * XM) * (XW - xl_ - xr_)
fch = ''.join(f'<line class="grid{" one" if v == 0 else ""}" x1="{ixx(v):.1f}" x2="{ixx(v):.1f}" y1="{xt-8}" y2="{XH-40}"/><text x="{ixx(v):.1f}" y="{XH-24}" text-anchor="middle">{sgn(v)[:-2] if v else 0}</text>' for v in (-30, -10, -3, -1, 0, 1, 3, 10, 30))
fch += f'<text x="{ixx(-1.2):.1f}" y="{XH-5}" text-anchor="end">← matters less on this map, mn</text><text x="{ixx(1.2):.1f}" y="{XH-5}">matters more on this map, mn →</text>'
for j, r in enumerate(FR):
    y = xt + 34 * j + 12; lab = f"{IX['dec'][r['a']][0]} · {r['map'].capitalize()}"
    fch += f'<g data-h="{e(lab)}" data-tip="Tournament: {sgn(r["dev"])} ± {f1(r["dev_h"])} mn\nOther competitive: {sgn(r["wdev"])} ± {f1(r["wdev_h"])} mn\n{"Confirmed" if r["confirmed"] else "Not confirmed"}" tabindex="0"><rect class="hit" x="0" y="{y-17}" width="{XW}" height="34"/><text class="{"end" if r["confirmed"] else ""}" x="{xl_-10}" y="{y+4}" text-anchor="end">{e(lab)}</text>'
    for d, h, c, dy in ((r['dev'], r['dev_h'], 's1', -5), (r['wdev'], r['wdev_h'], 's3', 6)):
        fch += f'<line class="ln {c}" x1="{ixx(d-h):.1f}" x2="{ixx(d+h):.1f}" y1="{y+dy}" y2="{y+dy}"/><circle class="dot {c}" cx="{ixx(d):.1f}" cy="{y+dy}" r="4.5"/>'
    fch += '</g>'
nconf = sum(r['confirmed'] for r in FR); idv = lambda a, m: sgn(IR[a, m]['dev']); ief = lambda a, m: f1(IR[a, m]['eff'])

# ---- ladder chart
curve = lambda suf: [(L[str(i)]['n'], L[str(i)][T][suf], L[str(i)][T]['sd_' + suf]) for i in range(7, -1, -1)]
W_, H_, ml, mr, mt, mb = 720, 330, 46, 150, 14, 40; c1, c0 = curve('sym'), curve('nosym')
ymin, ymax = 500, 5 * math.ceil(max(m + s for _, m, s in c0) / 5); lx = lambda n: ml + (math.log2(n) - math.log2(c1[0][0])) / 7 * (W_ - ml - mr); ly = lambda v: mt + (ymax - v) / (ymax - ymin) * (H_ - mt - mb)
g = ''.join(f'<line class="grid" x1="{ml}" x2="{W_-mr}" y1="{ly(v):.1f}" y2="{ly(v):.1f}"/><text x="{ml-8}" y="{ly(v)+4:.1f}" text-anchor="end">{v}</text>' for v in range(ymin, ymax + 1, 10))
kf = lambda n: f'{n/1000:.1f}K' if n < 10000 else f'{n/1000:.0f}K'
g += ''.join(f'<text x="{lx(n):.1f}" y="{H_-18}" text-anchor="middle">{kf(n)}</text>' for n, *_ in c1) + f'<text x="{(ml+W_-mr)/2}" y="{H_-5}" text-anchor="middle">training games</text>'
for c, cl, nm in ((c0, 's2', 'No augmentation'), (c1, 's1', 'Augmented')):
    up = ' '.join(f'{lx(n):.1f},{ly(m+s):.1f}' for n, m, s in c); dn = ' '.join(f'{lx(n):.1f},{ly(m-s):.1f}' for n, m, s in reversed(c))
    g += f'<polygon class="band {cl}" points="{up} {dn}"/><polyline class="ln {cl}" points="{" ".join(f"{lx(n):.1f},{ly(m):.1f}" for n, m, _ in c)}"/>'
    g += ''.join(f'<g data-tip="{nm}, {n:,} games: {m:.1f} mn (SD over runs {s:.1f})" tabindex="0"><circle class="hit" cx="{lx(n):.1f}" cy="{ly(m):.1f}" r="13"/><circle class="dot {cl}" cx="{lx(n):.1f}" cy="{ly(m):.1f}" r="4.5"/></g>' for n, m, s in c)
    y = ly(c[-1][1]) + (-8 if cl == 's2' else 16); g += f'<text class="end" x="{lx(c[-1][0])+12:.1f}" y="{y:.1f}">{nm} {c[-1][1]:.1f}</text>'
pm = lambda t: f'{t[0]:.1f} <span class="pm">± {t[1]:.1f}</span>'
RT = {k: [(L[str(i)]['n'], L[str(i)][k]['sym_vs_double']) for i in range(6, -1, -1)] for k in (T, 'wide')}
def lad_row(i):
    v, w = (L[str(i)][k].get('sym_vs_double') for k in (T, 'wide')); q = lambda v: f"{v['r']:.2f} <span class=\"pm\">[{v['lo']:.2f}, {v['hi']:.2f}]</span>" if v else '–'
    return f"<tr><td>{n_(i)}</td><td>{L[str(i)][T]['seeds']}</td><td>{L[str(i)][T]['sym']:.1f}</td><td>{pm((v['half'], v['half_h'])) if v else '–'}</td><td>{pm(sym(i))}</td><td>{q(v)}</td><td>{q(w)}</td></tr>"
lad = ''.join(lad_row(i) for i in range(7, -1, -1))
RW, RH, rt_, rb = 720, 300, 14, 40; RY0, RY1 = math.log2(.25), math.log2(2)
rx = lambda n: ml + (math.log2(n) - math.log2(RT[T][0][0])) / 6 * (RW - ml - mr); ry = lambda v: rt_ + (RY1 - math.log2(min(max(v, .25), 2))) / (RY1 - RY0) * (RH - rt_ - rb)
rch = ''.join(f'<line class="grid{" one" if v == 1 else ""}" x1="{ml}" x2="{RW-mr}" y1="{ry(v):.1f}" y2="{ry(v):.1f}"/><text x="{ml-8}" y="{ry(v)+4:.1f}" text-anchor="end">{v:g}×</text>' for v in (.25, .5, 1, 2))
rch += ''.join(f'<text x="{rx(n):.1f}" y="{RH-18}" text-anchor="middle">{kf(n)}</text>' for n, _ in RT[T]) + f'<text x="{(ml+RW-mr)/2}" y="{RH-5}" text-anchor="middle">training games before the ablation</text>'
for k, cl, nm in (('wide', 's3', 'Other competitive'), (T, 's1', 'Tournament')):
    c = RT[k]; up = ' '.join(f"{rx(n):.1f},{ry(v['hi']):.1f}" for n, v in c); dn = ' '.join(f"{rx(n):.1f},{ry(v['lo']):.1f}" for n, v in reversed(c))
    rch += f'<polygon class="band {cl}" points="{up} {dn}"/><polyline class="ln {cl}" points="{" ".join(f"{rx(n):.1f},{ry(v["r"]):.1f}" for n, v in c)}"/>'
for k, cl, nm in (('wide', 's3', 'Other competitive'), (T, 's1', 'Tournament')):
    for n, v in RT[k]:
        tp = f"No symmetry augmentation: {v['sym']:.1f} mn worse\nHalf the games: {v['half']:.1f} mn worse\nRatio: {v['r']:.2f}, 95% interval {v['lo']:.2f} to {v['hi']:.2f}"
        rch += f'<g data-h="{nm}, {n:,} games" data-tip="{e(tp)}" tabindex="0"><circle class="hit" cx="{rx(n):.1f}" cy="{ry(v["r"]):.1f}" r="11"/><circle class="dot {cl}" cx="{rx(n):.1f}" cy="{ry(v["r"]):.1f}" r="4.5"/></g>'
    n, v = RT[k][-1]; rch += f'<text class="end" x="{rx(n)+12:.1f}" y="{ry(v["r"])+4:.1f}">{nm} {v["r"]:.2f}</text>'

# ---- skill
def sk(v, lab):
    return f"<tr><td>{lab}</td><td>{v['n']:,}</td><td>{v['pregame_only']:.0f}</td><td>{v['ref']:.0f}</td><td>{v['ref']-v['w']:.0f}</td><td>{pm((v['w'], v['h']))}</td></tr>"
SW = S['skill_wide']; skt = ''.join(sk(dict(K['tourn/' + k], w=-K['tourn/' + k]['d']), 'Tournament, ' + l) for k, l in (('known10', 'all 10 known'), ('known5-9', '5–9 known')))
skt += ''.join(sk(dict(SW[k], w=SW[k]['d']), 'Other competitive, ' + l) for k, l in (('known10', 'all 10 known'), ('known5-9', '5–9 known')) if SW[k]['n'] >= 100)
bl = ['0–30 s', '30–60 s', '60–90 s', '90–120 s', '2–3 min', '3–5 min', '5 min +']; cr, cs = S['clock']['ref/tourn'], S['clock']['skill/tourn']
cw = S['clock_worth']; clk = ''.join(f'<tr><td>{b}</td><td>{100*w:.0f}%</td><td>{a:.0f}</td><td>{a-d:.0f}</td><td>{f1(d)} <span class="pm">± {f1(h)}</span></td></tr>' for b, w, a, d, h in zip(bl, S['clock_share'], cr, cw['d'], cw['h']))
# two lines, board only and board + rating; the labelled gap is what the rating is worth. Lines use the same three seeds.
CW, CH, cml, cmr, cmt, cmb = 860, 380, 46, 130, 22, 62
def gap_chart(labs, w_, xl, y0, y1, shares=True):
    n = len(labs); a_, d_, h_ = w_['ref'], w_['d'], w_['h']; c_ = [a - d for a, d in zip(a_, d_)]; st = (CW - cml - cmr - 70) / (n - 1)
    cx = lambda i: cml + 45 + i * st; cy = lambda v: cmt + (y1 - v) / (y1 - y0) * (CH - cmt - cmb)
    o = ''.join(f'<line class="grid" x1="{cml}" x2="{CW-cmr}" y1="{cy(v):.1f}" y2="{cy(v):.1f}"/><text x="{cml-8}" y="{cy(v)+4:.1f}" text-anchor="end">{v}</text>' for v in range(y0, y1 + 1, 50 if y1 - y0 < 400 else 100))
    o += f'<line class="grid coin" x1="{cml}" x2="{CW-cmr}" y1="{cy(COIN):.1f}" y2="{cy(COIN):.1f}"/><text x="{CW-cmr+8}" y="{cy(COIN)+4:.1f}">coin flip</text>'
    o += ''.join(f'<text class="end" x="{cx(i):.1f}" y="{CH-40}" text-anchor="middle">{b}</text>' + (f'<text x="{cx(i):.1f}" y="{CH-23}" text-anchor="middle">{100*w:.0f}% of states</text>' if shares else '') for i, (b, w) in enumerate(zip(labs, w_['share'])))
    o += f'<text x="{(cml+CW-cmr)/2}" y="{CH-(5 if shares else 18)}" text-anchor="middle">{xl}</text>'
    line = lambda v: ' '.join(f'{cx(i):.1f},{cy(x):.1f}' for i, x in enumerate(v))
    o += f'<polygon class="band s2" points="{line(a_)} {" ".join(reversed(line(c_).split()))}"/><polyline class="ln s1" points="{line(a_)}"/><polyline class="ln s2" points="{line(c_)}"/>'
    for i, (b, a, c, d, h) in enumerate(zip(labs, a_, c_, d_, h_)):
        tp = f'Board only: {a:.0f} mn\nBoard + rating: {c:.0f} mn\nRating worth: {cis((d, h))}'; steep = 0 < i < n - 1 and a_[i - 1] - a > 25
        o += (f'<g data-h="{b}{"" if shares else " of the game left"}" data-tip="{e(tp)}" tabindex="0"><rect class="hit" x="{cx(i)-st/2:.1f}" y="{cmt}" width="{st:.1f}" height="{CH-cmt-cmb}"/><circle class="dot s1" cx="{cx(i):.1f}" cy="{cy(a):.1f}" r="4.5"/><circle class="dot s2" cx="{cx(i):.1f}" cy="{cy(c):.1f}" r="4.5"/>'
              f'<text class="end" x="{cx(i) - 5*steep + (13 if i == n-1 else 0):.1f}" y="{cy(a)-(16 if i == n-1 else 12):.1f}" text-anchor="{"end" if i == n-1 else "start" if steep else "middle"}">{d:.0f} <tspan class="pmt">± {h:.0f}</tspan></text></g>')
    ya, yc = cy(a_[-1]) - 2, cy(c_[-1]) + 10
    return o + f'<text class="end" x="{cx(n-1)+14:.1f}" y="{ya:.1f}">Board only</text><text class="end" x="{cx(n-1)+14:.1f}" y="{max(yc, ya + 18):.1f}">Board + rating</text>'
cch = gap_chart(bl, cw, 'game clock', 450, 700)
lw = S['left_worth']; ll_ = [f'{100-10*i}–{90-10*i}%' for i in range(10)]
lch = gap_chart(ll_, lw, 'share of the game still to play', 100 * int(min(a - d for a, d in zip(lw['ref'], lw['d'])) // 100), 700, shares=False)
lwt = ''.join(f'<tr><td>{b}</td><td>{a:.0f}</td><td>{a-d:.0f}</td><td>{f1(d)} <span class="pm">± {f1(h)}</span></td></tr>' for b, a, d, h in zip(ll_, lw['ref'], lw['d'], lw['h']))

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
med = lambda a: (float(np.median(A[a]['fit_s'])) if a in A else float(np.median([r['fit_seconds'] for r in R if r['arm'] == a])) if R
                 else S[f'{a}_fit_s_median'])
pr = lambda a, b: f1z(PC[a, b][0]['d']); px = lambda a, b: f"{abs(PC[a, b][1]['extra']['d']):.1f} ± {PC[a, b][1]['extra']['h']:.1f}"
ocpm = lambda k, s='tourn', g=1: f"{f1(g * oc(k, s)[0])} ± {f1(oc(k, s)[1])}"
ctx = dict(oc=ocpm('causal', g=-1), oc_n=f"{OC['pairs']['causal']['tourn']['n']:,}", oc_ridge=ocpm('ridge_part', g=-1), oc_team=ocpm('team_part', g=-1), oc_other=ocpm('causal', 'other', -1), oc_teamw=ocpm('team_online'), oc_left=ocpm('online_vs_memory'), oc_a=f"{OC['arms']['strict']['tourn']['0']:.0f}", oc_b=f"{OC['arms']['online']['tourn']['0']:.0f}", p_he=pr('hist_all', 'eggs'), p_eh=pr('eggs', 'hist_all'), p_e=f1(arm('loo_eggs')[0]), p_ws=pr('wings_all', 'speed_all'), p_sw=pr('speed_all', 'wings_all'), p_w=f1(arm('loo_wings_all')[0]), p_s=f1(arm('loo_speed_all')[0]), p_cw=pr('carrying_berry', 'wings_all'), p_wc=pr('wings_all', 'carrying_berry'), p_hb=pr('hist_all', 'berries_all'), p_bs=px('berries_all', 'snail_all'), pmx=pmx, npair=npair, nclear=nclear, ovs=ovs, ovt=ovt, VW=VW, VH=VH, ov_mem=f1(ng('memory')[0]), ov_mem2=f1(ng('memory_given_strength')[0]), ov_rid2=f"{f1(ng('ridge_given_attention')[0])} ± {f1(ng('ridge_given_attention')[1])}", ov_att=f1(ng('attention_alone')[0]), ng_t=f"{NG['arms']['new']['tourn']:.0f}", ng_cb=f"{NG['arms']['cb60']['tourn']:.0f}", ng_n=f"{NG['pairs']['ridge']['tourn']['n']:,}", ng_gain=f"{ng('new_vs_cb60')[0]:.0f}", ng_pre=f"{f1(ng('new_vs_cb60_pre')[0])} ± {f1(ng('new_vs_cb60_pre')[1])}", ng_other=f1(ng('new_vs_cb60', 'other')[0]), ng_mem=f1(ng('memory')[0]), ng_ridge=f1(ng('ridge')[0]), ng_id=f1(ng('ridge_id_only')[0]), ng_att=f1(ng('attention')[0]), ng_old=f"{-json.load(open(H / 'new_gru.json'))['pairs']['new_vs_cb60']['tourn']['d']:.0f}", ng_oldid=f1(-json.load(open(H / 'new_gru.json'))['pairs']['ridge_id_only']['tourn']['d']), ng_seeds=len(NG['seeds']), ng_idpm=f"{f1(ng('ridge_id_only')[0])} ± {f1(ng('ridge_id_only')[1])}", ng_ts=f"{f1(-ng('ridge_vs_trueskill')[0])} ± {f1(ng('ridge_vs_trueskill')[1])}", heatmap=heatmap, econ=econ, snl=snl, fch=fch, XW=XW, XH=XH, ncell=len(IX['rows']), nfound=len(FR), nconf=nconf, nwide_ix=f"{IN['wide']:,}", snt=ief('snail_pos', 'twilight'), snn=ief('snail_pos', 'night'), sna=f1(IP['snail_pos']['mean']), spt=ief('speed_all', 'twilight'), spd=ief('speed_all', 'dusk'), bdt=ief('berries_adj', 'twilight'), spa=f1(IP['speed_all']['mean']), cbd=ief('catboost', 'dusk'), cba=f1(IP['catboost']['mean']), bdw=f"{sgn(IR['berries_adj', 'twilight']['wdev'])} ± {f1(IR['berries_adj', 'twilight']['wdev_h'])}", bdd=f1z(IR['berries_adj', 'day']['eff']), sksd=f"{ps['skill']:.0f}", skall=f1(-arm('skill')[0]), skn=need(ps['skill'], arm('skill')[0]), skn_real=r2(deff * (1.96 * ps['skill'] / arm('skill')[0]) ** 2), deff=f'{deff:.1f}', mapt=mapt, refbit=f'{ref/COIN:.3f}', boardbit=f'{board/COIN:.2f}', btw=f"{MP['twilight']['loo_berries_all']['d']:.0f}", bday=f"{MP['day']['loo_berries_all']['d']:.0f}", mil=f1(arm('loo_military')[0]), carry=f1(arm('loo_carrying_berry')[0]), bots=f1(max(arm('loo_bots')[0],0)), blend=f1(-_g[0]), blendg=f1(-_g[3]), sheet=axis + sheet, fgs=fgs, fgt=fgt, fleg=fleg, AW=AW, AH=AH, chart=g, W=W_, H=H_, lad=lad, skt=skt, clk=clk, noi=noi, inv=inv, ref=f'{ref:.0f}', board=f'{board:.0f}', dbl=f'{dbl:.1f}',
    legend=''.join(f'<span class="g-{k}"><u></u>{v}</span>' for k, v in GN.items()), acc=f"{100*S['ref'][T]['acc']:.0f}", mult=f'{math.exp(ref/-1000)*100:.0f}',
    berryloo=f1(arm('loo_berries_all')[0]), eggloo=f1(arm('loo_eggs')[0]), rawloo=f1(arm('loo_berries_raw')[0]), adjloo=f1(arm('loo_berries_adj')[0]), histalone=f1(alone('hist_all')), histloo=f1(arm('loo_hist_all')[0]), gatealone=f1(alone('gates')), gateloo=f1(arm('loo_gates')[0]), workalone=f1(alone('workers_all')), workloo=f1(arm('loo_workers_all')[0]),
    abs_se=f"{N['abs_sd'][T]/10168**.5:.1f}", abs_se693=f"{N['abs_sd'][T]/693**.5:.0f}", seedspread=f"{max(N['ref_seed_means'][T])-min(N['ref_seed_means'][T]):.1f}", unfc=f1(-arm('unfiltered', 'casual')[0]), unft=f1(arm('unfiltered')[0]),
    hidden=f"{P['skill_hidden'][T]['d']:.1f}", halfstates=f1(arm('keep0.05')[0]), sk10=f1(-K['tourn/known10']['d']), skr=f1(-K['tourn/rated']['d']), skdbl=f"{-K['tourn/known10']['d']/dbl:.0f}", late=f1(48), sym0=f1(sym(0)[0]), sym7=f1(sym(7)[0]), hist52=f1(arm('feat52')[0]),
    t_lgb=f"{med('ref'):.0f}", t_cat=f"{med('catboost')/60:.0f}", n0=n_(0), n1=n_(1), n7=n_(7), half_new=f"{abs(P['new_vs_random_half'][T]['d']):.1f} ± {P['new_vs_random_half'][T]['h']:.1f}", runs=N_RUNS, reps=f"{S['ladder_reps']:,}", rmin=min(L[str(i)][T]['seeds'] for i in range(8)), rmax=max(L[str(i)][T]['seeds'] for i in range(8)), nwide=f"{SW['all']['n']:,}", swr=f1(SW['rated']['d']), swh=f1(SW['rated']['h']), swn=f"{SW['rated']['n']:,}", sk0=f"{cw['d'][0]:.0f}", sk5=f"{cw['d'][5]:.0f}", RW=RW, RH=RH, rch=rch, CW=CW, CH=CH, cch=cch, lch=lch, lwt=lwt, sw5=f1(SW['known5-9']['d']), sw5h=f1(SW['known5-9']['h']), st5=f1(-K['tourn/known5-9']['d']), sw10=SW['known10']['n'], l0=f"{lw['d'][0]:.0f}", l9=f"{lw['d'][9]:.0f}", l5=f"{lw['d'][5]:.0f}", ly0=100 * int(min(a - d for a, d in zip(lw['ref'], lw['d'])) // 100), r0=f"{RT[T][-1][1]['r']:.2f}", r6=f"{RT[T][0][1]['r']:.1f}", n6=n_(6), rc0=f"{RT['wide'][-1][1]['r']:.2f}", rc0i=f"[{RT['wide'][-1][1]['lo']:.2f}, {RT['wide'][-1][1]['hi']:.2f}]")
t = (H / 'template.html').read_text()
for k, v in ctx.items(): t = t.replace('{{' + k + '}}', str(v))
assert '{{' not in t, t[t.index('{{'):][:60]
(H / 'index.html').write_text(t)
import build_doc
for r in rows: print(f'{r[2][0]:7.2f} ±{(r[2][1] or 0):.2f}  {r[2][0]/dbl:6.1f}x2  {r[1]}')
for k in FO: print(f"{FG[k][0]:26s} alone {alone(k):6.2f}  loo {arm('loo_'+k)[0]:6.2f} ±{arm('loo_'+k)[1]:.2f}")

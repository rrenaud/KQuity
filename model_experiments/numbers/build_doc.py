#!/usr/bin/env python3
"""writeup_template.txt + the numbers of build_page.py -> writeup.md. Runs at the end of build_page.py."""
import sys
B = sys.modules['__main__'] if hasattr(sys.modules['__main__'], 'gap_chart') else __import__('build_page')
T, L, A, S, H = B.T, B.L, B.A, B.S, B.H; n1 = lambda v: f'{round(v, 1) + 0.:.1f}'.replace('-', '−')
f = lambda v: f'{v:.0f}' if abs(v) >= 9.95 else n1(v)
pm = lambda d, h, g=n1: f'{g(d)} ± {g(h)}'
def table(head, rows): return '| ' + ' | '.join(head) + ' |\n|' + '---|' * len(head) + '\n' + '\n'.join('| ' + ' | '.join(map(str, r)) + ' |' for r in rows)
ratio = lambda v: f"{v['r']:.2f} [{v['lo']:.2f}, {v['hi']:.2f}]" if v else '–'
q = lambda i, k: L[str(i)][k].get('sym_vs_double'); gap = lambda w: [(a, a - d, pm(d, h, f)) for a, d, h in zip(w['ref'], w['d'], w['h'])]
sk = lambda lab, v, w: (lab, f"{v['n']:,}", f"{v['ref']:.0f}", f"{v['ref'] - w:.0f}", pm(w, v['h'], f)); K, SW = S['skill'], S['skill_wide']
NOTE = {'berries_adj': ', given the raw count', 'berries_raw': ', given the adjusted count', 'workers_all': ' (wings, speed, carried berries, bots)'}
def cell(a, i, m):
    r = B.IR[a, m]; t = n1(B.IP[a]['effect'][i]); t = ('▲ ' if r['dev'] > 0 else '▼ ') + t if abs(r['dev']) > r['dev_h'] else t; return f'**{t}**' if r['confirmed'] else t
D = dict(B.ctx,
    t_sheet=table(('Change', 'mn'), [('&emsp;' * B.DEPTH[lab] + ('↳ ' if B.DEPTH[lab] else '') + lab + (f' ({note})' if len(note) > 1 else note), (f'{v[0]:.2f} ± {v[1]:.2f}' if v[1] < .1 else pm(v[0], v[1], f)) if v[1] else f(v[0])) for _, lab, v, note in B.rows]),
    t_skill=table(('2026 games', 'Games', 'Board only', 'Board + rating', 'Worth'), [sk('Tournament, all 10 known', K['tourn/known10'], -K['tourn/known10']['d']), sk('Tournament, 5–9 known', K['tourn/known5-9'], -K['tourn/known5-9']['d']), sk('Other competitive, 5–9 known', SW['known5-9'], SW['known5-9']['d'])]),
    t_clock=table(('Game clock', 'States', 'Board only', 'Rating worth'), [(b, f'{100*s:.0f}%', f'{a:.0f}', w) for b, s, (a, _, w) in zip(B.bl, B.cw['share'], gap(B.cw))]),
    t_left=table(('Game left', 'Board only', 'Rating worth'), [(b, f'{a:.0f}', w) for b, (a, _, w) in zip(B.ll_, gap(B.lw))]),
    t_groups=table(('Group', 'Features', 'Alone', 'Left out'), [(B.FG[k][0] + NOTE.get(k, ''), len(B.COLS[k]), pm(A['only_' + k]['alone']['d'], A['only_' + k]['alone']['h']), pm(*B.arm('loo_' + k))) for k in B.FO]),
    t_over=table(('Addition', 'The other one', 'Without it', 'With it already in'), [(l, o, pm(*B.ng(a), f), pm(*B.ng(b), f)) for _, rr in B.OV for l, a, b, o in rr]),
    t_pairs=table(('Cost to lose', 'Nothing else gone', *(B.PH[b] + ' gone' for b in B.PG)), [(B.PH[a], f(B.arm('loo_' + a)[0]), *('' if a == b else ('**%s**' if B.PC[a, b][1]['clear'] else '%s') % f(B.PC[a, b][0]['d']) for b in B.PG)) for a in B.PG]),
    t_maps=table(('Decision', 'Average map', *(m.capitalize() for m in B.IMAPS)), [(B.IX['dec'][a][0], n1(B.IP[a]['mean']), *(cell(a, i, m) for i, m in enumerate(B.IMAPS))) for kind in ('feature', 'decision') for a in B.order(kind)] + [(f'*Games that end on {w}*', '', *(f"{100*B.IX['info']['tourn'][m][k]:.0f}%" for m in B.IMAPS)) for w, k in (('berries', 'econ'), ('the snail', 'snail'))]),
    t_found=table(('Decision', 'Map', 'Difference, tournament', 'Difference, other competitive', 'Held up'), [(B.IX['dec'][r['a']][0], r['map'].capitalize(), f"{B.sgn(r['dev'])} ± {n1(r['dev_h'])}", f"{B.sgn(r['wdev'])} ± {n1(r['wdev_h'])}", 'yes' if r['confirmed'] else 'no') for r in B.FR]),
    t_ladder=table(('Games', 'Runs', 'Log loss', 'Cost of halving the games', 'Cost of no symmetry', 'Symmetry ÷ doubling', 'Same, other competitive'), [(B.n_(i), L[str(i)][T]['seeds'], f"{L[str(i)][T]['sym']:.1f}", pm(q(i, T)['half'], q(i, T)['half_h']) if q(i, T) else '–', pm(*B.sym(i)), ratio(q(i, T)), ratio(q(i, 'wide'))) for i in range(7, -1, -1)]))
t = (H / 'writeup_template.txt').read_text()
for k, v in D.items(): t = t.replace('{{' + k + '}}', str(v))
assert '{{' not in t, t[t.index('{{'):][:60]
(H / 'writeup.md').write_text(t)

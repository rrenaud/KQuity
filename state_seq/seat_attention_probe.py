#!/usr/bin/env python3
"""What the side / place inputs change inside the trained seat attention (scripts/seat_roles_queens.sh), on held-out fold-0
games, on CPU. results_seat_attention_probe.* came from the strict-holdout runs that preceded the online holdout.

1. Attention weights by role: how a query seat spreads its weight over its team's and the opponent's queen and roles.
2. Role interventions on the attn-role model, players fixed: win-probability loss and mean |change in P| when the
   side / place inputs are removed, the two outside seats trade roles, or inside and outside seats trade.

usage: python state_seq/seat_attention_probe.py --seeds 0 [--games 3000] [--threads 12]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO); sys.path.insert(0, HERE)
import seat_roles  # noqa: E402
import session_memory as SM  # noqa: E402
import train_gru_fast as GF  # noqa: E402

BASE = 'ne+in+end@seat@rates-attn'
ARMS = {'role order': BASE + '@online@role', 'role order + attention inputs': BASE + '-role@online@role'}
KEYS = ('queen',) + seat_roles.ROLES


def attention(sa, b):
    """Softmax weights (blocks, B, heads, 10, 10) of SeatAttention.forward."""
    kq, kw = b['rkq'][..., None], b['rkw'][..., None]
    tq = kq * sa.enc_q(b['rq']) + (1 - kq) * sa.unk[0]; tw = kw * sa.enc_w(b['rw']) + (1 - kw) * sa.unk[1]
    if sa.facts is not None:
        tw = tw + sa.facts(sa.fact_table[b['gol']])
    x = torch.cat([tq, tw], 1) + sa.role[sa.is_w]
    B, T, d = x.shape; hd = d // sa.h; out = []
    for i, blk in enumerate(sa.blocks):
        q, k, v = blk['qkv'](blk['n1'](x)).view(B, T, 3, sa.h, hd).permute(2, 0, 3, 1, 4)
        w = ((q @ k.transpose(-1, -2)) / hd ** 0.5 + sa.bias[i][:, sa.same][None]).softmax(-1); out.append(w)
        x = x + blk['o']((w @ v).transpose(1, 2).reshape(B, T, d)); x = x + blk['ff'](blk['n2'](x))
    return torch.stack(out), (sa.out(x) * (1 - 2 * sa.team.float())[None, :, None]).sum(1)


@torch.no_grad()
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seeds', default='0'); ap.add_argument('--tag', default='seat_roles')
    ap.add_argument('--cache', default=os.path.join(HERE, 'cache_scale', 'queens'))
    ap.add_argument('--games', type=int, default=3000); ap.add_argument('--threads', type=int, default=12)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    data = GF.GpuGames(a.cache, dev='cpu', aux=True, seat_order='role'); SM.STRICT_FOLD = 0
    fold, es = GF.folds_of(data); tr = np.flatnonzero((fold != 0) & ~es)
    nf = data.set_rates(a.cache, 0, tr)
    te = np.flatnonzero(fold == 0)
    full = te[data.rates['kw'][te].numpy().all(1) & data.rates['kq'][te].numpy().all(1)]   # all ten players known
    rng = np.random.default_rng(0)
    samp = np.sort(rng.choice(full, min(a.games, len(full)), replace=False))
    print(f'{len(te)} test games, {len(full)} with all ten players logged in; {len(samp)} used', flush=True)
    g = torch.as_tensor(samp); b0 = {'r' + k: v[g] for k, v in data.rates.items()}; b0['gol'] = data.gol[g]
    # token order: queen b, queen g, blue workers, gold workers (pid order) -> position in KEYS and team
    pos = torch.zeros(len(g), 10, dtype=torch.long)
    pos[:, 2:] = torch.as_tensor(seat_roles.ROLE_FROM_PID_SLOT[:, [1, 2, 3, 4, 6, 7, 8, 9]] % 5)[b0['gol']]
    team = torch.tensor([0, 1, 0, 0, 0, 0, 1, 1, 1, 1])
    keyidx = pos[:, None, :] + 5 * (team[None, :, None] != team[None, None, :]).long()      # (B, query, key)
    out, L = {}, [f'{len(samp)} held-out games with all ten players logged in']
    for s in a.seeds.split(','):
        models = {}
        for name, f in ARMS.items():
            ck = torch.load(os.path.join(HERE, 'runs', a.tag, f'{f}_f0_s{s}.pt'), map_location='cpu', weights_only=False)
            m = GF.FastGRU(torch.zeros(data.x.shape[1]), torch.ones(data.x.shape[1]), 512, 3, GF.parse_terms(ck['info']['aux']), data.C,
                           SM.make('seat', a.cache, data, 512, 3), rates=(ck['info']['rates'], *nf))
            m.load_state_dict(ck['state_dict']); m.eval(); models[name] = m
            W, t = attention(m.seat_attn, b0)
            assert torch.allclose(t, m.seat_attn(b0), atol=1e-4)
            r = {}
            for bl in range(2):
                w = W[bl].mean(1)                                                        # heads averaged
                M = torch.zeros(5, 10); n = torch.zeros(5)
                for q in range(5):
                    sel = pos == q
                    M[q] = torch.zeros(10).index_add(0, keyidx[sel].reshape(-1), w[sel].reshape(-1)); n[q] = sel.sum()
                M /= n[:, None]; r[f'block{bl + 1}'] = M.tolist()
                ent = torch.exp(-(W[bl].clamp_min(1e-12).log() * W[bl]).sum(-1)).mean()
                # per head: SD over queries, keys and games of the weight (uniform: 0), and the part that role x role x team explains
                kk = (pos[:, :, None] * 10 + keyidx).reshape(-1); hd = []
                for h in range(W.shape[2]):
                    v = W[bl][:, h].reshape(-1); c = torch.bincount(kk, minlength=50)
                    mu = torch.bincount(kk, v, 50) / c.clamp_min(1); hd.append((float(v.std()), float(((mu[kk] - v.mean()) ** 2).mean() / v.var()), float(mu.max())))
                r[f'block{bl + 1}_heads'] = hd
                r[f'block{bl + 1}_effective_seats'] = float(ent)
                L += ['', f'seed {s}, {name}, block {bl + 1}: % of attention from a query role (row) to each seat (uniform = 10); effective number of seats {ent:.1f}',
                      f'{"":14}' + ''.join(f'{x:>13}' for x in ['own ' + k[:3] if k == 'queen' else 'T ' + k for k in KEYS] + ['opp queen'] + ['O ' + k for k in KEYS[1:]])]
                L += [f'{KEYS[q]:14}' + ''.join(f'{100 * v:13.1f}' for v in M[q]) for q in range(5)]
                L.append('  heads: ' + '; '.join(f'SD {100 * x:.1f} pts, {100 * y_:.0f}% by role pair, top pair {100 * z:.0f}%' for x, y_, z in hd))
            out[f's{s}|{name}'] = r
        # interventions on the attn-role model
        m = models['role order + attention inputs']; sa = m.seat_attn; ft = sa.fact_table.clone(); y = data.y_np
        inv = {'as trained': ft, 'inputs removed': ft * 0}
        role_ix = torch.as_tensor(seat_roles.ROLE_FROM_PID_SLOT[:, [1, 2, 3, 4, 6, 7, 8, 9]] % 5 - 1)
        by_role = torch.zeros(4, 3); by_role[role_ix[0]] = ft[0]
        for nm, p in (('two outside seats trade roles', [3, 1, 2, 0]), ('two inside seats trade roles', [0, 2, 1, 3]), ('inside and outside trade', [1, 0, 3, 2])):
            inv[nm] = by_role[torch.tensor(p)[role_ix]]
        sub = samp[:1200]; res, tt = {}, {}
        for nm, table in inv.items():
            sa.fact_table.copy_(table)
            rows, z = GF.predict(m, data, sub, False, 60_000)
            res[nm] = z.astype(np.float64); tt[nm] = sa(b0)
        sa.fact_table.copy_(ft)
        gi = np.repeat(np.arange(len(sub)), data.len_np[sub]); sig = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
        base = 1e3 * GF.bce(res['as trained'], y[rows]); L += ['', f'seed {s}: role interventions, {len(sub)} games ({GF.__name__}, players unchanged)']
        n = np.bincount(gi); W_ = np.random.default_rng(0).multinomial(len(sub), np.full(len(sub), 1 / len(sub)), 2000)
        out[f's{s}|interventions'] = {}
        for nm, z in res.items():
            d = np.bincount(gi, 1e3 * GF.bce(z, y[rows]) - base); bs = (W_ @ d) / (W_ @ n)
            e = dict(loss=float(base.mean() + d.sum() / n.sum()), d=float(d.sum() / n.sum()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                     abs_dp=float(np.abs(sig(z) - sig(res['as trained'])).mean()), readout_change=float(((tt[nm] - tt['as trained']) ** 2).sum() / ((tt['as trained'] - tt['as trained'].mean(0)) ** 2).sum()))
            out[f's{s}|interventions'][nm] = e
            L.append(f'  {nm:32} loss {e["loss"]:.2f}  change {e["d"]:+.2f} [{e["lo"]:+.2f}, {e["hi"]:+.2f}] mn   mean |change in P| {100 * e["abs_dp"]:.2f} pts   read-out change / variance {e["readout_change"]:.3f}')
    txt = '\n'.join(L); print(txt)
    open(os.path.join(HERE, 'results_seat_attention_probe.txt'), 'w').write(txt + '\n'); json.dump(out, open(os.path.join(HERE, 'results_seat_attention_probe.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()

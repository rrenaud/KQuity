"""Pooled 5-fold comparison of aux1 vs control GRU runs (held-out mn/state, paired game bootstrap).

For each fold, the two seeds' logits are averaged per model; per-state BCE is summed per game,
games are pooled across folds and resampled (2000 replicates, 95% interval), overall and split
into tournament / casual games. Fold 0 comes from runs/mem_aux_scale, folds 1-4 from runs/mem_aux_cv.

usage: python state_seq/aux_cv_eval.py [--out results_aux_cv.txt]
"""
import argparse, json
import numpy as np

C = 'cache_scale/queens'
NAME = '{m}@seat@pre-oridge@rates-attn@online@role_f{k}_s{s}.npz'
DIRS = {0: 'runs/mem_aux_scale', 1: 'runs/mem_aux_cv', 2: 'runs/mem_aux_cv', 3: 'runs/mem_aux_cv', 4: 'runs/mem_aux_cv'}


def mean_logit(m, k):
    zs = [np.load(f'{DIRS[k]}/' + NAME.format(m=m, k=k, s=s)) for s in (0, 1)]
    assert (zs[0]['rows'] == zs[1]['rows']).all()
    return zs[0]['rows'], (zs[0]['logit'].astype(np.float64) + zs[1]['logit']) / 2


def bce(z, y):  # nats
    return np.logaddexp(0, z) - y * z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results_aux_cv.txt')
    ap.add_argument('--boot', type=int, default=2000)
    a = ap.parse_args()
    y_all = np.load(f'{C}/all/labels.npy').astype(np.float64)
    off = np.load(f'{C}/all/game_offsets.npy')
    tourn = np.load(f'{C}/all/team.npz')['tournament'] >= 0
    gid = np.load(f'{C}/all/game_ids.npy')[off[:-1]]
    lines, per_game = [], {}
    for k in range(5):
        rc, zc = mean_logit('control', k)
        ra, za = mean_logit('aux1', k)
        assert (rc == ra).all()
        g = np.searchsorted(off, rc, side='right') - 1
        assert (gid[g] % 5 == k).all(), 'held-out rows must all be fold-k games'
        y = y_all[rc]
        lc, la = bce(zc, y), bce(za, y)
        ug, inv = np.unique(g, return_inverse=True)
        per_game[k] = dict(game=ug, n=np.bincount(inv), c=np.bincount(inv, lc), a=np.bincount(inv, la))
        lines.append(f'  fold {k}: {len(ug):6d} games {len(rc):8d} states  control {1000*lc.mean():7.2f}  '
                     f'aux1 {1000*la.mean():7.2f}  aux1-control {1000*(la-lc).mean():+6.2f}')
    P = {f: np.concatenate([per_game[k][f] for k in range(5)]) for f in ('game', 'n', 'c', 'a')}
    fold = np.concatenate([np.full(len(per_game[k]['game']), k) for k in range(5)])
    rng = np.random.default_rng(0)

    def ci(mask):
        n, c, aa = P['n'][mask], P['c'][mask], P['a'][mask]
        d = aa - c
        pt = 1000 * d.sum() / n.sum()
        idx = rng.integers(0, len(n), (a.boot, len(n)))
        bs = 1000 * d[idx].sum(1) / n[idx].sum(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return pt, lo, hi, 1000 * c.sum() / n.sum(), 1000 * aa.sum() / n.sum(), mask.sum()

    hdr = ('Control vs aux1 (next_event:0.3+intent_next:1+game_end:0.3), current online recipe '
           '(seat memory, rates-attn, oridge pregame), 2 epochs, 5-fold CV, mean logit of seeds 0-1 per fold;\n'
           f'held-out mn/state; paired game bootstrap 95% ({a.boot} replicates, games pooled across folds)\n')
    out = [hdr, 'per fold'] + lines + ['', 'pooled']
    res = {}
    for name, m in (('all', np.ones(len(fold), bool)), ('tournament', tourn[P['game']]), ('casual', ~tourn[P['game']])):
        pt, lo, hi, c, aa, ng = ci(m)
        res[name] = dict(diff=pt, lo=lo, hi=hi, control=c, aux1=aa, games=int(ng))
        out.append(f'  {name:10s} {ng:6d} games  control {c:7.2f}  aux1 {aa:7.2f}  aux1-control {pt:+6.2f} [{lo:+.2f}, {hi:+.2f}]')
    txt = '\n'.join(out) + '\n'
    print(txt)
    open(a.out, 'w').write(txt)
    np.savez(a.out.replace('.txt', '_per_game.npz'), fold=fold, **P)
    json.dump(res, open(a.out.replace('.txt', '.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()

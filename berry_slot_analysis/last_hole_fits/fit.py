import numpy as np, pandas as pd
from scipy import optimize, stats
L = pd.read_csv('/home/user/KQuity/berry_slot_analysis/qf_results/last_hole_events.csv.gz')
L = L[L.wait > 0]

def nll_factory(logpdf, logsf):
    def nll(p, t, e):
        return -(np.sum(logpdf(t[e], p)) + np.sum(logsf(t[~e], p)))
    return nll

S = lambda x: np.exp(x)
models = {
 'exponential': (1, lambda t,p: np.log(S(p[0]))-S(p[0])*t, lambda t,p: -S(p[0])*t, [np.log(1/12)]),
 'weibull': (2, lambda t,p: stats.weibull_min.logpdf(t, S(p[0]), scale=S(p[1])), lambda t,p: stats.weibull_min.logsf(t, S(p[0]), scale=S(p[1])), [0., np.log(12)]),
 'lognormal': (2, lambda t,p: stats.lognorm.logpdf(t, S(p[0]), scale=S(p[1])), lambda t,p: stats.lognorm.logsf(t, S(p[0]), scale=S(p[1])), [0., np.log(10)]),
 'gamma': (2, lambda t,p: stats.gamma.logpdf(t, S(p[0]), scale=S(p[1])), lambda t,p: stats.gamma.logsf(t, S(p[0]), scale=S(p[1])), [0., np.log(12)]),
 'delay+exponential': (2, lambda t,p: np.where(t>S(p[1]), p[0]-S(p[0])*(t-S(p[1])), -50.), lambda t,p: np.where(t>S(p[1]), -S(p[0])*(t-S(p[1])), 0.), [np.log(1/10), np.log(1.)]),
 'mix of 2 exponentials': (3, lambda t,p: np.logaddexp(np.log(stats.expit(p[2]))+p[0]-S(p[0])*t, np.log(1-stats.expit(p[2])) + p[1]-S(p[1])*t) if False else np.logaddexp(np.log(1/(1+np.exp(-p[2])))+p[0]-S(p[0])*t, np.log(1-1/(1+np.exp(-p[2])))+p[1]-S(p[1])*t),
      lambda t,p: np.logaddexp(np.log(1/(1+np.exp(-p[2])))-S(p[0])*t, np.log(1-1/(1+np.exp(-p[2])))-S(p[1])*t), [np.log(1/6), np.log(1/40), 0.5]),
}
def km(t, e, grid):
    o = np.argsort(t); t, e = t[o], e[o]; n = len(t); at = n - np.arange(n)
    s = np.cumprod(1 - e / at); idx = np.searchsorted(t, grid, side='right') - 1
    return np.where(idx < 0, 1, s[np.maximum(idx, 0)])
def fit(t, e):
    out = {}
    for name, (k, lp, ls, p0) in models.items():
        nll = nll_factory(lp, ls)
        best = None
        for jitter in [0, 0.5, -0.5]:
            r = optimize.minimize(nll, np.array(p0) + jitter, args=(t, e), method='Nelder-Mead', options={'maxiter': 4000, 'xatol': 1e-6, 'fatol': 1e-6})
            if best is None or r.fun < best.fun: best = r
        out[name] = (best.x, best.fun, 2*k + 2*best.fun, ls)
    return out
grid = np.arange(0, 61, 1.0)
rows = []
curves = {}
for m in ['map_twilight', 'map_dusk']:
    groups = [('all holes', L[L['map'] == m])]
    sub = L[L['map'] == m]
    top = sub.slot.value_counts().index[:4]
    groups += [(f'slot {s}', sub[sub.slot == s]) for s in top]
    for gname, g in groups:
        t = g.wait.to_numpy(float); e = g.filled.to_numpy().astype(bool)
        f = fit(t, e)
        kmv = km(t, e, grid)
        best_aic = min(v[2] for v in f.values())
        for name, (p, nll, aic, ls) in f.items():
            sv = np.exp(ls(grid, p))
            rows.append({'map': m, 'group': gname, 'n': len(t), 'model': name, 'dAIC': round(aic - best_aic, 1),
                         'max|S-KM| 0-60s': round(np.max(np.abs(sv - kmv)), 3), 'params': np.round(S(p[:2]) if name != 'mix of 2 exponentials' else [1/S(p[0]), 1/S(p[1]), 1/(1+np.exp(-p[2]))], 3).tolist()})
            curves[(m, gname, name)] = sv
        curves[(m, gname, 'KM')] = kmv
R = pd.DataFrame(rows)
pd.set_option('display.width', 200)
print(R.sort_values(['map', 'group', 'dAIC']).to_string(index=False))
import pickle; pickle.dump((grid, curves), open('/tmp/claude-0/s/906357461716/scratchpad/fit/curves.pkl', 'wb'))

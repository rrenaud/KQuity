import numpy as np, pandas as pd, pickle
from scipy import optimize, stats
L = pd.read_csv('/home/user/KQuity/berry_slot_analysis/qf_results/last_hole_events.csv.gz'); L = L[L.wait > 0]
sig = lambda x: 1 / (1 + np.exp(-x))
def parts(t, p):
    k, sc, rate, w = np.exp(p[0]), np.exp(p[1]), np.exp(p[2]), sig(p[3])
    lpdf = np.logaddexp(np.log(w) + stats.gamma.logpdf(t, k, scale=sc), np.log(1 - w) + np.log(rate) - rate * t)
    lsf = np.logaddexp(np.log(w) + stats.gamma.logsf(t, k, scale=sc), np.log(1 - w) - rate * t)
    return lpdf, lsf
def nll(p, t, e):
    lpdf, lsf = parts(t, p); return -(lpdf[e].sum() + lsf[~e].sum())
grid = np.arange(0, 61, 1.0)
grid_c, C = pickle.load(open('curves.pkl', 'rb'))
for m in ['map_twilight', 'map_dusk']:
    g = L[L['map'] == m]; t = g.wait.to_numpy(float); e = g.filled.to_numpy().astype(bool)
    best = None
    for p0 in ([np.log(2), np.log(5), np.log(1/60), 1.5], [np.log(3), np.log(4), np.log(1/40), 1.0], [np.log(1.5), np.log(8), np.log(1/80), 2.0]):
        r = optimize.minimize(nll, p0, args=(t, e), method='Nelder-Mead', options={'maxiter': 8000, 'xatol': 1e-7, 'fatol': 1e-7})
        if best is None or r.fun < best.fun: best = r
    p = best.x
    aic = 8 + 2 * best.fun
    # mix-of-2-exponentials AIC for comparison
    from fit import fit as _f  # noqa

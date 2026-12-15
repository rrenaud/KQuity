"""Weight cross-scene games instead of tiers. Run from the kqtrueskill checkout: python cross_weight.py OUT.json

Reuses the kernel's per-game tier code: a game gets code 3 ("major" slot) when its two teams come from
different home scenes (each team's scene = the scene of 3+ of its rated players), else 0, so major_weight
becomes a cross-scene weight. Also the agent's tier weights (1 / 1.5 / 2) scored on cross vs same-scene games.
Rolling origin as in scripts/tier_weights.py; CIs resample cabinet-day sessions.
"""
import json
import sys
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
from kqtrueskill import fast  # noqa: E402
from kqtrueskill.grids import PRODUCTION  # noqa: E402
from kqtrueskill.harness import block_bootstrap_diff, log_loss  # noqa: E402
from kqtrueskill.stream import load_stream  # noqa: E402
from kqtrueskill.tiers import _scene_lookup, with_tiers  # noqa: E402
from tier_weights import periods  # noqa: E402

games, stats = load_stream()
games = with_tiers(games, stats)
scene_at = _scene_lookup()


def team_scene(team, q):
    c = Counter(sc for sc in (scene_at(u, q) for u in (team.queen, *team.drones) if u > 0) if sc)
    if not c:
        return ""
    sc, n = c.most_common(1)[0]
    return sc if n >= 3 else ""


cross = np.zeros(len(games), bool)
for i, g in enumerate(games):
    if g.source == "legacy":
        continue
    q = f"{g.start.year}Q{(g.start.month - 1) // 3 + 1}"
    a, b = team_scene(g.blue, q), team_scene(g.gold, q)
    cross[i] = bool(a and b and a != b)

s = fast.encode(games)
y = np.array([g.blue_won for g in games], float)
t = pd.DatetimeIndex([g.start for g in games])
src = np.array([g.source for g in games])
tier = np.array([g.tier for g in games])
blocks = np.array([g.session for g in games])
rated = np.isin(src, ["hm", "tournament"]) & (t >= pd.Timestamp("2023-01-01", tz="UTC"))
rm = np.isin(tier, ["regional", "major"])
subsets = {
    "regional + major, all": rated & rm,
    "regional + major, cross-scene": rated & rm & cross,
    "regional + major, same-scene": rated & rm & ~cross,
    "local tournaments": rated & (tier == "local"),
    "all cross-scene (any event)": rated & cross,
    "all scored": rated,
}
ONE = {"local_weight": 1, "regional_weight": 1, "major_weight": 1}
out = {"n": {k: int(m.sum()) for k, m in subsets.items()}, "n_cross_all_years": int(cross.sum())}


def cmp(p, ref, m):
    m = m & ~np.isnan(p)
    a, b = log_loss(p[m], y[m]), log_loss(ref[m], y[m])
    d, lo, hi = block_bootstrap_diff(a, b, blocks[m])
    return {"n": int(m.sum()), "ll": float(a.mean()), "ll_ref": float(b.mean()), "delta": d, "lo": lo, "hi": hi}


p_prod = fast.run_grid("WengLin", [{**PRODUCTION, **ONE}], s)[0]

# 1) the tier weights (fixed, hindsight-free-ish: 1 / 1.5 / 2 is not the tuned optimum) split by cross/same
tw = fast.run_grid("WengLin", [{**PRODUCTION, "local_weight": 1, "regional_weight": 1.5, "major_weight": 2},
                               {**PRODUCTION, "local_weight": 1, "regional_weight": 1, "major_weight": 2}], s)
out["tier_fixed"] = {name: {k: cmp(p, p_prod, m) for k, m in subsets.items()}
                     for name, p in zip(["1 / 1.5 / 2", "1 / 1 / 2"], tw)}

# 2) cross-scene weight: tier code 3 on cross-scene games
s2 = dict(s)
s2["tier"] = np.where(cross, 3, 0).astype(np.uint8)
W = [0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 4]
cfgs = [{**PRODUCTION, **ONE, "major_weight": w} for w in W]
P = fast.run_grid("WengLin", cfgs, s2)
fixed = {str(w): {k: cmp(p, p_prod, m) for k, m in subsets.items()} for w, p in zip(W, P)}
out["cross_fixed"] = fixed

# rolling: choose w on prior 365 days of cross-scene regional/major games
target = np.isin(src, ["hm", "tournament"]) & rm & cross
stitched = np.full(len(games), np.nan)
chosen = []
for start, end, lab in periods():
    tune = target & (t >= start - pd.Timedelta(days=365)) & (t < start)
    test = (t >= start) & (t < end)
    if not tune.any() or not test.any():
        continue
    k = int(np.argmin([log_loss(p[tune], y[tune]).mean() for p in P]))
    chosen.append({"period": lab, "w": W[k]})
    stitched[test] = P[k][test]
out["cross_rolling"] = {"chosen": chosen, "pooled": {k: cmp(stitched, p_prod, m) for k, m in subsets.items()}}

json.dump(out, open(sys.argv[1], "w"), indent=1)


def show(d):
    for k, r in d.items():
        print(f"  {k:34s} n={r['n']:6d} {r['ll']:.4f} vs {r['ll_ref']:.4f}  {r['delta']*1000:+.2f} [{r['lo']*1000:+.2f}, {r['hi']*1000:+.2f}] mbit")


print(out["n"], out["n_cross_all_years"])
for name, d in out["tier_fixed"].items():
    print("tier", name); show(d)
for w, d in fixed.items():
    print("cross w", w); show(d)
print("rolling", chosen); show(out["cross_rolling"]["pooled"])

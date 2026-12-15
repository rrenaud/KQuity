"""Cross-scene calibration of production KQTrueSkill ratings (for Asher's tier question).

Run from the kqtrueskill checkout: python cross_scene.py OUT.json
For each 2023+ regional/major game between teams from different home scenes, compare the production rater's
pregame P(win) with the result, by home scene and by how much of each team's rating came from away play.
"""
import json
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from kqtrueskill import fast  # noqa: E402
from kqtrueskill.grids import PRODUCTION  # noqa: E402
from kqtrueskill.harness import log_loss  # noqa: E402
from kqtrueskill.stream import load_stream  # noqa: E402
from kqtrueskill.tiers import _scene_lookup, with_tiers  # noqa: E402

rng = np.random.default_rng(0)
games, stats = load_stream()
games = with_tiers(games, stats)
s = fast.encode(games)
ONE = {"local_weight": 1, "regional_weight": 1, "major_weight": 1}
preds = fast.run_grid("WengLin", [{**PRODUCTION, **ONE}, {**PRODUCTION, **ONE, "major_weight": 2, "regional_weight": 1.5}], s)
p_prod, p_w2 = preds
scene_at = _scene_lookup()


def quarter(g):
    return f"{g.start.year}Q{(g.start.month - 1) // 3 + 1}"


def players(team):
    return [u for u in (team.queen, *team.drones) if u > 0]


def team_scene(team, q):
    c = Counter(sc for sc in (scene_at(u, q) for u in players(team)) if sc)
    if not c:
        return ""
    sc, n = c.most_common(1)[0]
    return sc if n >= 3 else ""


# per player running counts of games played vs a team from another scene ("away" exposure), before each game
n_all = Counter()
n_away = Counter()
rows = []
for i, g in enumerate(games):
    q = quarter(g)
    sb, sg = team_scene(g.blue, q), team_scene(g.gold, q)
    exp = []
    for team in (g.blue, g.gold):
        ps = players(team)
        tot = sum(n_all[u] for u in ps)
        exp.append(sum(n_away[u] for u in ps) / tot if tot else np.nan)
    if g.source in ("hm", "tournament") and g.tier in ("regional", "major") and g.start.year >= 2023 \
            and sb and sg and sb != sg:
        rows.append({"i": i, "y": float(g.blue_won), "p": p_prod[i], "p_w2": p_w2[i], "sb": sb, "sg": sg,
                     "xb": exp[0], "xg": exp[1], "tier": g.tier, "session": g.session,
                     "tid": stats.tournament_of.get(g.id)})
    if g.source != "legacy":
        cross = bool(sb and sg and sb != sg)
        for team in (g.blue, g.gold):
            for u in players(team):
                n_all[u] += 1
                n_away[u] += cross

df = pd.DataFrame(rows)
tids = df.tid.unique()
print(len(df), "cross-scene regional/major games in", len(tids), "tournaments")


def boot(stat, n=2000):
    """95% CI of stat(frame) resampling whole tournaments."""
    groups = {t: d for t, d in df.groupby("tid")}
    vals = []
    for _ in range(n):
        pick = rng.choice(tids, len(tids))
        vals.append(stat(pd.concat([groups[t] for t in pick])))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


out = {"n_games": len(df), "n_tournaments": int(len(tids))}

# overall calibration on these games
bins = np.linspace(0, 1, 11)
pf = np.where(df.p >= 0.5, df.p, 1 - df.p)  # favourite's prob
yf = np.where(df.p >= 0.5, df.y, 1 - df.y)
cal = []
for lo, hi in [(0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0)]:
    m = (pf >= lo) & (pf < hi + (hi == 1.0))
    if m.sum():
        cal.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(m.sum()), "pred": float(pf[m].mean()), "actual": float(yf[m].mean())})
out["calibration"] = cal
out["ll_prod"] = float(log_loss(df.p.values, df.y.values).mean())
out["ll_w2"] = float(log_loss(df.p_w2.values, df.y.values).mean())
out["fav_pred"], out["fav_actual"] = float(pf.mean()), float(yf.mean())

# per scene: wins minus expected wins for that scene's teams
long = pd.concat([
    pd.DataFrame({"scene": df.sb, "won": df.y, "exp": df.p, "tid": df.tid, "x": df.xb, "xo": df.xg}),
    pd.DataFrame({"scene": df.sg, "won": 1 - df.y, "exp": 1 - df.p, "tid": df.tid, "x": df.xg, "xo": df.xb}),
])
scenes = []
for sc, d in long.groupby("scene"):
    if len(d) < 150:
        continue
    t = d.tid.unique()
    g = {k: v for k, v in d.groupby("tid")}
    bs = []
    for _ in range(2000):
        pick = rng.choice(t, len(t))
        dd = pd.concat([g[k] for k in pick])
        bs.append((dd.won - dd.exp).mean())
    scenes.append({"scene": sc, "games": len(d), "tournaments": len(t), "win": float(d.won.mean()),
                   "exp": float(d.exp.mean()), "diff": float((d.won - d.exp).mean()),
                   "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5))})
out["scenes"] = sorted(scenes, key=lambda r: -r["games"])

# away exposure: residual for the team with less away experience
d = df.dropna(subset=["xb", "xg"]).copy()
d["gap"] = d.xb - d.xg  # >0: blue has more away exposure
d["res"] = d.y - d.p
q = pd.qcut(d.gap, 5, duplicates="drop")
expo = []
for k, dd in d.groupby(q, observed=True):
    expo.append({"gap_bin": str(k), "n": len(dd), "gap_mean": float(dd.gap.mean()), "blue_win": float(dd.y.mean()),
                 "blue_exp": float(dd.p.mean()), "res": float(dd.res.mean())})
out["exposure_quintiles"] = expo
slope = np.polyfit(d.gap, d.res, 1)[0]
groups = {t: x for t, x in d.groupby("tid")}
td = d.tid.unique()
bs = []
for _ in range(2000):
    pick = rng.choice(td, len(td))
    dd = pd.concat([groups[t] for t in pick])
    bs.append(np.polyfit(dd.gap, dd.res, 1)[0])
out["exposure_slope"] = {"slope": float(slope), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
                         "gap_sd": float(d.gap.std())}
# low-exposure teams: team in the bottom quartile of away exposure vs a team in the top quartile
lq, hq = long.x.quantile([0.25, 0.75])
m = (long.x <= lq) & (long.xo >= hq)
out["homebodies_vs_travelers"] = {"n": int(m.sum()), "win": float(long.won[m].mean()), "exp": float(long.exp[m].mean()),
                                  "x_lo": float(lq), "x_hi": float(hq)}
mm = long[m]
g2 = {k: v for k, v in mm.groupby("tid")}
t2 = mm.tid.unique()
bs = [(lambda dd: (dd.won - dd.exp).mean())(pd.concat([g2[k] for k in rng.choice(t2, len(t2))])) for _ in range(2000)]
out["homebodies_vs_travelers"].update({"lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5))})

json.dump(out, open(sys.argv[1], "w"), indent=1)
print(json.dumps(out, indent=1))

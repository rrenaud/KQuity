import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Is KQ win probability a martingale?")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Is Killer Queen win probability a martingale?

    A calibrated win probability pₜ is a **martingale**: E[pₜ₊₁ | pₜ] = pₜ.
    It is bounded, it ends at 0 or 1, and it moves most near 50% and late in the game.
    Stern's model treats the *score margin* as Brownian and maps it to win probability; Killer Queen
    instead has jumps (kills, berry deposits, snail), so it is closer to a jump process.

    Two cheap tests follow directly from the martingale property:

    1. **Quadratic variation.** Starting from p₀ and ending at Y ∈ {0, 1},
       E[Σ (Δpₜ)²] = E[(Y − p₀)²] = p₀(1 − p₀), so 0.25 for an even start.
       We report **R = Σ over games of Σ(Δp)², divided by Σ over games of p₀(1 − p₀)**.
       R > 1: the model jitters too much. R < 1: it reacts too slowly.
    2. **Drift.** Regress Δp on p: the slope (and E[Δp | p] in every bin) should be about 0.

    The path includes the final step from the last prediction to the outcome. CIs are 95% game-level bootstraps.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Data and models

    * **KQuity (retrained stand-in).** The preferred `current_preferred_model.mdl` is not in the public repos,
      so `prepare_inputs.py` retrains with the repo's own recipe via `kq train` (100 leaves × 100 trees, symmetry
      augmentation) on the top 60k quality-filtered games, 50% state drop to fit in 15 GB.
      Tournament holdout log loss 0.564, ECE 0.006. Predictions come from `kq predict` on games it never trained on.
    * **HiveMind.** The `win_probability` field HiveMind attaches to each event, read from
      `kq_stream_highlights/cache/game_events` (4,035 games). This is also what the stream overlay's `win_timeline` plots.
    * **Matched set.** 2,354 of those cached games are in the quality-filtered pool but outside the KQuity
      training set, so both models can be scored on identical games.
    """)
    return


@app.cell
def _():
    import glob, json, gzip
    import numpy as np
    import matplotlib.pyplot as plt
    import marimo as mo
    import pandas as pd

    import os

    # Inputs: run prepare_inputs.py first. Override locations with these env vars.
    _here = os.path.dirname(os.path.abspath(__file__))
    W = os.environ.get("KQ_MARTINGALE_WORK", os.path.join(_here, "work")) + "/"
    _hl = os.environ.get("KQ_STREAM_HIGHLIGHTS", os.path.join(_here, "..", "..", "kq_stream_highlights"))
    HM_CACHE = os.path.join(_hl, "cache/game_events/*.jsonl")
    CHAPTERS = os.path.join(_hl, "public/chapters/*/*.json.gz")
    KQ_C, HM_C, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({
        "figure.dpi": 110, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2,
    })
    return CHAPTERS, GRID, HM_C, HM_CACHE, INK, KQ_C, MUTED, W, glob, gzip, json, mo, np, pd, plt


@app.cell
def _(CHAPTERS, HM_CACHE, W, glob, gzip, json, np):
    def load_pred(name):
        g = np.load(W + name + "_game_ids.npy"); p = np.load(W + name + "_pred.npy").astype(float)
        y = np.load(W + name + "_labels.npy").astype(float)
        cut = np.flatnonzero(np.diff(g)) + 1
        return [(int(g[s]), p[s:e], y[s]) for s, e in zip(np.r_[0, cut], np.r_[cut, len(g)]) if e - s >= 2]

    def load_hivemind():
        out = []
        for f in sorted(glob.glob(HM_CACHE)):
            ev = [json.loads(l) for l in open(f)]
            ps = [float(e["win_probability"]) for e in ev if e.get("win_probability") is not None]
            vic = [e for e in ev if e["event_type"] == "victory"]
            if len(ps) >= 3 and vic:
                out.append((ev[0]["game_id"], np.array(ps), 1.0 if vic[0]["values"][0].lower() == "blue" else 0.0))
        return out

    def load_chapter_models():
        pref, hm = [], []
        for f in glob.glob(CHAPTERS):
            for c in json.load(gzip.open(f))["chapters"]:
                mt = c.get("model_timelines", {})
                if "current_preferred_model" not in mt or len(mt["current_preferred_model"]) < 3:
                    continue
                y = 1.0 if c["winner"] == "blue" else 0.0
                pref.append((c["game_id"], np.array([x["p"] for x in mt["current_preferred_model"]]), y))
                hm.append((c["game_id"], np.array([x["p"] for x in c["win_timeline"]]), y))
        return pref, hm

    kq = {n: load_pred(n) for n in ["unseen", "tail", "tourn", "tourn26", "hmmatch"]}
    hm_all = load_hivemind()
    _ids = {g for g, *_ in kq["hmmatch"]}
    hm_match = [x for x in hm_all if x[0] in _ids]
    pref_chap, hm_chap = load_chapter_models()
    return hm_all, hm_chap, hm_match, kq, pref_chap


@app.cell
def _(np):
    def path(p, y):
        return np.r_[p, y]

    def qv_ratio(games, B=1000, seed=0):
        qv = np.array([np.sum(np.diff(path(p, y)) ** 2) for _, p, y in games])
        den = np.array([p[0] * (1 - p[0]) for _, p, _ in games])
        idx = np.random.default_rng(seed).integers(0, len(games), (B, len(games)))
        rb = qv[idx].sum(1) / den[idx].sum(1)
        return qv.sum() / den.sum(), np.percentile(rb, 2.5), np.percentile(rb, 97.5)

    def increments(games):
        P = np.concatenate([p for _, p, y in games for p in [path(p, y)[:-1]]])
        D = np.concatenate([np.diff(path(p, y)) for _, p, y in games])
        return P, D

    def lag_corr(games, k):
        a = np.concatenate([np.diff(p)[:-k] for _, p, _ in games if len(p) > k + 1])
        b = np.concatenate([np.diff(p)[k:] for _, p, _ in games if len(p) > k + 1])
        return np.corrcoef(a, b)[0, 1]

    def ema(p, a):
        out = np.empty_like(p); out[0] = p[0]
        for i in range(1, len(p)):
            out[i] = a * p[i] + (1 - a) * out[i - 1]
        return out
    return ema, increments, lag_corr, qv_ratio


@app.cell
def _(hm_all, hm_chap, hm_match, increments, kq, lag_corr, np, pref_chap, qv_ratio):
    rows = [
        ("KQuity", "Matched set (same games as HiveMind)", kq["hmmatch"]),
        ("HiveMind", "Matched set", hm_match),
        ("KQuity", "Unseen quality-filtered games", kq["unseen"]),
        ("KQuity", "Low-quality tail of the filtered pool", kq["tail"]),
        ("KQuity", "Late-tournament holdout", kq["tourn"]),
        ("KQuity", "2026 tournament holdout (wide)", kq["tourn26"]),
        ("HiveMind", "All cached stream games", hm_all),
        ("KQuity preferred", "Stream chapters (small)", pref_chap),
        ("HiveMind", "Stream chapters (small)", hm_chap),
    ]
    summary = []
    for model, label, g in rows:
        r, lo, hi = qv_ratio(g)
        P, D = increments(g)
        slope = np.polyfit(P, D, 1)[0]
        summary.append(dict(model=model, set=label, games=len(g), states=int(sum(len(x[1]) for x in g)),
                            R=round(r, 3), lo=round(lo, 3), hi=round(hi, 3),
                            slope=round(slope, 4), lag1=round(lag_corr(g, 1), 3)))
    return (summary,)


@app.cell(hide_code=True)
def _(mo, summary):
    _m = {(s["model"], s["set"]): s for s in summary}
    _k = _m[("KQuity", "Matched set (same games as HiveMind)")]
    _h = _m[("HiveMind", "Matched set")]
    _t = _m[("KQuity", "Low-quality tail of the filtered pool")]
    mo.md(f"""
    ## Result: KQuity is close to a martingale; HiveMind jitters about 50% too much

    On the same {_k['games']:,} held-out games, the KQuity stand-in has **R = {_k['R']:.2f}**
    ({_k['lo']:.2f}–{_k['hi']:.2f}) while HiveMind's built-in win probability has **R = {_h['R']:.2f}**
    ({_h['lo']:.2f}–{_h['hi']:.2f}). Both linear drift slopes are tiny ({_k['slope']:+.4f} and {_h['slope']:+.4f}),
    but the single slope hides HiveMind's real problem: binned by p (next section), HiveMind drifts *back toward 50%*
    from both sides, by up to half a point per event near p = 0.4 and 0.6. Its moves overshoot and are then partly taken back,
    which is also why successive moves are more negatively correlated (lag-1 r = {_h['lag1']:.3f} vs {_k['lag1']:.3f}).
    KQuity's binned drift stays within about ±0.001 of zero.
    The low-quality tail of the filtered pool has the lowest R ({_t['R']:.2f}), so KQuity reacts relatively more slowly on sloppier games.
    """)
    return


@app.cell
def _(HM_C, INK, KQ_C, MUTED, plt, summary):
    def _forest():
        fig, ax = plt.subplots(figsize=(8.5, 4.6))
        col = {"KQuity": KQ_C, "HiveMind": HM_C, "KQuity preferred": "#00b894"}
        for i, s in enumerate(summary[::-1]):
            ax.plot([s["lo"], s["hi"]], [i, i], color=col[s["model"]], lw=2, solid_capstyle="round")
            ax.plot(s["R"], i, "o", ms=8, color=col[s["model"]], mec="white", mew=2)
            ax.text(s["hi"] + 0.02, i, f"{s['R']:.2f}", va="center", fontsize=10, color=INK)
        ax.set_yticks(range(len(summary)))
        ax.set_yticklabels([f"{s['model']}: {s['set']} ({s['games']:,})" for s in summary[::-1]], fontsize=9.5)
        ax.axvline(1, color=MUTED, lw=1, ls="--")
        ax.set_xlabel("R = Σ(Δp)² / Σ p₀(1−p₀)    (1 = martingale)")
        ax.grid(axis="y", visible=False)
        ax.set_title("Quadratic variation ratio, 95% game bootstrap", loc="left", fontsize=12, color=INK)
        fig.tight_layout()
        return fig
    _forest()
    return


@app.cell
def _(pd, summary):
    pd.DataFrame(summary).rename(columns={"lo": "R 2.5%", "hi": "R 97.5%", "slope": "slope Δp~p", "lag1": "lag-1 corr"})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Drift: E[Δp | p] should be flat at zero

    Binned mean increment, with ±2 standard errors. Under a martingale every bin sits on zero.
    A pull toward 0.5 from both sides (positive below 0.5, negative above) means the model overreacts and then reverts;
    a straight-line fit of Δp on p averages this S-shape away, so look at the bins, not just the slope.
    """)
    return


@app.cell
def _(HM_C, KQ_C, MUTED, hm_match, increments, kq, np, plt):
    def _binned(games, bins):
        P, D = increments(games)
        k = np.clip(np.digitize(P, bins) - 1, 0, len(bins) - 2)
        m = np.array([D[k == i].mean() for i in range(len(bins) - 1)])
        se = np.array([D[k == i].std() / np.sqrt((k == i).sum()) for i in range(len(bins) - 1)])
        v = np.array([(D[k == i] ** 2).mean() for i in range(len(bins) - 1)])
        return m, se, v

    _bins = np.linspace(0, 1, 21); _x = (_bins[:-1] + _bins[1:]) / 2
    _fig, _ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for _g, _c, _n in [(kq["hmmatch"], KQ_C, "KQuity"), (hm_match, HM_C, "HiveMind")]:
        _m, _se, _v = _binned(_g, _bins)
        _ax[0].fill_between(_x, _m - 2 * _se, _m + 2 * _se, color=_c, alpha=0.18, lw=0)
        _ax[0].plot(_x, _m, color=_c, label=_n)
        _ax[1].plot(_x, _v, color=_c, label=_n)
    _ax[0].axhline(0, color=MUTED, lw=1, ls="--")
    _ax[0].set_xlabel("p (blue win prob) before the step"); _ax[0].set_ylabel("mean Δp")
    _ax[0].set_title("Drift E[Δp | p]", loc="left", fontsize=12); _ax[0].legend(frameon=False)
    _ax[1].set_xlabel("p before the step"); _ax[1].set_ylabel("mean (Δp)²")
    _ax[1].set_title("Step variance E[(Δp)² | p]: largest near 50%", loc="left", fontsize=12)
    _fig.tight_layout(); _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## When in the game does p move?

    Share of each game's quadratic variation accrued by each tenth of the game (by event index), pooled over the matched set.
    A Brownian margin mapped through a fixed-horizon link moves most late; KQ adds jumps on top.
    """)
    return


@app.cell
def _(HM_C, KQ_C, hm_match, kq, np, plt):
    def _by_decile(games):
        tot = np.zeros(10)
        for _, p, y in games:
            d2 = np.diff(np.r_[p, y]) ** 2
            q = np.minimum((np.arange(len(d2)) / len(d2) * 10).astype(int), 9)
            tot += np.bincount(q, d2, minlength=10)
        return tot / tot.sum()

    _fig, _ax = plt.subplots(figsize=(8.5, 3.4))
    _x = np.arange(10)
    _ax.bar(_x - 0.2, _by_decile(kq["hmmatch"]), 0.38, color=KQ_C, label="KQuity")
    _ax.bar(_x + 0.2, _by_decile(hm_match), 0.38, color=HM_C, label="HiveMind")
    _ax.set_xticks(_x, [f"{10*i}–{10*i+10}%" for i in range(10)], fontsize=9)
    _ax.set_ylabel("share of Σ(Δp)²"); _ax.set_xlabel("fraction of the game (event index)")
    _ax.legend(frameon=False); _ax.grid(axis="x", visible=False)
    _fig.tight_layout(); _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Jumps, not diffusion

    If p were a sampled diffusion, moves would be roughly Gaussian and no small set of steps would dominate.
    Here a few events carry most of the variation: below is the share of total Σ(Δp)² carried by the largest
    x% of steps (KQuity matched set), against what Gaussian steps with the same variance would give.
    """)
    return


@app.cell
def _(INK, KQ_C, MUTED, increments, kq, mo, np, plt):
    _P, _D = increments(kq["hmmatch"])
    _s = np.sort(_D ** 2)[::-1]; _cum = np.cumsum(_s) / _s.sum()
    _g = np.sort(np.random.default_rng(1).normal(0, _D.std(), len(_D)) ** 2)[::-1]; _gc = np.cumsum(_g) / _g.sum()
    _f = np.arange(1, len(_s) + 1) / len(_s)
    _fig, _ax = plt.subplots(figsize=(7, 3.6))
    _ax.plot(_f * 100, _cum, color=KQ_C, label="KQuity steps")
    _ax.plot(_f * 100, _gc, color=MUTED, ls="--", label="Gaussian, same variance (simulated)")
    _ax.set_xscale("log"); _ax.set_xlim(0.01, 100)
    _ax.set_xlabel("largest x% of steps"); _ax.set_ylabel("share of Σ(Δp)²"); _ax.legend(frameon=False)
    _fig.tight_layout()
    _top1 = _cum[int(0.01 * len(_s))]; _top5 = _cum[int(0.05 * len(_s))]
    _kurt = ((_D - _D.mean()) ** 4).mean() / _D.var() ** 2
    mo.vstack([_fig, mo.md(f"The top 1% of KQuity steps carry **{_top1:.0%}** of the quadratic variation and the top 5% carry "
                           f"**{_top5:.0%}** (Gaussian: {_gc[int(0.01*len(_g))]:.0%} and {_gc[int(0.05*len(_g))]:.0%}). "
                           f"Step kurtosis is {_kurt:.0f} (Gaussian: 3).")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Caution: R is easy to push down by lagging

    Apply an exponential moving average p̃ₜ = α·pₜ + (1 − α)·p̃ₜ₋₁ to each path and recompute R
    and the per-state log loss. Smoothing spreads each jump over several events, and splitting a jump shrinks its
    squared size, so R falls fast, below 1 at α = 0.8 for KQuity, while log loss barely moves.
    R measures how rough the path is relative to its endpoints, not accuracy, so read it next to log loss.
    It also says HiveMind's extra roughness is not costing it much log loss on its own: KQuity's edge in log loss
    is about the same at every α.
    """)
    return


@app.cell
def _(HM_C, KQ_C, MUTED, ema, hm_match, kq, np, plt, qv_ratio):
    def _sweep(games, alphas):
        out = []
        for a in alphas:
            sm = [(g, ema(p, a), y) for g, p, y in games]
            r = qv_ratio(sm, B=1)[0]
            P = np.clip(np.concatenate([p for _, p, _ in sm]), 1e-4, 1 - 1e-4)
            Y = np.concatenate([np.full(len(p), y) for _, p, y in sm])
            out.append((r, -np.mean(Y * np.log(P) + (1 - Y) * np.log(1 - P))))
        return np.array(out)

    _alphas = np.array([1.0, 0.8, 0.6, 0.45, 0.3, 0.2])
    _k = _sweep(kq["hmmatch"], _alphas); _h = _sweep(hm_match, _alphas)
    _fig, _ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for _a, _c, _n in [(_k, KQ_C, "KQuity"), (_h, HM_C, "HiveMind")]:
        _ax[0].plot(_alphas, _a[:, 0], "o-", color=_c, label=_n, ms=6, mec="white", mew=1.5)
        _ax[1].plot(_alphas, _a[:, 1], "o-", color=_c, label=_n, ms=6, mec="white", mew=1.5)
    _ax[0].axhline(1, color=MUTED, ls="--", lw=1)
    for _x in _ax:
        _x.invert_xaxis(); _x.set_xlabel("EMA α (1 = raw)")
    _ax[0].set_ylabel("R"); _ax[0].set_title("Quadratic variation ratio", loc="left", fontsize=12)
    _ax[1].set_ylabel("per-state log loss"); _ax[1].set_title("Log loss of smoothed p", loc="left", fontsize=12)
    _ax[0].legend(frameon=False); _fig.tight_layout()
    smooth_tbl = [dict(alpha=float(a), R_kquity=round(k[0], 3), logloss_kquity=round(k[1], 4),
                       R_hivemind=round(h[0], 3), logloss_hivemind=round(h[1], 4)) for a, k, h in zip(_alphas, _k, _h)]
    _fig
    return (smooth_tbl,)


@app.cell
def _(pd, smooth_tbl):
    pd.DataFrame(smooth_tbl)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Successive moves should be uncorrelated

    Correlation between Δpₜ and Δpₜ₊ₖ within a game. A martingale has zero at every lag.
    Negative values mean moves get partly taken back.
    """)
    return


@app.cell
def _(HM_C, KQ_C, MUTED, hm_match, kq, lag_corr, np, plt):
    _lags = np.arange(1, 9)
    _fig, _ax = plt.subplots(figsize=(7, 3.2))
    _ax.plot(_lags, [lag_corr(kq["hmmatch"], k) for k in _lags], "o-", color=KQ_C, label="KQuity", ms=6, mec="white", mew=1.5)
    _ax.plot(_lags, [lag_corr(hm_match, k) for k in _lags], "o-", color=HM_C, label="HiveMind", ms=6, mec="white", mew=1.5)
    _ax.axhline(0, color=MUTED, ls="--", lw=1)
    _ax.set_xlabel("lag (events)"); _ax.set_ylabel("corr(Δpₜ, Δpₜ₊ₖ)"); _ax.legend(frameon=False)
    _fig.tight_layout(); _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Caveats

    * The KQuity numbers come from a **retrained stand-in**, not the exact preferred model (not in the public repos).
      On the 33 stream games scored by the real preferred model, R is higher (see the forest plot),
      but that sample is too small to separate it from the stand-in, and those timelines include states before 5 s
      that the codec path drops. Re-running this notebook on the preferred model's `kq predict` output is a one-line change.
    * R ≈ 1 is necessary, not sufficient: a model that ignores everything until the end can also hit 1.
      Pair it with log loss and the drift and lag plots.
    * Steps are per event, not per second, so "late in the game" is by event index.
    * The low-quality tail has the lowest R of the KQuity sets, so the model reacts relatively slowly on sloppier games
      than the ones it trained on.
    * No per-player data is used or shown.
    """)
    return


if __name__ == "__main__":
    app.run()

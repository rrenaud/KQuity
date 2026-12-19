"""Explainable Boosting Machine (EBM) win-probability model for the CF viz.

The EBM is additive in logit space, so every prediction decomposes into
per-term contributions:  logit P(blue) = intercept + sum_t f_t(x).
`EBMPredictor` wraps a fitted interpret ExplainableBoostingClassifier with
the same `.predict(X) -> P(blue wins)` interface as a LightGBM Booster, plus
`.contributions(X)` for the per-term breakdown.

With `symmetrize=True` (default) the prediction is made exactly Blue/Gold
symmetric:  logit_sym(x) = (logit(x) - logit(swap(x))) / 2.  This stays
additive: term t contributes (f_t(x) - f_t(swap(x))) / 2 and the intercept
cancels, so P(x) + P(swap(x)) = 1 exactly and contributions still sum to the
logit.
"""

import pickle
from typing import Any

import numpy as np
import numpy.typing as npt

from symmetry import SWAP_PERM, SWAP_SIGN

_TEAM = (['eggs', 'berries', 'n_warriors', 'n_speed_warriors']
         + [f'w{i}_{a}' for i in range(1, 5)
            for a in ('bot', 'food', 'speed', 'wings')])

# Order matches fast_materialize._vectorize_state (52-feature layout).
# Worker slots w1..w4 are sorted by power ascending (w4 = strongest).
FEATURE_NAMES: list[str] = (
    [f'blue_{n}' for n in _TEAM]
    + [f'gold_{n}' for n in _TEAM]
    + [f'maiden_{i}' for i in range(5)]
    + ['map_day', 'map_night', 'map_dusk', 'map_twilight']
    + ['snail_pos', 'snail_vel', 'berries_available']
)
assert len(FEATURE_NAMES) == 52



def _feature_group(name: str) -> str:
    """Game concept a feature belongs to, for grouped contributions."""
    for team in ('blue', 'gold'):
        if name.startswith(team + '_'):
            rest = name[len(team) + 1:]
            if rest in ('eggs', 'berries'):
                return f'{team}_{rest}'
            if rest.startswith('n_') or rest.endswith(('_speed', '_wings')):
                return f'{team}_warriors'
            return f'{team}_workers'  # bot / carrying-food flags
    if name.startswith('maiden_'):
        return 'maidens'
    if name.startswith('map_'):
        return 'map'
    if name.startswith('snail_'):
        return 'snail'
    return name  # berries_available


GROUP_NAMES: list[str] = list(dict.fromkeys(_feature_group(n) for n in FEATURE_NAMES))


def _sigmoid(z: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return 1.0 / (1.0 + np.exp(-z))


def _swap(X: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    return (X[:, SWAP_PERM] * SWAP_SIGN).astype(np.float32)


class EBMPredictor:
    """LightGBM-Booster-compatible wrapper around a fitted EBM classifier."""

    def __init__(self, ebm: Any, symmetrize: bool = True) -> None:
        self.ebm = ebm
        self.symmetrize = symmetrize
        n = len(ebm.term_features_)
        # Contribution columns, as feature-index tuples. Under symmetrize, the
        # mirrored half -f_t(swap(x))/2 reads the *other* team's features, so
        # it is credited to the mirror term (blue_eggs <-> gold_eggs, ...).
        # A mirrored interaction the EBM didn't select gets its own column.
        self.term_features: list[tuple[int, ...]] = [tuple(f) for f in ebm.term_features_]
        self._mirror_col = np.arange(n)
        if symmetrize:
            index = {frozenset(f): t for t, f in enumerate(self.term_features)}
            for t, feats in enumerate(ebm.term_features_):
                m = frozenset(SWAP_PERM[i] for i in feats)
                if m not in index:
                    index[m] = len(self.term_features)
                    self.term_features.append(tuple(sorted(m)))
                self._mirror_col[t] = index[m]
        self.term_names: list[str] = [' & '.join(FEATURE_NAMES[i] for i in f)
                                      for f in self.term_features]
        gm = np.zeros((len(self.term_features), len(GROUP_NAMES)))
        for t, feats in enumerate(self.term_features):
            for i in feats:
                gm[t, GROUP_NAMES.index(_feature_group(FEATURE_NAMES[i]))] += 1 / len(feats)
        self._group_matrix = gm

    def contributions(self, X: npt.ArrayLike) -> tuple[npt.NDArray[np.float64], float]:
        """Per-term logit contributions, shape (n, len(term_names)), and the intercept.

        logit P(blue wins) = intercept + contributions.sum(axis=1).
        """
        X = np.asarray(X, dtype=np.float32)
        c = self.ebm.eval_terms(X)
        if not self.symmetrize:
            return c, float(np.ravel(self.ebm.intercept_)[0])
        out = np.zeros((len(X), len(self.term_features)))
        out[:, :c.shape[1]] = 0.5 * c
        np.add.at(out.T, self._mirror_col, -0.5 * self.ebm.eval_terms(_swap(X)).T)
        return out, 0.0

    def group_contributions(self, X: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Contributions summed into game-concept groups (GROUP_NAMES order).

        An interaction term spanning two groups is split half/half, so the
        groups still sum to the logit (minus the intercept). Unlike raw terms,
        groups don't show the cancelling +/- pairs that the correlated,
        power-sorted worker-slot features produce.
        """
        c, _ = self.contributions(X)
        return c @ self._group_matrix

    def decision_function(self, X: npt.ArrayLike) -> npt.NDArray[np.float64]:
        c, b = self.contributions(X)
        return b + c.sum(axis=1)

    def predict(self, X: npt.ArrayLike) -> npt.NDArray[np.float64]:
        return _sigmoid(self.decision_function(X))


def load_ebm(path: str, symmetrize: bool = True) -> EBMPredictor:
    with open(path, 'rb') as f:
        return EBMPredictor(pickle.load(f), symmetrize=symmetrize)


def load_win_model(path: str) -> Any:
    """Load EBM, preferred CatBoost, or LightGBM (resolving CatBoost symlinks)."""
    from pathlib import Path
    if Path(path).resolve().suffix == '.cbm':
        from win_model import load_win_model as load_catboost
        return load_catboost(path)
    if path.endswith('.pkl'):
        return load_ebm(path)
    import lightgbm as lgb
    return lgb.Booster(model_file=path)


def export_shapes(ebm: Any) -> dict[str, Any]:
    """Shape functions as JSON-able tables for the viz.

    Main effects: bin edges (cuts) and per-bin logit scores. Interactions:
    2-D score grid over the two features' bins. Scores include the
    missing/unknown bins interpret adds at each end; `cuts` has
    len(scores) - 3 entries for continuous features (index 0 = missing,
    1..len(cuts)+1 = regular bins, last = unknown).
    """
    terms = []
    for t, feats in enumerate(ebm.term_features_):
        entry: dict[str, Any] = {
            'name': ebm.term_names_[t],
            'features': [FEATURE_NAMES[i] for i in feats],
            'importance': float(ebm.term_importances()[t]),
            'scores': np.asarray(ebm.term_scores_[t]).tolist(),
        }
        bins = []
        for i in feats:
            levels = ebm.bins_[i]
            # Interactions may use the coarser second binning level.
            b = levels[min(len(feats) - 1, len(levels) - 1)]
            bins.append(b.tolist() if isinstance(b, np.ndarray)
                        else {str(k): int(v) for k, v in b.items()})
        entry['cuts'] = bins
        terms.append(entry)
    terms.sort(key=lambda e: -e['importance'])
    return {
        'intercept': float(np.ravel(ebm.intercept_)[0]),
        'feature_names': FEATURE_NAMES,
        'terms': terms,
    }

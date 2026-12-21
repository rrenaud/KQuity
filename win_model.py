"""Load win-probability models with the feature layout they were trained on."""
from pathlib import Path
import hashlib
import json
import numpy as np


_PREFERRED_WEIGHTS = json.loads((Path(__file__).resolve().parent / 'models/catboost_599/berry_weights.json').read_text())
_MAP_NAMES = ('map_day', 'map_night', 'map_dusk', 'map_twilight')


def preferred_berry_counts(food_dep, map_idx):
    """Use the exact weights embedded in the selected CatBoost training run."""
    weights = _PREFERRED_WEIGHTS[_MAP_NAMES[map_idx]]
    out = []
    for team in (0, 1):
        value = 12.0
        for i, weight in enumerate(weights):
            if not food_dep[team][i]:
                value -= weight
        out.append(value)
    return out


class WinModel:
    """n_features: 52 (LightGBM), 54 (CatBoost, + berry difficulty) or 60 (CatBoost, + the 6 game-history
    columns of history_features.py). Materialize with berry_difficulty=model.berry_difficulty,
    berry_weights=model.berry_weights, history=model.history."""

    def __init__(self, model, berry_difficulty: bool, berry_weights=None, history: bool = False):
        self.model = model
        self.berry_difficulty = berry_difficulty
        self.history = history
        self.n_features = 60 if history else 54 if berry_difficulty else 52
        self.berry_weights = ([_PREFERRED_WEIGHTS[n] for n in _MAP_NAMES]
                              if berry_difficulty else None)

    def predict(self, X, raw_score: bool = False, **kwargs):
        expected = self.n_features
        if X.ndim != 2 or X.shape[1] != expected:
            raise ValueError(f'model requires {expected} features, got {X.shape}')
        if self.berry_difficulty:
            if raw_score:
                return np.asarray(self.model.predict(X, prediction_type='RawFormulaVal', **kwargs))
            return np.asarray(self.model.predict_proba(X, **kwargs))[:, 1]
        return self.model.predict(X, raw_score=raw_score, **kwargs)


CV_FOLDS = 5
CV_DIR = Path(__file__).resolve().parent / 'models/catboost_nl90_cv'


def cv_fold(game_id) -> int:
    """Fold whose CV model never saw this game (it was trained without game_id % CV_FOLDS == fold)."""
    return int(game_id) % CV_FOLDS


def load_cv_win_models(directory: str | Path = CV_DIR) -> list['WinModel']:
    """The 5 held-out variants of the preferred model (default: CatBoost-60, model_experiments/history_nl90/build_nl90.py;
    models/catboost_berryfix_cv holds those of the previous CatBoost-54)."""
    return [load_win_model(Path(directory) / f'fold{k}' / 'model.cbm') for k in range(CV_FOLDS)]


def predict_held_out(models: list['WinModel'], X, game_ids, **kwargs) -> np.ndarray:
    """P(gold wins) for each row from the fold model that held out that row's game."""
    folds = np.asarray(game_ids, dtype=np.int64) % CV_FOLDS
    out = np.empty(len(folds), dtype=np.float64)
    for k in np.unique(folds):
        rows = folds == k
        out[rows] = models[k].predict(X[rows], **kwargs)
    return out


def load_win_model(path: str | Path) -> WinModel:
    """Load CatBoost .cbm or legacy LightGBM; resolve symlinks before detection."""
    path = Path(path).resolve(strict=True)
    if path.suffix == '.cbm':
        weights = path.parent / 'berry_weights.json'
        expected_hash = '135f95bdac656b8641d07502b1fd280f035239b4bc326b443cb27196879e9f0a'
        if not weights.is_file() or hashlib.sha256(weights.read_bytes()).hexdigest() != expected_hash:
            raise ValueError(f'CatBoost model {path} must be accompanied by matching berry_weights.json')
        from catboost import CatBoostClassifier
        model = CatBoostClassifier().load_model(str(path))
        if len(model.feature_names_) not in (54, 60):
            raise ValueError(f'unsupported CatBoost feature count: {len(model.feature_names_)}')
        weights_by_map = json.loads(weights.read_text())
        return WinModel(model, berry_difficulty=True, berry_weights=weights_by_map,
                        history=len(model.feature_names_) == 60)
    import lightgbm as lgb
    model = lgb.Booster(model_file=str(path))
    if model.num_feature() != 52:
        raise ValueError(f'unsupported LightGBM feature count: {model.num_feature()}')
    return WinModel(model, berry_difficulty=False)

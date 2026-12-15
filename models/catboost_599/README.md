# Preferred CatBoost win model

`model.cbm` is the 599-tree, seed-0 candidate from `model_experiments/future_recipe` trained on the pre-2026-01-16 quality-ranked games, with 10% of games held out for early stopping. This is the tested historical model, not a retrain on the newest games. `berry_weights.json` contains the exact unrounded pre-cutoff weights used to create its 54 training features. The model and weights must be kept together.

- Model SHA-256: `526821f8d65bd0ca0a763435ce62c0b7d2c4fd5c401cb8581fecb68b31b7db7e`
- Weights SHA-256: `135f95bdac656b8641d07502b1fd280f035239b4bc326b443cb27196879e9f0a`
- `evaluation.json` records the original fresh-2026 holdout evaluation against the previous preferred model.

Load with `win_model.load_win_model` and request `berry_difficulty=True` when materializing events. Predictions are P(blue wins). The model requires CatBoost (`catboost==1.2.10` was used for evaluation). Berry what-if export enumerates currently open holes and returns the minimum and maximum probability change; a final berry produces an exact win. The model-specific weights are distinct from the generic `berry_difficulty_weights.json`.

On branch skill-catboost-cloud there is no win_model.py: load with catboost.CatBoostClassifier().load_model(...) and materialize with these weights installed, as model_experiments/skill_catboost/run.py does.

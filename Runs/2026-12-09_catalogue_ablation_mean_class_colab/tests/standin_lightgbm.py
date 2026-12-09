"""A throw-away stand-in `lightgbm` module for plumbing tests on a machine without LightGBM.

scikit-learn's histogram gradient boosting (NaN-native, like LightGBM) behind the `LGBMRegressor` name, with the `booster_.feature_importance` the frozen
`fit_model` asks for.  It records the constructor keyword arguments so that tests can compare them with `abl_models_mc.lightgbm_params`.  It says NOTHING
about LightGBM's numbers; the real LightGBM is exercised on Colab only.
"""
import sys
import types

import numpy as np


class _Booster:
    def __init__(self, n_features):
        self.n = n_features

    def feature_importance(self, importance_type="split"):
        return np.ones(self.n)


class StandInRegressor:
    last_params = None
    all_params = []
    seed_dependent = False                     # True: early stopping on a random validation split, so that the seeds give different models

    def __init__(self, **params):
        StandInRegressor.last_params = dict(params)
        StandInRegressor.all_params.append(dict(params))
        from sklearn.ensemble import HistGradientBoostingRegressor
        self.est = HistGradientBoostingRegressor(max_iter=params["n_estimators"], learning_rate=params["learning_rate"], max_leaf_nodes=params["num_leaves"],
                                                 min_samples_leaf=max(1, int(params.get("min_child_samples", 20))), random_state=params["random_state"],
                                                 early_stopping=bool(StandInRegressor.seed_dependent), validation_fraction=0.2)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.est.fit(X, np.asarray(y, dtype=float))
        self.booster_ = _Booster(X.shape[1])
        return self

    def predict(self, X):
        return self.est.predict(np.asarray(X, dtype=float))


class StandInClassifier(StandInRegressor):
    pass


def make_module(version="0.0-stand-in"):
    mod = types.ModuleType("lightgbm")
    mod.LGBMRegressor = StandInRegressor
    mod.LGBMClassifier = StandInClassifier
    mod.__version__ = version
    return mod


def install(version="0.0-stand-in"):
    mod = make_module(version)
    sys.modules["lightgbm"] = mod
    return mod

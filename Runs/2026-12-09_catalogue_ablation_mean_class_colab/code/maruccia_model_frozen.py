"""Maruccia-inspired LightGBM and a random forest comparator."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


PAPER_BASE = {
    "base": {"learning_rate": 0.2, "n_estimators": 800, "num_leaves": 25},
    "selected": {"learning_rate": 0.2, "n_estimators": 800, "num_leaves": 40},
}


class TrainingTransform:
    """Fit the paper's z-score transform and optionally select training features."""

    def __init__(self, selection, seed, jobs, boruta_iterations, task):
        self.selection = selection
        self.seed = seed
        self.jobs = jobs
        self.boruta_iterations = boruta_iterations
        self.task = task

    def fit(self, X, y):
        # StandardScaler ignores NaNs in fit and preserves them in transform.
        # A constant observed value can still distinguish missing rows.
        varies = (X.nunique() > 1) | X.isna().any()
        usable = X.columns[X.notna().any() & varies]
        if len(usable) == 0:
            raise ValueError("No nonconstant features with observed training values.")
        self.usable_features = list(usable)
        self.dropped_features = X.columns.difference(usable, sort=False).tolist()
        self.scaler = StandardScaler().fit(X[self.usable_features])
        self.features_ = self.usable_features.copy()
        self.tentative_features = []
        if self.selection == "boruta":
            from boruta import BorutaPy

            scaled = self.transform(X).to_numpy()
            # The forest and its shadow comparison use a training-set median.
            # The final LightGBM receives the original missingness in these columns.
            forest_type = RandomForestRegressor if self.task == "regression" else RandomForestClassifier
            selector = BorutaPy(
                forest_type(max_depth=5, n_jobs=self.jobs),
                n_estimators=100,
                random_state=self.seed,
                max_iter=self.boruta_iterations,
            ).fit(SimpleImputer(strategy="median").fit_transform(scaled), y)
            self.features_ = usable[selector.support_].tolist()
            self.tentative_features = usable[selector.support_weak_].tolist()
            if not self.features_:
                raise ValueError("Boruta confirmed no features on these training rows.")
        return self

    def transform(self, X):
        values = _numeric_frame(X)[self.usable_features]
        scaled = pd.DataFrame(
            self.scaler.transform(values), columns=self.usable_features, index=X.index
        )
        return scaled[self.features_]


class FittedMaruccia:
    task = "classification"

    def __init__(self, transform, estimator, task):
        self.transform = transform
        self.estimator = estimator
        self.task = task
        if task == "classification":
            self.classes_ = estimator.classes_

    def predict_raw(self, X):
        return self.estimator.predict(self.transform.transform(X))

    def predict(self, X):
        predicted = self.predict_raw(X)
        return np.clip(predicted, 1.0, 2.0) if self.task == "regression" else predicted

    def predict_proba(self, X):
        if self.task == "regression":
            raise AttributeError("Class probabilities are available for classification only.")
        return self.estimator.predict_proba(self.transform.transform(X))


def _numeric_frame(X):
    if not isinstance(X, pd.DataFrame) or X.columns.has_duplicates:
        raise ValueError("X must be a DataFrame with unique feature names.")
    return X.astype(float).replace([np.inf, -np.inf], np.nan)


def _lightgbm(params, seed, device, jobs, task):
    from lightgbm import LGBMClassifier, LGBMRegressor

    runtime = {"deterministic": True, "force_col_wise": True} if device == "cpu" else {}
    estimator_type = LGBMRegressor if task == "regression" else LGBMClassifier
    return estimator_type(
        **params,
        **runtime,
        objective="regression" if task == "regression" else "binary",
        device_type=device,
        random_state=seed,
        n_jobs=jobs,
        verbosity=-1,
    )


def fit_model(
    X,
    y,
    groups,
    *,
    seed,
    device="cpu",
    jobs=1,
    selection="all",
    boruta_iterations=100,
    estimator="lightgbm",
    feature_set="base",
    task="classification",
    overrides=None,
):
    """Fit on training rows only and return (model, JSON-serializable metadata).

    Use the published base parameter space settings from Table 3. Optional
    Boruta uses random forest impurity importance and fits only on the rows
    supplied by the caller. Groups are accepted for split-aware callers.
    """
    if task not in {"classification", "regression"}:
        raise ValueError("task must be classification or regression.")
    if estimator not in {"lightgbm", "random_forest"}:
        raise ValueError("estimator must be lightgbm or random_forest.")
    if estimator == "random_forest" and device != "cpu":
        raise ValueError("The scikit-learn random forest requires device=cpu.")
    if device not in {"cpu", "cuda"}:
        raise ValueError("device must be cpu or cuda.")
    if feature_set not in PAPER_BASE:
        raise ValueError("feature_set must be base or selected.")
    if selection not in {"all", "boruta"}:
        raise ValueError("selection must be all or boruta.")
    if selection == "boruta" and feature_set == "selected":
        raise ValueError("Boruta requires the base feature set.")
    X = _numeric_frame(X)
    y = np.asarray(y)
    if y.shape != (len(X),):
        raise ValueError("y must contain one label per row.")
    if task == "regression":
        y = y.astype(float)
        if not len(y) or not (np.isfinite(y) & (y >= 1.0) & (y <= 2.0)).all():
            raise ValueError("Regression labels must be finite class scores in [1, 2].")
    elif set(np.unique(y)) != {0, 1}:
        raise ValueError("Classification labels must include both binary classes 0 and 1.")
    transform = TrainingTransform(selection, seed, jobs, boruta_iterations, task).fit(X, y)
    transformed = transform.transform(X)
    overrides = dict(overrides or {})
    allowed = ({"learning_rate", "n_estimators", "num_leaves", "min_child_samples"}
               if estimator == "lightgbm" else {"n_estimators", "min_samples_leaf", "max_features"})
    if overrides.keys() - allowed:
        raise ValueError(f"Unsupported {estimator} parameters: {overrides.keys() - allowed}")
    if estimator == "lightgbm":
        parameter_set = "selected" if selection == "boruta" else feature_set
        params = PAPER_BASE[parameter_set].copy()
        paper_columns = "all" if parameter_set == "base" else "selected"
        parameter_source = f"Maruccia Table 3 base PS, {paper_columns} features"
        if task == "regression":
            parameter_source += ", adapted to squared-error regression"
        params.update(overrides)
        fitted = _lightgbm(params, seed, device, jobs, task).fit(transformed, y)
        gain = fitted.booster_.feature_importance(importance_type="gain")
        split = fitted.booster_.feature_importance(importance_type="split")
        importances = [
            {"feature": feature, "gain": float(g), "split": int(s)}
            for feature, g, s in zip(transform.features_, gain, split)
        ]
        importance_kind = "lightgbm_gain_and_split"
        missing_treatment = "lightgbm_native"
    else:
        # Use a fixed, seeded sklearn reference with no tuning on held-out rows.
        params = {"n_estimators": 100, **overrides}
        parameter_source = "scikit-learn random forest defaults"
        forest_type = RandomForestRegressor if task == "regression" else RandomForestClassifier
        forest = forest_type(**params, random_state=seed, n_jobs=jobs)
        fitted = make_pipeline(SimpleImputer(strategy="median"), forest).fit(transformed, y)
        importances = [
            {"feature": feature, "mean_decrease_impurity": float(importance)}
            for feature, importance in zip(transform.features_, forest.feature_importances_)
        ]
        importance_kind = "random_forest_mean_decrease_impurity"
        missing_treatment = "training_median"
    metadata = {
        "estimator": estimator,
        "task": task,
        "sample_weights": "equal",
        "prediction_clip": [1.0, 2.0] if task == "regression" else None,
        "device": device,
        "seed": int(seed),
        "jobs": int(jobs),
        "feature_set": feature_set,
        "selection": selection,
        "selected_features": transform.features_,
        "constant_or_unobserved_features": transform.dropped_features,
        "tentative_features": transform.tentative_features,
        "parameters": params,
        "parameter_source": parameter_source,
        "parameter_overrides": overrides,
        "importance_kind": importance_kind,
        "missing_treatment": missing_treatment,
        "selection_importance": "random_forest_impurity" if selection == "boruta" else None,
        "feature_importances": importances,
    }
    return FittedMaruccia(transform, fitted, task), metadata

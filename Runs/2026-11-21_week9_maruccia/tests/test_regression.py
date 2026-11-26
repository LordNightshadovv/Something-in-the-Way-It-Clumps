import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run


def synthetic_split(root, partition, *, task="classification", allow_test=False, **options):
    assert allow_test == (partition == "test")
    rng = np.random.RandomState({"train": 1, "validation": 2, "test": 3}[partition])
    X = pd.DataFrame(rng.uniform(size=(96, 3)), columns=list("abc"))
    y = 1 + X.a.round(1)
    X.loc[::4, "b"] = np.nan
    ids = pd.Series([f"{partition}-{i}" for i in X.index])
    if task == "classification":
        y = (y > 1.5).astype(int)
    return X, y, ids, ids, {"rows": len(y)}


@pytest.mark.parametrize("estimator", ["lightgbm", "random_forest"])
def test_regression_round_trip(tmp_path, monkeypatch, estimator):
    monkeypatch.setattr(run, "load_split", synthetic_split)
    fitted, scored = tmp_path / "fit", tmp_path / "test"
    monkeypatch.setattr(sys, "argv", ["run", "fit", "--task", "regression", "--cell", "A",
                                      "--buffer", "0", "--estimator", estimator, "--output", str(fitted)])
    run.main()
    monkeypatch.setattr(sys, "argv", ["run", "test", "--run", str(fitted), "--output", str(scored)])
    run.main()
    frame = pd.read_csv(scored / "predictions.csv")
    X, y, ids, _, _ = synthetic_split(None, "test", allow_test=True, task="regression")
    model = joblib.load(fitted / "model.joblib")
    np.testing.assert_allclose(frame.observed, y)
    assert frame.clump_id.tolist() == ids.tolist()
    np.testing.assert_allclose(frame.predicted, model.predict(X))
    np.testing.assert_allclose(frame.predicted, np.clip(frame.raw_prediction, 1, 2))
    metrics = json.loads((scored / "test.json").read_text())["metrics"]
    errors = frame.observed - frame.predicted
    assert metrics["mse"] == pytest.approx(np.mean(errors ** 2))
    assert metrics["rmse"] == pytest.approx(np.sqrt(np.mean(errors ** 2)))
    assert metrics["mae"] == pytest.approx(np.mean(np.abs(errors)))

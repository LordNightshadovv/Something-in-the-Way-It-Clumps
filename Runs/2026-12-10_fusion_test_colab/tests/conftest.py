"""Shared loader: executes only the pure-numpy/pandas parts of scripts/inference.py (no torch, torchvision or ConvNeXt)."""
import ast
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.metrics import (
    average_precision_score,
    log_loss,
    mean_absolute_error,
    roc_auc_score,
)

matplotlib.use("Agg")

PACKAGE = Path(__file__).resolve().parents[1]
FUNCTIONS = {"require", "losses", "primary", "heldout", "report", "image_replay_gate"}
CONSTANTS = {"SEEDS", "TASKS", "EXPECTED_TEST_N", "IMAGE_REPLAY_ATOL"}


def load_inference():
    """Fresh namespace holding the selected function definitions and constants of inference.py."""
    tree = ast.parse((PACKAGE / "scripts/inference.py").read_text())
    body = [
        n
        for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name in FUNCTIONS)
        or (
            isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id in CONSTANTS for t in n.targets)
        )
    ]
    found = {n.name for n in body if isinstance(n, ast.FunctionDef)}
    assert found == FUNCTIONS, FUNCTIONS - found
    namespace = {
        "np": np,
        "pd": pd,
        "json": json,
        "Path": Path,
        "expit": expit,
        "log_loss": log_loss,
        "average_precision_score": average_precision_score,
        "roc_auc_score": roc_auc_score,
        "mean_absolute_error": mean_absolute_error,
        "display": lambda *a, **k: None,
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), "<inference>", "exec"), namespace)
    return namespace


@pytest.fixture
def inf(tmp_path):
    """Namespace with W pointing at an empty temporary folder."""
    namespace = load_inference()
    namespace["W"] = tmp_path / "W"
    namespace["W"].mkdir()
    return namespace

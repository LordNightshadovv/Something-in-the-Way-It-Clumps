"""Shared fixtures of the mean-class catalogue-ablation tests.

Rules enforced here (the run's hard rules):
  * Nothing is fitted on real data except the single full-set, seed-42 random forest of `test_reproduction_rf_full.py` (the round-2 reproduction).  A guard
    installed at import time wraps `abl_pipeline_mc.fit_predict` and `abl_models_mc.fit_model`; a fit whose training rows are real (their clump ids or
    components are those of the real train file) raises `RealDataFitForbidden` unless the test asked for that one fit through `allow_real_rf_full_fit`.
  * LightGBM is not installed here: tests that need it use the stand-in of `standin_lightgbm.py` (plumbing only).
  * Only train / validation rows are ever read (`test_no_test_files.py` scans the sources).

The `built` / `inputs` fixtures build the input zip from the repository's upstream files (as `build_inputs.py` does for the user) and load it; they are skipped
when the upstream files are not present.  `synth_inputs` is a synthetic stand-in for the loaded zip.
"""
from __future__ import annotations

import contextlib
import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
ROOT = RUN.parents[1]
CODE = RUN / "code"
for p in (str(HERE), str(CODE), str(RUN)):
    if p not in sys.path:
        sys.path.insert(0, p)

HARNESS_SCRIPTS = ROOT / "Runs" / "2026-11-28_tabular_fair_comparison_v1" / "scripts"
PROBE_V2_SCRIPTS = ROOT / "Runs" / "2026-11-28_image_probe_v2" / "scripts"
BUNDLE = ROOT / "Runs" / "2026-11-28_tabular_fair_comparison_v1" / "outputs" / "inputs_v3_2"
PT10 = ROOT / "Runs" / "2026-11-27_catalogue_rerun_shared_v1" / "outputs" / "pt10_inputs"
HAVE_REPO = BUNDLE.exists() and PT10.exists()

import abl_models_mc as M            # noqa: E402
import abl_pipeline_mc as P          # noqa: E402
import build_inputs as BI            # noqa: E402
from tfc_features import BASE_FEATURES  # noqa: E402


# --------------------------------------------------------------------------------------------------------------------------------
# guard: no fit on real data except the one allowed random-forest refit
# --------------------------------------------------------------------------------------------------------------------------------
class RealDataFitForbidden(AssertionError):
    pass


def _real_ids():
    f = PT10 / "catalogue_mean_class_train.csv"
    if not f.exists():
        return frozenset(), frozenset()
    d = pd.read_csv(f, usecols=["clump_id", "component"], dtype=str)
    return frozenset(d["clump_id"]), frozenset(d["component"])


REAL_IDS, REAL_COMPONENTS = _real_ids()
ALLOW_REAL_RF_FULL = [False]
GUARD_LOG = []                                       # (kind, feature set, model, seed) of every REAL-data fit that was allowed through


def _check_real(kind, real, fs, model, seed):
    if not real:
        return
    if not (ALLOW_REAL_RF_FULL[0] and fs == "full" and model == "rf_regressor" and seed == 42):
        raise RealDataFitForbidden(f"a fit on REAL data is forbidden here ({kind}: feature set {fs!r}, model {model!r}, seed {seed!r}); only the full-set "
                                   "seed-42 random forest of the round-2 reproduction test may touch real data")
    GUARD_LOG.append((kind, fs, model, seed))


if not getattr(P, "_REAL_DATA_GUARD", False):
    _orig_fit_predict, _orig_fit_model = P.fit_predict, M.fit_model

    def guarded_fit_predict(inputs, fs, model, seed, n_jobs):
        real = bool(REAL_IDS & set(inputs.frames["train"]["clump_id"]))
        _check_real("fit_predict", real, fs, model, seed)
        return _orig_fit_predict(inputs, fs, model, seed, n_jobs)

    def guarded_fit_model(model_name, X, y, groups, seed, n_jobs, device="cpu"):
        real = bool(REAL_COMPONENTS & set(map(str, np.asarray(groups))))
        fs = "full" if list(X.columns) == list(BASE_FEATURES) else tuple(X.columns)
        _check_real("fit_model", real, fs, model_name, seed)
        return _orig_fit_model(model_name, X, y, groups, seed, n_jobs, device)

    P.fit_predict = guarded_fit_predict
    M.fit_model = guarded_fit_model
    P._REAL_DATA_GUARD = True


@pytest.fixture()
def allow_real_rf_full_fit():
    ALLOW_REAL_RF_FULL[0] = True
    try:
        yield
    finally:
        ALLOW_REAL_RF_FULL[0] = False


# --------------------------------------------------------------------------------------------------------------------------------
@contextlib.contextmanager
def _path(p):
    sys.path.append(str(p))           # appended: this run's vendored modules (same bytes) keep priority
    try:
        yield
    finally:
        with contextlib.suppress(ValueError):
            sys.path.remove(str(p))


def load_reference_module(unique_name: str, directory: Path, filename: str):
    """Import a module of an upstream run under a unique name (so that nothing of ours is shadowed)."""
    with _path(directory):
        spec = importlib.util.spec_from_file_location(unique_name, directory / filename)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[unique_name] = mod
        spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------------------------------------------------------------
# real inputs (read only) from the repository
# --------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="session")
def built(tmp_path_factory):
    if not HAVE_REPO:
        pytest.skip("the repository's upstream runs are not present")
    d = tmp_path_factory.mktemp("zip")
    out = d / "catalogue_mean_class_ablation_inputs.zip"
    receipt = BI.build(ROOT, RUN, out)
    return out, receipt


@pytest.fixture(scope="session")
def built_zip(built):
    return built[0]


@pytest.fixture(scope="session")
def extracted(built_zip, tmp_path_factory):
    d = tmp_path_factory.mktemp("extracted")
    with zipfile.ZipFile(built_zip) as z:
        z.extractall(d)
    return d


@pytest.fixture(scope="session")
def inputs(extracted):
    return P.load_inputs(extracted)


# --------------------------------------------------------------------------------------------------------------------------------
# synthetic inputs and the stand-in LightGBM
# --------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture()
def fake_lightgbm(monkeypatch):
    import standin_lightgbm as S
    monkeypatch.setattr(S.StandInRegressor, "seed_dependent", False)
    monkeypatch.setitem(sys.modules, "lightgbm", S.make_module())
    return S


@pytest.fixture(scope="session")
def plan_template():
    return json.loads((RUN / "plan.json").read_text())


@pytest.fixture(scope="session")
def synth_dir(tmp_path_factory, plan_template):
    """A synthetic extracted-zip directory whose gate references are the RMSE / MAE of this code's own full-set seed-42 fits."""
    import standin_lightgbm as S
    import synth
    mp = pytest.MonkeyPatch()
    mp.setitem(sys.modules, "lightgbm", S.make_module())
    try:
        return synth.synthetic_inputs_dir(tmp_path_factory.mktemp("synth") / "inputs", plan_template)
    finally:
        mp.undo()


@pytest.fixture(scope="session")
def synth_zip(synth_dir, tmp_path_factory):
    import synth
    return synth.zip_dir(synth_dir, tmp_path_factory.mktemp("synthzip") / "synthetic_inputs.zip")


@pytest.fixture()
def synth_inputs(synth_dir):
    return P.load_inputs(synth_dir)


@pytest.fixture()
def sig(synth_inputs):
    return {"plan_sha256": synth_inputs.plan_sha256, "receipt_sha256": synth_inputs.receipt_sha256, "versions": P.versions()}

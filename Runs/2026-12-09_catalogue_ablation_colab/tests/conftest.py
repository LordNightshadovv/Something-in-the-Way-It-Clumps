"""Shared fixtures of the catalogue-ablation tests.

The `built_zip` / `inputs` fixtures build the input zip from the repository's upstream files (as `build_inputs.py` does for the user) and
load it; they are skipped when the upstream files are not present (a checkout without the repository's Runs).

Pre-registration rule (user, 2026-12-09; plan revision 4 session): on the Mac no model may be fitted on the REAL data except the full-feature-set linear
reference fit (the round-3 reproduction), because the ablation is pre-registered and its results must first be seen in Colab.  A test that requests a
real-data fixture (`inputs`, `extracted`, `built`, `built_zip`) and then tries to fit a scikit-learn / LightGBM estimator is therefore SKIPPED at the
moment of the fit (before the fit runs), unless it is inside `allow_full_set_linear_reference()` (logistic regression only) or the environment variable
`ABL_ALLOW_REAL_DATA_FITS=1` is set (only with the user's approval).  Tests on synthetic data fit freely.
"""
from __future__ import annotations

import contextlib
import functools
import importlib.util
import os
import sys
import zipfile
from pathlib import Path

import pytest

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
ROOT = RUN.parents[1]
CODE = RUN / "code"
for p in (str(CODE), str(RUN)):
    if p not in sys.path:
        sys.path.insert(0, p)

HARNESS_SCRIPTS = ROOT / "Runs" / "2026-11-28_tabular_fair_comparison_v1" / "scripts"
PROBE_V2_SCRIPTS = ROOT / "Runs" / "2026-11-28_image_probe_v2" / "scripts"
BUNDLE = ROOT / "Runs" / "2026-11-28_tabular_fair_comparison_v1" / "outputs" / "inputs_v3_2"
HAVE_REPO = BUNDLE.exists()

import build_inputs as BI            # noqa: E402
import abl_pipeline as P             # noqa: E402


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


@pytest.fixture(scope="session")
def built(tmp_path_factory):
    if not HAVE_REPO:
        pytest.skip("the repository's upstream runs are not present")
    d = tmp_path_factory.mktemp("zip")
    out = d / "catalogue_ablation_inputs.zip"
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


# ---------------------------------------------------------------------------------------------------------------------------------
# the no-real-data-fits guard (see the module docstring)
# ---------------------------------------------------------------------------------------------------------------------------------
REAL_DATA_FIXTURES = frozenset({"inputs", "extracted", "built", "built_zip"})
ALLOW_REAL_DATA_FITS = os.environ.get("ABL_ALLOW_REAL_DATA_FITS") == "1"
SKIP_REASON = ("pre-registration rule: this test would fit a model on the real data; on the Mac only the full-feature-set linear reference fit is allowed "
               "(set ABL_ALLOW_REAL_DATA_FITS=1 to run it, with the user's approval)")
_STATE = {"real": False, "linear_reference_ok": False, "blocked": 0}


@contextlib.contextmanager
def allow_full_set_linear_reference():
    """Inside this block a real-data test may fit `LogisticRegression` (the full-feature-set linear reference fit); nothing else."""
    _STATE["linear_reference_ok"] = True
    try:
        yield
    finally:
        _STATE["linear_reference_ok"] = False


def _guard(cls, linear: bool):
    orig = cls.fit

    @functools.wraps(orig)
    def fit(self, *args, **kwargs):
        if _STATE["real"] and not ALLOW_REAL_DATA_FITS and not (linear and _STATE["linear_reference_ok"]):
            _STATE["blocked"] += 1
            pytest.skip(SKIP_REASON)
        return orig(self, *args, **kwargs)
    cls.fit = fit


def _install_fit_guard():
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    _guard(LogisticRegression, True)
    _guard(RandomForestClassifier, False)
    _guard(HistGradientBoostingClassifier, False)
    try:
        import lightgbm
        _guard(lightgbm.LGBMClassifier, False)
    except Exception:
        pass


_install_fit_guard()


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    _STATE["real"] = bool(REAL_DATA_FIXTURES & set(getattr(item, "fixturenames", ())))


def pytest_runtest_teardown(item):
    _STATE["real"] = False
    _STATE["linear_reference_ok"] = False

"""Shared fixtures of the catalogue-ablation tests.

The `built_zip` / `inputs` fixtures build the input zip from the repository's upstream files (as `build_inputs.py` does for the user) and
load it; they are skipped when the upstream files are not present (a checkout without the repository's Runs).
"""
from __future__ import annotations

import contextlib
import importlib.util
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

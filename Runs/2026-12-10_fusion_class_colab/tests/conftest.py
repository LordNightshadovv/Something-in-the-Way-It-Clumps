"""Shared fixtures of the fusion-class tests.

Rules enforced here (the run's hard rules):
  * The notebook is only ever executed on SYNTHETIC inputs (`synth.py`) through `scripts/run_notebook_local.py`, which refuses anything else.
  * Nothing is fitted on the real frozen embedding.  The only real-data computations are: building the bundle (`scripts/build_inputs.py`) and
    `test_real_reference_reproduction.py`, which APPLIES saved heads / predictions (no fitting).
  * torch is not installed in this environment's numpy+pandas+scikit-learn Python: the neural cells run on the numpy stand-in (plumbing only);
    `real_torch/` runs the notebook's neural code against real torch in the torch environment.
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import pytest

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
ROOT = RUN.parents[1]
for p in (str(HERE), str(RUN / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import nbformat  # noqa: E402

import build_inputs as BI  # noqa: E402
import build_notebook as BN  # noqa: E402
import nbtools  # noqa: E402
import run_notebook_local as RUNNER  # noqa: E402
import synth  # noqa: E402

REAL_EMBEDDING = BI.SOURCES["embedding"]
HAVE_REAL = REAL_EMBEDDING.exists() and all(p.exists() for p in BI.SOURCES.values())


@pytest.fixture(scope="session")
def synthetic(tmp_path_factory):
    return synth.make_synthetic(tmp_path_factory.mktemp("synthetic"))


@pytest.fixture(scope="session")
def synthetic_notebook(synthetic):
    return json.loads(nbformat.writes(BN.make_notebook(synthetic.bundle, synthetic.expected)))


@pytest.fixture(scope="session")
def real_notebook():
    return nbtools.load()


@pytest.fixture(scope="session")
def full_run(synthetic, synthetic_notebook, tmp_path_factory):
    """The whole notebook executed once on the synthetic inputs (numpy stand-in for torch)."""
    ns, outputs, content = RUNNER.run_notebook(synthetic_notebook, synthetic.embedding, tmp_path_factory.mktemp("run"), standin_torch=True)
    return {"ns": ns, "outputs": outputs, "content": content, "run_dir": Path(ns["run_dir"])}


def partial_run(nb, synthetic, workdir, max_cell):
    return RUNNER.run_notebook(nb, synthetic.embedding, workdir, standin_torch=True, max_cell=max_cell)


def stand_in_torch():
    import standin_torch as S

    return S.install()

"""pytest setup: import path, synthetic dataset fixture.  No test reads a held-out partition (see test_discipline_static.py)."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN / "scripts"))
sys.path.insert(0, str(RUN / "tests"))

import pytest   # noqa: E402

import synth    # noqa: E402


@pytest.fixture(scope="session")
def syn(tmp_path_factory):
    """Synthetic dataset run (see synth.py); the dict also carries the decoy-section names."""
    root = tmp_path_factory.mktemp("synthetic_cutouts_v2")
    d = synth.make_synthetic(root)
    d["root"] = root
    return d

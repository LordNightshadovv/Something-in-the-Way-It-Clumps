import os
import sys
from pathlib import Path

import pytest

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
RUN = HERE.parent
sys.path.insert(0, str(RUN / "scripts"))


@pytest.fixture(scope="session")
def out_dir() -> Path:
    d = RUN / "outputs"
    assert (d / "cutout_manifest.csv").exists(), "run the build first: the tests check the real outputs"
    return d


@pytest.fixture(scope="session")
def cache_dir() -> Path:
    v = os.environ.get("CUTOUTS_V2_CACHE_DIR")
    assert v, "set CUTOUTS_V2_CACHE_DIR to the tile-validity cache directory"
    return Path(v)

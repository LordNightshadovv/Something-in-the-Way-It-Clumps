"""pytest setup of the round-2 save-run tests: import paths, a loader for the numbered scripts, synthetic worlds.

Everything here is synthetic or static: no test partition is opened (test_discipline.py enforces it).  Tests that need the repository
(the originals under Runs/, the pinned hashes) are skipped on a machine without it (e.g. pt10); tests that need LightGBM are skipped
where it is not installed (the Mac); tests that need the frozen week-9 model.py find it in the repository or in ``orig/``.
"""
import importlib.util
import sys
from pathlib import Path

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
SCRIPTS = RUN / "scripts"
TESTS = RUN / "tests"
REPO = RUN.parents[1]
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(TESTS))

import pytest   # noqa: E402

HAS_REPO = (REPO / "Runs" / "2026-11-27_catalogue_rerun_shared_v1" / "scripts" / "cr_common.py").is_file()
needs_repo = pytest.mark.skipif(not HAS_REPO, reason="needs the repository checkout (originals under Runs/)")


def load_script(name: str):
    """Import scripts/<name>.py (numbered names are not importable with `import`)."""
    spec = importlib.util.spec_from_file_location("r2s_script_" + name, str(SCRIPTS / f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session")
def cat_mod():
    mod = load_script("01_catalogue_save")
    mod.load_frozen()
    return mod


@pytest.fixture(scope="session")
def probe_mod():
    mod = load_script("02_probe_save")
    mod.load_probe_lib()
    return mod


@pytest.fixture(scope="session")
def fin_mod():
    return load_script("03_finalize")

"""Shared paths and a by-path importer for the S1-S4 remediation tests (Mac; no torch, no tabpfn, no network)."""
import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

sys.dont_write_bytecode = True
TESTS = Path(__file__).resolve().parent
RUN = TESTS.parent
ROOT = RUN.parents[1]
PATCHED = RUN / "patched"
for sub in ("catalogue_rerun_shared_v1", "image_cutout_option_b_v1", "image_probe_v1", "tabpfn_v2", "image_cutouts_v2"):
    sys.path.insert(0, str(PATCHED / sub))


def load_by_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def uses_pickle(source: str) -> bool:
    """True if the source imports pickle / cPickle / dill or calls an attribute of a name called pickle (docstrings are ignored)."""
    import ast
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import) and any(a.name.split(".")[0] in ("pickle", "cPickle", "dill", "cloudpickle") for a in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] in ("pickle", "cPickle", "dill", "cloudpickle"):
            return True
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "pickle":
            return True
    return False


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@pytest.fixture(scope="session")
def root():
    return ROOT

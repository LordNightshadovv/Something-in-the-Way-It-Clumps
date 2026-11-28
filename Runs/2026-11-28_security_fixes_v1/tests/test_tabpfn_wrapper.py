"""S2: make_model wrapper verifies the TabPFN checkpoint before constructing (tabpfn is stubbed; common.py is untouched)."""
import json
import sys
import types

import pytest

from conftest import ROOT, sha256
import tabpfn_v2_safe as T

RUN = ROOT / "Runs" / "2026-11-26_tabpfn_v2"


@pytest.fixture()
def stub_tabpfn(monkeypatch, tmp_path):
    calls = []

    class Fake:
        def __init__(self, **kw):
            self.kw = kw

        @classmethod
        def create_default_for_version(cls, version, **kw):
            calls.append((cls.__name__, version, kw))
            return cls(**kw)

    class FakeClassifier(Fake):
        pass

    class FakeRegressor(Fake):
        pass

    pkg = types.ModuleType("tabpfn")
    pkg.TabPFNClassifier, pkg.TabPFNRegressor = FakeClassifier, FakeRegressor
    const = types.ModuleType("tabpfn.constants")
    const.ModelVersion = types.SimpleNamespace(V2="v2")
    monkeypatch.setitem(sys.modules, "tabpfn", pkg)
    monkeypatch.setitem(sys.modules, "tabpfn.constants", const)
    monkeypatch.setenv("TABPFN_V2_CKPT_DIR", str(tmp_path))
    T._cache.clear()
    yield calls
    T._cache.clear()


CONFIG = {"n_estimators": 4, "ignore_pretraining_limits": False}


def _install(common, tmp_path, task, payload):
    (tmp_path / common.CHECKPOINTS[task]["file"]).write_bytes(payload)


def test_frozen_common_is_untouched_and_loaded_by_path():
    frozen = json.loads((RUN / "FROZEN.json").read_text())
    assert sha256(RUN / "scripts" / "common.py") == frozen["sha256"]["scripts"]["common.py"]       # not edited


def test_make_model_constructs_after_a_good_checkpoint(stub_tabpfn, tmp_path, monkeypatch):
    common = T.load_frozen_common()
    payload = b"official checkpoint"
    import hashlib
    monkeypatch.setitem(common.CHECKPOINTS["classification"], "official_sha256", hashlib.sha256(payload).hexdigest())
    _install(common, tmp_path, "classification", payload)
    model = T.make_model("presence", CONFIG, 42, "cpu")
    assert model.kw["model_path"] == str(tmp_path / common.CHECKPOINTS["classification"]["file"])
    assert [c[0] for c in stub_tabpfn] == ["FakeClassifier"]


def test_make_model_refuses_a_bad_checkpoint_and_constructs_nothing(stub_tabpfn, tmp_path):
    common = T.load_frozen_common()
    _install(common, tmp_path, "classification", b"tampered checkpoint")            # hash differs from the official one
    with pytest.raises(ValueError, match="hash mismatch"):
        T.make_model("classification", CONFIG, 42, "cpu")
    with pytest.raises(ValueError):
        T.make_model("presence", CONFIG, 42, "cpu")
    assert stub_tabpfn == []                                                          # TabPFN was never constructed


def test_make_model_refuses_a_missing_checkpoint(stub_tabpfn):
    with pytest.raises(FileNotFoundError):
        T.make_model("regression", CONFIG, 42, "cpu")
    assert stub_tabpfn == []


def test_the_unwrapped_frozen_make_model_does_not_check_anything(stub_tabpfn, tmp_path):
    """Documents the gap that the wrapper closes: the frozen make_model constructs even with a tampered file."""
    common = T.load_frozen_common()
    _install(common, tmp_path, "classification", b"tampered checkpoint")
    common.make_model("classification", CONFIG, 42, "cpu")
    assert len(stub_tabpfn) == 1


def test_verified_common_makes_fit_predict_use_the_verified_make_model(stub_tabpfn, tmp_path):
    common = T.verified_common()
    assert common.fit_predict.__globals__["make_model"] is common.make_model          # fit_predict resolves make_model by global name
    _install(common, tmp_path, "classification", b"tampered checkpoint")
    with pytest.raises(ValueError):
        common.make_model("classification", CONFIG, 42, "cpu")
    assert stub_tabpfn == []
    assert T.verified_common() is common and common.make_model.__name__ == "make_model_verified"     # idempotent

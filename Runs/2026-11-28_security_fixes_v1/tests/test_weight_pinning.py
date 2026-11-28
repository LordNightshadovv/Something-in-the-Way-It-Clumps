"""S2: full 256-bit weight pinning and TORCH_HOME path containment (torch-free)."""
import hashlib
import json
import os
import re

import pytest

from conftest import PATCHED, ROOT, load_by_path
import weight_pinning as W

PROBE = ROOT / "Runs" / "2026-11-27_image_probe_v1"


def test_pins_are_full_length_and_equal_the_recorded_digests():
    recorded = json.loads((PROBE / "outputs" / "weights_hashes.json").read_text())
    assert W.PINNED_SHA256["resnet18-f37072fd.pth"] == recorded["resnet18"]["sha256"]
    assert W.PINNED_SHA256["convnext_tiny-983f1562.pth"] == recorded["convnext_tiny"]["sha256"]
    assert all(re.fullmatch(r"[0-9a-f]{64}", d) for d in W.PINNED_SHA256.values())
    W.check_pin_table(W.PINNED_SHA256)
    assert W.PINNED_SHA256["resnet18-f37072fd.pth"].startswith("f37072fd")
    assert W.PINNED_SHA256["convnext_tiny-983f1562.pth"].startswith("983f1562")


def test_check_pin_table_rejects_an_8_character_pin_and_a_foreign_prefix():
    with pytest.raises(ValueError, match="64"):
        W.check_pin_table({"resnet18-f37072fd.pth": "f37072fd"})
    with pytest.raises(ValueError, match="prefix"):
        W.check_pin_table({"resnet18-f37072fd.pth": "0" * 64})


def _make(tmp_path, name, payload=b"weights"):
    path = tmp_path / name
    path.write_bytes(payload)
    return path, hashlib.sha256(payload).hexdigest()


def test_full_digest_accepts_the_right_file(tmp_path):
    path, digest = _make(tmp_path, "resnet18-f37072fd.pth")
    assert W.verify_full_sha256(path, {path.name: digest}) == digest


def test_file_matching_only_the_8_character_prefix_is_rejected(tmp_path):
    path, digest = _make(tmp_path, "resnet18-f37072fd.pth")
    forged_pin = digest[:8] + "0" * 56                                     # same 32-bit prefix, different 256-bit digest
    assert digest.startswith(forged_pin[:8]) and digest != forged_pin
    with pytest.raises(W.WeightHashMismatch):
        W.verify_full_sha256(path, {path.name: forged_pin})
    # the ORIGINAL logic ("full.startswith(prefix)") would have accepted a file that merely begins with the pinned prefix:
    assert digest.startswith(forged_pin[:8])
    with pytest.raises(W.UnpinnedWeightFile):
        W.verify_full_sha256(path, {})


def test_sibling_prefix_bypass_of_the_torch_home_check(tmp_path):
    work = tmp_path / "astro-probe"
    evil = tmp_path / "astro-probe-evil"
    inside = work / "torch_home"
    for d in (work, evil, inside):
        d.mkdir()
    assert str(evil.resolve()).startswith(str(work.resolve()))             # the original startswith test accepts the sibling
    with pytest.raises(W.TorchHomeOutsideWork):
        W.check_torch_home(evil, work)
    assert W.check_torch_home(inside, work) == inside.resolve()
    assert W.check_torch_home(work, work) == work.resolve()
    with pytest.raises(W.TorchHomeOutsideWork):
        W.check_torch_home(work / ".." / "astro-probe-evil", work)         # traversal
    link = work / "escape"
    os.symlink(evil, link)
    with pytest.raises(W.TorchHomeOutsideWork):
        W.check_torch_home(link, work)                                       # symlink out of the work directory


def test_fetch_one_verifies_the_full_digest_before_deserialising(tmp_path):
    fw = load_by_path("patched_fetch_weights_for_test", PATCHED / "image_probe_v1" / "fetch_weights.py")
    payload = b"fake checkpoint bytes"
    digest = hashlib.sha256(payload).hexdigest()
    name = f"resnet18-{digest[:8]}.pth"
    url = fw.OFFICIAL_PREFIX + name
    loads = []

    def download(u, dst):
        dst.write_bytes(payload)

    def load(path):
        loads.append(path)
        return {"a": 1}

    row = fw.fetch_one("resnet18", url, tmp_path / "ok", download, load, pins={name: digest})
    assert row["sha256"] == digest and row["full_digest_matches_pin"] and len(loads) == 1
    bad_pin = {name: digest[:8] + "1" * 56}                                # file matches the filename prefix only
    with pytest.raises(W.WeightHashMismatch):
        fw.fetch_one("resnet18", url, tmp_path / "bad", download, load, pins=bad_pin)
    assert len(loads) == 1                                                  # torch.load never ran on the unverified file
    with pytest.raises(AssertionError, match="non-official"):
        fw.fetch_one("x", "https://example.com/" + name, tmp_path / "x", download, load, pins={name: digest})


def _str_startswith_calls(tree):
    """Calls of the form str(...).startswith(...): the string-prefix path test of the original."""
    import ast
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "startswith"
            and isinstance(n.func.value, ast.Call) and getattr(n.func.value.func, "id", "") == "str"]


def test_patched_fetch_weights_uses_containment_and_no_startswith_check():
    import ast
    tree = ast.parse((PATCHED / "image_probe_v1" / "fetch_weights.py").read_text())
    called = {n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", "") for n in ast.walk(tree) if isinstance(n, ast.Call)}
    assert "check_torch_home" in called and "fetch_one" in called
    assert _str_startswith_calls(tree) == []
    assert "is_relative_to" in (PATCHED / "image_probe_v1" / "weight_pinning.py").read_text()
    original = ast.parse((ROOT / "Runs" / "2026-11-27_image_probe_v1" / "scripts" / "fetch_weights.py").read_text())
    assert len(_str_startswith_calls(original)) == 1                                   # the detector sees the original's flaw

"""S1: pickle-free npz (U32 ids), rejection of object arrays, hash-verified legacy path."""
import ast
import io
import json

import numpy as np
import pytest

from conftest import PATCHED, ROOT, load_by_path, sha256, uses_pickle
import safe_npz as S

CAT = ROOT / "Runs" / "2026-11-27_catalogue_rerun_shared_v1"
REPEATS = CAT / "outputs" / "cat_preds_repeats"


def test_u32_roundtrip_allow_pickle_false(tmp_path):
    ids = ["5047", "5049", "x" * 32]
    probs = np.random.default_rng(0).random((3, 3))
    path = tmp_path / "r.npz"
    S.save_repeats_npz(path, ids, [0, 1, 0], probs)
    with np.load(path, allow_pickle=False) as z:                      # would raise on any object member
        members = {k: z[k] for k in z.files}
    assert members["clump_id"].dtype == np.dtype("<U32")
    assert members["clump_id"].tolist() == ids
    assert not any(a.dtype.hasobject for a in members.values())
    np.testing.assert_array_equal(members["probability_class_1"], probs)


def test_id_longer_than_32_characters_is_rejected(tmp_path):
    assert S.ids_as_u32(["y" * 32]).dtype == np.dtype("<U32")
    with pytest.raises(ValueError, match="exceeds"):
        S.ids_as_u32(["z" * 33])
    with pytest.raises(ValueError):
        S.save_repeats_npz(tmp_path / "r.npz", ["z" * 33], [0], np.zeros((1, 1)))


def test_object_arrays_are_rejected_on_save_and_on_safe_load(tmp_path):
    with pytest.raises(TypeError, match="object"):
        S.save_npz_safe(tmp_path / "bad.npz", clump_id=np.array(["a", "b"], dtype=object))
    legacy = tmp_path / "legacy.npz"
    np.savez(legacy, clump_id=np.array(["a", "b"], dtype=object), y=np.array([0, 1]))
    with pytest.raises(ValueError, match="allow_pickle"):
        S.load_npz_safe(legacy)                                       # the pickled member cannot be read without pickle
    assert S.load_npz_safe(legacy, keys=("y",))["y"].tolist() == [0, 1]   # numeric members of a legacy file still load


def _legacy_file(tmp_path):
    path = tmp_path / "legacy.npz"
    np.savez(path, clump_id=np.array(["5047", "5049"], dtype=object), y=np.array([0, 1]))
    return path


def test_legacy_object_npz_loads_only_after_full_hash_matches(tmp_path):
    path = _legacy_file(tmp_path)
    good = {path.name: sha256(path)}
    out = S.load_legacy_object_npz_verified(path, good, keys=("clump_id",))
    assert out["clump_id"].dtype == np.dtype("<U32") and out["clump_id"].tolist() == ["5047", "5049"]


def test_legacy_object_npz_with_wrong_or_missing_pin_is_never_unpickled(tmp_path, monkeypatch):
    path = _legacy_file(tmp_path)
    calls = []
    real = np.load

    def spy(*a, **k):
        calls.append(k.get("allow_pickle", False))
        return real(*a, **k)

    monkeypatch.setattr(S.np, "load", spy)
    with pytest.raises(S.LegacyHashMismatch):
        S.load_legacy_object_npz_verified(path, {path.name: "0" * 64})
    with pytest.raises(S.LegacyHashMismatch):                         # a prefix-only match is not enough either
        S.load_legacy_object_npz_verified(path, {path.name: sha256(path)[:8] + "0" * 56})
    with pytest.raises(S.UnpinnedLegacyFile):
        S.load_legacy_object_npz_verified(path, {})
    assert calls == []                                                # np.load (let alone allow_pickle=True) was never called


def test_legacy_load_unpickles_exactly_the_verified_bytes_even_if_the_file_is_replaced_after_the_check(tmp_path, monkeypatch):
    """TOCTOU: hash and unpickle the SAME bytes.  The file is swapped for a different one at the moment np.load is called (after the
    digest was checked); the result must still be the verified content.  The earlier code (hash the file, then np.load(path)) fails this."""
    path = _legacy_file(tmp_path)
    pinned = {path.name: sha256(path)}
    evil = tmp_path / "evil.npz"
    np.savez(evil, clump_id=np.array(["EVIL1", "EVIL2"], dtype=object), y=np.array([9, 9]))
    real, seen = np.load, []

    def swap_then_load(f, *a, **k):
        seen.append((f, k.get("allow_pickle", False)))
        path.write_bytes(evil.read_bytes())                           # the attacker replaces the file after the check
        return real(f, *a, **k)

    monkeypatch.setattr(S.np, "load", swap_then_load)
    out = S.load_legacy_object_npz_verified(path, pinned, keys=("clump_id", "y"))
    assert out["clump_id"].tolist() == ["5047", "5049"] and out["y"].tolist() == [0, 1]
    assert sha256(path) != pinned[path.name]                          # the swap really happened
    assert len(seen) == 1 and isinstance(seen[0][0], io.BytesIO) and seen[0][1] is True    # unpickled from memory, not from the path


def test_legacy_load_reads_the_file_once_and_never_passes_the_path_to_numpy(tmp_path, monkeypatch):
    path = _legacy_file(tmp_path)
    pinned = {path.name: sha256(path)}
    calls = []
    real = np.load
    monkeypatch.setattr(S.np, "load", lambda f, *a, **k: (calls.append(f), real(f, *a, **k))[1])
    reads = []
    real_read = type(path).read_bytes
    monkeypatch.setattr(type(path), "read_bytes", lambda self: (reads.append(self), real_read(self))[1])
    S.load_legacy_object_npz_verified(path, pinned, keys=("clump_id",))
    assert reads == [path] and len(calls) == 1 and not isinstance(calls[0], (str, type(path)))


def test_pinned_legacy_hashes_equal_the_files_and_the_original_provenance():
    p04 = load_by_path("patched_04_for_test", PATCHED / "catalogue_rerun_shared_v1" / "04_reproduction_check.py")
    prov = json.loads((CAT / "outputs" / "provenance.json").read_text())
    section = prov["outputs_sha256 (everything under the run directory except scripts/ and provenance.json)"]
    for name, digest in p04.LEGACY_NPZ_SHA256.items():
        assert section[f"outputs/cat_preds_repeats/{name}"] == digest
        assert sha256(REPEATS / name) == digest


def test_patched_04_reads_the_real_legacy_repeats_without_pickle():
    p04 = load_by_path("patched_04_for_test2", PATCHED / "catalogue_rerun_shared_v1" / "04_reproduction_check.py")
    P, y = p04.load_repeats_numeric(REPEATS / "own__presence__lightgbm_repeats.npz")
    assert P.shape == (20, 1815) and y.shape == (1815,)
    ids, how = p04.load_repeats_ids(REPEATS / "own__presence__lightgbm_repeats.npz")
    assert ids.dtype == np.dtype("<U32") and "verified" in how and len(ids) == 1815


def test_patched_scripts_have_no_pickle_enabled():
    for rel in ("catalogue_rerun_shared_v1/02b_presence_gpu_repeats.py", "catalogue_rerun_shared_v1/04_reproduction_check.py",
                "catalogue_rerun_shared_v1/safe_npz.py"):
        src = (PATCHED / rel).read_text()
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.keyword) and node.arg == "allow_pickle" and not rel.endswith("safe_npz.py"):
                raise AssertionError(f"{rel}: allow_pickle keyword used")
            if isinstance(node, ast.keyword) and node.arg == "dtype" and isinstance(node.value, ast.Name) and node.value.id == "object":
                raise AssertionError(f"{rel}: dtype=object")
        assert not uses_pickle(src)
    # safe_npz enables pickle in exactly one place, after the hash check
    tree = ast.parse((PATCHED / "catalogue_rerun_shared_v1" / "safe_npz.py").read_text())
    enabled = [n for n in ast.walk(tree) if isinstance(n, ast.keyword) and n.arg == "allow_pickle"
               and isinstance(n.value, ast.Constant) and n.value.value is True]
    assert len(enabled) == 1
    func = next(f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name == "load_legacy_object_npz_verified")
    hash_calls = [n.lineno for n in ast.walk(func) if isinstance(n, ast.Call) and getattr(n.func, "id", "") in ("sha256_file", "sha256_bytes")]
    assert hash_calls and min(hash_calls) < enabled[0].value.lineno
    # TOCTOU guard: the unpickling load takes the verified in-memory bytes, never the path again, and the file is not hashed separately
    loads = [n for n in ast.walk(func) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "load"]
    assert len(loads) == 1 and isinstance(loads[0].args[0], ast.Call) and getattr(loads[0].args[0].func, "attr", "") == "BytesIO"
    assert not any(isinstance(n, ast.Call) and getattr(n.func, "id", "") == "sha256_file" for n in ast.walk(func))


def test_patched_02b_saves_ids_through_the_safe_helper_and_imports_without_side_effects():
    src = (PATCHED / "catalogue_rerun_shared_v1" / "02b_presence_gpu_repeats.py").read_text()
    assert "save_repeats_npz(" in src and "np.savez(" not in src
    mod = load_by_path("patched_02b_for_test", PATCHED / "catalogue_rerun_shared_v1" / "02b_presence_gpu_repeats.py")
    assert callable(mod.main) and mod.N_REPEATS == 20

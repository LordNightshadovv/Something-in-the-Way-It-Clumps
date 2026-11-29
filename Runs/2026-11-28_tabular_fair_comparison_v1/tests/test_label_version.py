"""The label-version switch (v3.2 default, v3.1 for round-2 comparison) and its fail-closed enforcement.

(a) v3.2 mode loads v3.2 files (train buffer-0 cell-D presence-eligible 10,879 against v2's 10,851) and v3.1 mode loads the old ones;
(b) tampering with a receipt or with the files makes the loading / verification fail, and a loader that was NOT repointed (the
    silent v3.1 fallback) is caught on what it returned;
(c) the frozen week-9 `data.py` is byte-identical to the pinned (and committed) file.
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import tfc_cohort as K
import tfc_common as C
import tfc_compare as P
import tfc_labels as L

RUN_DIR = Path(__file__).resolve().parents[1]
SCRIPTS = RUN_DIR / "scripts"
V2_ASSEMBLY = "Runs/2026-11-21_model_ready_assembly_v2/outputs"
V3_ASSEMBLY = "Runs/2026-11-29_model_ready_assembly_v3/outputs"


@pytest.fixture(autouse=True)
def _restore_label_state():
    yield
    L.set_active(L.DEFAULT_LABEL_VERSION)
    C.load_frozen("data", L.DEFAULT_LABEL_VERSION)        # leave the shared loader module on the default version


# ---------------------------------------------------------------------------------------------------------------------------- (a)
def test_the_default_is_v3_2_and_there_is_one_switch():
    assert L.DEFAULT_LABEL_VERSION == "v3.2" and L.LABEL_VERSIONS == ("v3.2", "v3.1") and L.active() == "v3.2"
    with L.override("v3.1"):
        assert L.active() == "v3.1" and L.resolve() == "v3.1" and L.resolve("v3.2") == "v3.2"
    assert L.active() == "v3.2"
    with pytest.raises(L.LabelReceiptError):
        L.resolve("v3.3")
    # `label_version` is resolved in tfc_labels only: no other script names a default or an assembly of its own
    for path in sorted(SCRIPTS.glob("*.py")):
        if path.name == "tfc_labels.py":
            continue
        text = path.read_text()
        assert "model_ready_assembly_v2" not in text and "model_ready_assembly_v3" not in text, path.name   # (v1 is the loader's frozen base)
        assert not re.search(r"DEFAULT_LABEL_VERSION\s*=", text), path.name


def test_v3_2_mode_loads_assembly_v3_and_v3_1_mode_loads_assembly_v2_in_one_process():
    """Train buffer-0 cell-D presence-eligible clumps: assembly v3 10,879, assembly v2 10,851 (README of assembly v3)."""
    f32, m32 = K.load_catalogue_rows("train", "presence")                       # default = v3.2
    f31, m31 = K.load_catalogue_rows("train", "presence", label_version="v3.1")
    f32b, m32b = K.load_catalogue_rows("train", "presence")                     # and back: the shared loader module is re-pointed every call
    assert m32["presence_eligible_rows"] == 10879 and m31["presence_eligible_rows"] == 10851 and m32b["presence_eligible_rows"] == 10879
    assert (m32["label_version"], m31["label_version"]) == ("v3.2", "v3.1")
    assert any(k.startswith(V3_ASSEMBLY) for k in m32["input_sha256"]) and any(k.startswith(V2_ASSEMBLY) for k in m31["input_sha256"])
    assert not any(k.startswith(V2_ASSEMBLY) for k in m32["input_sha256"])
    assert (len(f32), len(f31)) == (10312, 10284) and (int(f32.y.sum()), int(f31.y.sum())) == (2227, 2199)
    added = f32[~f32.clump_id.isin(set(f31.clump_id))]
    assert len(added) == 28 and (added.y == 1).all()                             # every added row is a presence positive
    assert f32[f32.clump_id.isin(set(f31.clump_id))].reset_index(drop=True).equals(f31)       # the old rows are unchanged
    v32, mv32 = K.load_catalogue_rows("validation", "presence")
    v31, mv31 = K.load_catalogue_rows("validation", "presence", label_version="v3.1")
    assert (mv32["presence_eligible_rows"], mv31["presence_eligible_rows"]) == (2779, 2774) and (len(v32), len(v31)) == (1818, 1815)
    b32, _ = K.load_catalogue_rows("train", "binary_class")                     # class-task rows do not move
    b31, _ = K.load_catalogue_rows("train", "binary_class", label_version="v3.1")
    assert b32.equals(b31)


def test_the_frozen_loader_constants_follow_the_requested_version():
    d32 = C.load_frozen("data", "v3.2")
    assert Path(d32.ASSEMBLY).as_posix() == V3_ASSEMBLY and d32.MANIFEST_SHA256 == L.RECEIPTS["v3.2"]["assembly_summary_sha256"]
    d31 = C.load_frozen("data", "v3.1")
    assert d31 is d32                                                           # one shared module object ...
    assert Path(d31.ASSEMBLY).as_posix() == V2_ASSEMBLY and d31.MANIFEST_SHA256 == "93ab5cc9952fdafa8d4d4f95c4742b303f4da57126a0f0c1615628b63ad618de"
    assert C.load_frozen("data").MANIFEST_SHA256 == "b6cb1d743e80301b766770a11f5e2558fe463103ef9a6b492710748bae4099df"     # ... re-pointed on every call


def test_default_bundle_and_membership_are_v3_2_and_the_old_ones_stay_v3_1():
    assert C.inputs_dir().name == "inputs_v3_2" and C.inputs_dir("v3.1").name == "inputs"
    assert (C.preds_dir().name, C.results_dir().name, C.audit_dir().name) == ("preds_v3_2", "results_v3_2", "audit_v3_2")
    assert (C.preds_dir("v3.1").name, C.results_dir("v3.1").name, C.audit_dir("v3.1").name) == ("preds", "results", "audit")
    assert C.assembly_dir() == C.ROOT / V3_ASSEMBLY and C.assembly_dir("v3.1") == C.ROOT / V2_ASSEMBLY
    r32 = L.verify_bundle(C.inputs_dir(), "v3.2")
    assert r32["label_version"] == "v3.2" and r32["membership_sha256"] == "bd635f81203e5a465dbd6db8da6a4b1422085af2c96f08605997b99da51937bf"
    r31 = L.verify_bundle(C.inputs_dir("v3.1"), "v3.1")
    assert r31["label_version"] == "v3.1"
    n32 = {k: len(K.shared_frame(*k.split("/"))) for k in L.RECEIPTS["v3.2"]["shared_rows"]}
    assert n32 == L.RECEIPTS["v3.2"]["shared_rows"]
    assert (n32["B/presence/train"], n32["B/presence/validation"], n32["A/presence/train"], n32["A/presence/validation"]) == (10302, 1809, 10257, 1790)
    m32, m31 = K.read_membership(), K.read_membership(label_version="v3.1")
    assert (len(m32), len(m31)) == (34658, 34596)
    key = ["sample", "task", "partition", "clump_id"]
    merged = m31[key].merge(m32[key], how="left", indicator=True)
    assert (merged["_merge"] == "both").all()                                     # nobody leaves a cohort
    added = m32[key].merge(m31[key], how="left", indicator=True).query("_merge == 'left_only'")
    assert len(added) == 62 and set(added.task) == {"presence"}                   # (28 + 3) clumps in each of the two samples
    # the old rows keep their order
    pos = {tuple(r): i for i, r in enumerate(m32[key].itertuples(index=False))}
    idx = [pos[tuple(r)] for r in m31[key].itertuples(index=False)]
    assert idx == sorted(idx)


def test_receipts_equal_the_assembly_summaries_and_the_files_on_disk():
    for version, rel in (("v3.2", V3_ASSEMBLY), ("v3.1", V2_ASSEMBLY)):
        r = L.RECEIPTS[version]
        summary_path = C.ROOT / rel / "assembly_summary.json"
        assert C.sha256_file(summary_path) == r["assembly_summary_sha256"] and r["assembly_rel"] == rel
        out = json.loads(summary_path.read_text())["output_sha256"]
        for part in ("train", "validation"):
            assert out[f"y_{part}_buffer_0arcmin.csv"] == r["y_sha256"][part], (version, part)
            assert C.sha256_file(C.ROOT / rel / f"y_{part}_buffer_0arcmin.csv") == r["y_sha256"][part]
        assert C.sha256_file(C.ROOT / r["membership_rel"]) == r["membership_sha256"]
        assert len(pd.read_csv(C.ROOT / r["membership_rel"])) == r["membership_rows"]
        assert all(h is not None and len(h) == 64 for h in r["bundle_sha256"].values()), "every bundle hash is pinned"
    assert L.RECEIPTS["v3.2"]["y_sha256"] != L.RECEIPTS["v3.1"]["y_sha256"]


# ---------------------------------------------------------------------------------------------------------------------------- (b)
def test_tampering_with_the_receipt_hash_of_the_assembly_makes_the_loader_fail(monkeypatch):
    monkeypatch.setitem(L.RECEIPTS["v3.2"], "assembly_summary_sha256", "0" * 64)
    with pytest.raises(L.LabelReceiptError, match="receipt says"):
        C.load_frozen("data")
    with pytest.raises(L.LabelReceiptError):
        K.load_catalogue_rows("train", "presence")


def test_tampering_with_the_label_file_hash_or_the_eligible_count_makes_the_loading_fail(monkeypatch):
    y_ok = dict(L.RECEIPTS["v3.2"]["y_sha256"])
    monkeypatch.setitem(L.RECEIPTS["v3.2"], "y_sha256", {**y_ok, "train": "f" * 64})
    with pytest.raises(L.LabelReceiptError, match="label file"):
        K.load_catalogue_rows("train", "presence")
    monkeypatch.setitem(L.RECEIPTS["v3.2"], "y_sha256", y_ok)
    K.load_catalogue_rows("train", "presence")                                   # restored: fine again
    monkeypatch.setitem(L.RECEIPTS["v3.2"], "presence_eligible_rows", {"train": 10851, "validation": 2774})   # the v3.1 numbers
    with pytest.raises(L.LabelReceiptError, match="presence-eligible"):
        K.load_catalogue_rows("train", "presence")


def test_a_loader_that_was_not_repointed_cannot_pass_the_silent_fallback_is_caught(monkeypatch):
    """The main risk: the frozen loader still hard-codes assembly v2.  If the repointing is missed, the rows it returns carry the
    v3.1 hashes and the check on what was actually read refuses them."""
    def not_repointed(module, root, version=None):
        module.ASSEMBLY = Path(V2_ASSEMBLY)
        module.MANIFEST_SHA256 = "93ab5cc9952fdafa8d4d4f95c4742b303f4da57126a0f0c1615628b63ad618de"
        return module
    monkeypatch.setattr(L, "apply_to_loader", not_repointed)
    assert C.load_frozen("data", "v3.2").ASSEMBLY.as_posix() == V2_ASSEMBLY      # (the stand-in really leaves the loader on v2)
    with pytest.raises(L.LabelReceiptError, match="did not read"):
        K.load_catalogue_rows("train", "presence")
    with pytest.raises(L.LabelReceiptError):
        K.load_catalogue_rows("validation", "binary_class")                       # class tasks too: the label file hash differs


def test_bundle_verification_catches_edits_wrong_versions_and_missing_manifests(tmp_path):
    good = tmp_path / "good"
    shutil.copytree(C.inputs_dir("v3.2"), good)
    L.verify_bundle(good, "v3.2")
    # one edited label: the file hash no longer matches the manifest or the receipt
    edited = tmp_path / "edited"
    shutil.copytree(good, edited)
    f = edited / "catalogue_presence_train.csv"
    text = f.read_text().splitlines()
    text[5] = text[5].replace(",1,", ",0,", 1) if ",1," in text[5] else text[5].replace(",0,", ",1,", 1)
    f.write_text("\n".join(text) + "\n")
    with pytest.raises(L.LabelReceiptError, match="differs from the bundle manifest"):
        L.verify_bundle(edited, "v3.2")
    # an edited file AND an edited manifest still fail against the pinned receipt
    man = json.loads((edited / "bundle_manifest.json").read_text())
    man["files"]["catalogue_presence_train.csv"]["sha256"] = C.sha256_file(f)
    (edited / "bundle_manifest.json").write_text(json.dumps(man))
    with pytest.raises(L.LabelReceiptError, match="receipt of label_version v3.2"):
        L.verify_bundle(edited, "v3.2")
    # the other version's bundle is refused in both directions
    with pytest.raises(L.LabelReceiptError, match="label_version"):
        L.verify_bundle(C.inputs_dir("v3.1"), "v3.2")
    with pytest.raises(L.LabelReceiptError, match="label_version"):
        L.verify_bundle(C.inputs_dir("v3.2"), "v3.1")
    # a v3.2 bundle relabelled as v3.1 in its manifest is still refused (hashes)
    relabelled = tmp_path / "relabelled"
    shutil.copytree(good, relabelled)
    man = json.loads((relabelled / "bundle_manifest.json").read_text())
    man["label_version"] = "v3.1"
    (relabelled / "bundle_manifest.json").write_text(json.dumps(man))
    with pytest.raises(L.LabelReceiptError, match="receipt of label_version v3.1"):
        L.verify_bundle(relabelled, "v3.1")
    # no manifest, wrong membership
    (good / "bundle_manifest.json").unlink()
    with pytest.raises(L.LabelReceiptError, match="no bundle_manifest"):
        L.verify_bundle(good, "v3.2")
    # readers verify too: a frame cannot be read from an edited bundle
    with pytest.raises(L.LabelReceiptError):
        K.load_bundle_frame("presence", "train", edited)


def test_the_fit_stage_refuses_a_bundle_of_the_other_version_before_fitting(tmp_path):
    base = [sys.executable, "-B", str(SCRIPTS / "02_fit_tabular.py"), "--samples", "A", "--tasks", "binary_class", "--feature-sets", "full",
            "--comparators", "rf_frozen", "--out-dir", str(tmp_path / "p")]
    env = {"PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "2", "PATH": "/usr/bin:/bin"}
    r = subprocess.run(base + ["--bundle-dir", str(C.inputs_dir("v3.1")), "--dry-run"], capture_output=True, text=True, env=env)
    assert r.returncode != 0 and "LabelReceiptError" in r.stderr and "label_version" in r.stderr
    r = subprocess.run(base + ["--label-version", "v3.1", "--dry-run"], capture_output=True, text=True, env=env)
    assert r.returncode == 0 and "label_version v3.1" in r.stdout              # v3.1 asked: its default bundle dir is the legacy one, which passes ...
    # ... but not when the directory is the v3.2 one
    r = subprocess.run(base + ["--label-version", "v3.1", "--bundle-dir", str(C.inputs_dir("v3.2")), "--dry-run"], capture_output=True, text=True, env=env)
    assert r.returncode != 0 and "LabelReceiptError" in r.stderr
    assert not (tmp_path / "p").exists() or not list((tmp_path / "p").glob("*.csv"))


def test_the_aggregation_refuses_predictions_of_another_label_version(tmp_path):
    d = tmp_path / "p"
    d.mkdir()
    src = C.OUT / "smoke" / "preds"                                                 # the 2026-11-28 smoke files carry no label_version: v3.1
    for name in ("B__presence__full__p1-none__rf_frozen__native__s42.csv", "B__presence__full__p1-none__rf_frozen__native__s42.json"):
        shutil.copy(src / name, d / name)
    P.collect_per_seed(d, "v3.1")                                                   # accepted as v3.1 ...
    with pytest.raises(L.LabelReceiptError, match="fitted with label_version v3.1"):
        P.collect_per_seed(d, "v3.2")                                               # ... refused as v3.2
    j = json.loads((d / "B__presence__full__p1-none__rf_frozen__native__s42.json").read_text())
    j["label_version"] = "v3.2"
    (d / "B__presence__full__p1-none__rf_frozen__native__s42.json").write_text(json.dumps(j))
    P.collect_per_seed(d, "v3.2")
    with pytest.raises(L.LabelReceiptError):
        P.collect_per_seed(d, "v3.1")


def test_the_loader_is_only_called_through_tfc_cohort():
    for path in sorted(SCRIPTS.glob("*.py")) + sorted((RUN_DIR / "tests_gpu").glob("*.py")):
        if path.name != "tfc_cohort.py":
            assert ".load_split(" not in path.read_text(), path.name


# ---------------------------------------------------------------------------------------------------------------------------- (c)
def test_the_frozen_week9_loader_file_is_unchanged():
    data_py = C.WEEK9_SCRIPTS / "data.py"
    assert C.sha256_file(data_py) == C.FROZEN_SHA256["data.py"] == "0d509529f3c623f6c97f54e839cfef20e3fa0bde682766c678d2c95249212da7"
    assert C.sha256_file(C.WEEK9_SCRIPTS / "model.py") == C.FROZEN_SHA256["model.py"]
    snap = json.loads((C.ROOT / "Models/round1_original_cellD_2026-11-21/frozen_snapshot/SHA256.json").read_text())
    snap = snap.get("files", snap)
    assert snap["scripts/data.py"] == C.sha256_file(data_py)                       # the hash recorded when the week-9 models were frozen
    # still the committed bytes (git blob of HEAD), when git is there
    import shutil as _sh
    if _sh.which("git"):
        r = subprocess.run(["git", "-C", str(C.ROOT), "diff", "--quiet", "HEAD", "--", str(data_py.relative_to(C.ROOT))])
        assert r.returncode == 0, "Runs/2026-11-21_week9_maruccia/scripts/data.py differs from the committed file"
    # and the hash check refuses any other bytes
    assert "ASSEMBLY = Path(\"Runs/2026-11-21_model_ready_assembly_v2/outputs\")" in data_py.read_text()   # it still names v2: that is why it is repointed at run time

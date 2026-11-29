#!/usr/bin/env python3
"""THE label-version switch of the tabular fair comparison, its receipts and the fail-closed checks (round 3).

`label_version` has two values:

  "v3.2"  (DEFAULT for round 3)  presence labels of policy v3.2: assembly v3 (`Runs/2026-11-29_model_ready_assembly_v3`) and the
                                 v3.2 shared-cohort membership (`Runs/2026-11-29_image_catalogue_inputs_v3_2`)
  "v3.1"  (round 2, comparison)  presence labels of policy v3.1: assembly v2 and the catalogue re-run's membership

The version is resolved HERE and nowhere else: `DEFAULT_LABEL_VERSION` below is the single switch; a command-line flag
`--label-version` of the stage scripts (or `set_active` / `override` in code) overrides it, and nothing else does.  Every stage
records the version it ran with (prediction sidecars, bundle manifest, audit summary, results header, provenance, saved models).

Why this module exists (the silent-fallback risk).  The frozen week-9 loader `Runs/2026-11-21_week9_maruccia/scripts/data.py` (not
editable: its SHA-256 is pinned) hard-codes assembly v2 in two module constants.  Repointing a path constant somewhere else would
leave the loader reading v3.1 labels while everything downstream believed it had v3.2.  Therefore

  1. `apply_to_loader` sets the two constants of the loaded loader module from the receipt of the requested version, EVERY time the
     loader is obtained (`tfc_common.load_frozen("data")` calls it), and checks the SHA-256 of the assembly summary on disk;
  2. `verify_loader_meta` checks, on what the loader actually returned, the recorded input hashes (assembly summary, label file) and
     the number of presence-eligible clumps against the receipt: a loader that read other labels cannot pass;
  3. `verify_bundle` checks a bundle directory (the copy that goes to pt10, where the repository does not exist) against the
     receipt: label version recorded at build time, SHA-256 of every file, loader input hashes, row and positive counts.

Every failure raises `LabelReceiptError`; nothing downgrades to a warning or falls back to another version.  The receipts are
literals in this file, copied from the assembly summaries and READMEs of the two label runs (`tests/test_label_version.py` checks
them against those files on the Mac).  This module never names the held-out partition.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

# ---- THE SWITCH --------------------------------------------------------------------------------------------------------
DEFAULT_LABEL_VERSION = "v3.2"
LABEL_VERSIONS = ("v3.2", "v3.1")

PARTITIONS = ("train", "validation")


class LabelReceiptError(RuntimeError):
    """The label files actually in use do not match the receipt of the requested label version (fail closed)."""


# ---- receipts -----------------------------------------------------------------------------------------------------------
# Hashes of the assembly summaries and of the cell-D buffer-0 label files read by the frozen loader (train / validation only),
# of the membership files, and of the bundle written by 01_build_bundle.py.  Counts: README of assembly v3 (presence-eligible
# clumps of the whole partition, cell D, buffer 0: v3.2 10,879 / 2,779, v3.1 10,851 / 2,774) and bundle manifests.
RECEIPTS = {
    "v3.2": {
        "label": "presence policy v3.2 (assembly v3)",
        "suffix": "_v3_2",
        "assembly_rel": "Runs/2026-11-29_model_ready_assembly_v3/outputs",
        "assembly_summary_sha256": "b6cb1d743e80301b766770a11f5e2558fe463103ef9a6b492710748bae4099df",
        "y_sha256": {"train": "a2d476271df2fcbaef2e27435625720a2619e9bb8db5c0d6a9f1b1efba721f38",
                     "validation": "c61f8ed7bf1ddeee45006c49ffa27257fc40861a541b91aa936cc87345b163f2"},
        "presence_eligible_rows": {"train": 10879, "validation": 2779},
        "membership_rel": "Runs/2026-11-29_image_catalogue_inputs_v3_2/outputs/shared_membership_v3_2.csv",
        "membership_sha256": "bd635f81203e5a465dbd6db8da6a4b1422085af2c96f08605997b99da51937bf",
        "membership_rows": 34658,
        "loader_rows": {"presence": {"train": 10312, "validation": 1818}, "binary_class": {"train": 2199, "validation": 437}},
        "loader_positives": {"presence": {"train": 2227, "validation": 440}, "binary_class": {"train": 917, "validation": 140}},
        "shared_rows": {"B/presence/train": 10302, "B/presence/validation": 1809, "B/binary_class/train": 2199,
                        "B/binary_class/validation": 436, "A/presence/train": 10257, "A/presence/validation": 1790,
                        "A/binary_class/train": 2187, "A/binary_class/validation": 428},
        "bundle_sha256": {"catalogue_presence_train.csv": "6a359e0dfb811acda083c44b1e82a268b9f910981712f728b1e4b7daab3530fe",
                          "catalogue_presence_validation.csv": "f262fc6baa7f74d8f3445d53d559edd866e7b3fc86b622acdcd7e87908132c73",
                          "catalogue_binary_class_train.csv": "97780b9680cdf60154e0b698b1a88e573aa9f84132c82624526b37f02661b4e9",
                          "catalogue_binary_class_validation.csv": "b6770e2667f5c87fe30cd80b96d41a972c37f811bfae10440c61d039b6fa4a65",
                          "membership.csv": "bd635f81203e5a465dbd6db8da6a4b1422085af2c96f08605997b99da51937bf"},
    },
    "v3.1": {
        "label": "presence policy v3.1 (assembly v2; round 2)",
        "suffix": "",                                  # legacy directory names (outputs/inputs, outputs/audit, ...)
        "assembly_rel": "Runs/2026-11-21_model_ready_assembly_v2/outputs",
        "assembly_summary_sha256": "93ab5cc9952fdafa8d4d4f95c4742b303f4da57126a0f0c1615628b63ad618de",
        "y_sha256": {"train": "0fcd4dd4c16905a9dac1b3ffece9cf57de255976c7644de3d83474579281cf7c",
                     "validation": "ef79a5cbcab83b8c72d333354ae442ffdb31d2fdb572d6723ffd89781b0af22b"},
        "presence_eligible_rows": {"train": 10851, "validation": 2774},
        "membership_rel": "Runs/2026-11-27_catalogue_rerun_shared_v1/outputs/shared_sets/membership.csv",
        "membership_sha256": "d265a7c4c769051d801ac28e38deb3fe7ec419ae7c4d69f5d5cbb2237759624b",
        "membership_rows": 34596,
        "loader_rows": {"presence": {"train": 10284, "validation": 1815}, "binary_class": {"train": 2199, "validation": 437}},
        "loader_positives": {"presence": {"train": 2199, "validation": 437}, "binary_class": {"train": 917, "validation": 140}},
        "shared_rows": {"B/presence/train": 10274, "B/presence/validation": 1806, "B/binary_class/train": 2199,
                        "B/binary_class/validation": 436, "A/presence/train": 10229, "A/presence/validation": 1787,
                        "A/binary_class/train": 2187, "A/binary_class/validation": 428},
        "bundle_sha256": {"catalogue_presence_train.csv": "a8afe79e572abd0595c829d147e8de8480960729081f5387d533719ab56e44f5",
                          "catalogue_presence_validation.csv": "788e2cd01efe0d0551b3dbc9d312eedcc59043a41eee0bab080617487ecfabdc",
                          "catalogue_binary_class_train.csv": "97780b9680cdf60154e0b698b1a88e573aa9f84132c82624526b37f02661b4e9",
                          "catalogue_binary_class_validation.csv": "b6770e2667f5c87fe30cd80b96d41a972c37f811bfae10440c61d039b6fa4a65",
                          "membership.csv": "d265a7c4c769051d801ac28e38deb3fe7ec419ae7c4d69f5d5cbb2237759624b"},
    },
}
BUNDLE_FILES = tuple(RECEIPTS["v3.1"]["bundle_sha256"])
BUFFER = 0                                           # the cell-D buffer-0 files the loader reads


# ---- resolution (the single place) ---------------------------------------------------------------------------------------
_ACTIVE = [DEFAULT_LABEL_VERSION]


def validate(version) -> str:
    if version not in LABEL_VERSIONS:
        raise LabelReceiptError(f"label_version must be one of {LABEL_VERSIONS}, got {version!r}")
    return version


def active() -> str:
    return _ACTIVE[0]


def set_active(version: str) -> str:
    _ACTIVE[0] = validate(version)
    return _ACTIVE[0]


def resolve(version=None) -> str:
    """The explicit version if given, else the active one (default `DEFAULT_LABEL_VERSION`)."""
    return validate(version if version is not None else _ACTIVE[0])


@contextlib.contextmanager
def override(version: str):
    old = _ACTIVE[0]
    _ACTIVE[0] = validate(version)
    try:
        yield _ACTIVE[0]
    finally:
        _ACTIVE[0] = old


def receipt(version=None) -> dict:
    return RECEIPTS[resolve(version)]


def suffix(version=None) -> str:
    """Directory-name suffix: '' for v3.1 (the legacy names `inputs`, `audit`, `preds`, `results`), '_v3_2' for v3.2."""
    return receipt(version)["suffix"]


def sha256_file(path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


# ---- check 1: the frozen loader's two constants --------------------------------------------------------------------------
def apply_to_loader(module, root, version=None):
    """Point the (unmodified, hash-checked) frozen loader at the assembly of `version`; fail if the summary on disk differs.

    Called every time `tfc_common.load_frozen("data")` hands the module out, because the module object is shared: whoever asked
    last would otherwise decide what everybody reads."""
    v = resolve(version)
    r = RECEIPTS[v]
    module.ASSEMBLY = Path(r["assembly_rel"])
    module.MANIFEST_SHA256 = r["assembly_summary_sha256"]
    got = sha256_file(Path(root) / module.ASSEMBLY / "assembly_summary.json")
    if got != r["assembly_summary_sha256"]:
        raise LabelReceiptError(f"label_version {v}: {module.ASSEMBLY}/assembly_summary.json has sha256 {got}, "
                                f"the receipt says {r['assembly_summary_sha256']}")
    return module


# ---- check 2: what the loader actually returned ----------------------------------------------------------------------------
def verify_loader_meta(meta: dict, version, partition: str, task: str) -> None:
    """The loader's metadata must name the receipt's assembly summary and label file, and (presence) the receipt's count of
    presence-eligible clumps of the partition.  This is what catches a loader that was not repointed."""
    v = resolve(version)
    r = RECEIPTS[v]
    hashes = meta.get("input_sha256", {})
    asm = str(Path(r["assembly_rel"]) / "assembly_summary.json")
    ykey = str(Path(r["assembly_rel"]) / f"y_{partition}_buffer_{BUFFER}arcmin.csv")
    if hashes.get(asm) != r["assembly_summary_sha256"]:
        raise LabelReceiptError(f"label_version {v}: the loader did not read {asm} with the receipt hash "
                                f"(its inputs: {sorted(k for k in hashes if k.endswith('assembly_summary.json'))})")
    if hashes.get(ykey) != r["y_sha256"][partition]:
        raise LabelReceiptError(f"label_version {v}: the loader's label file {ykey} has hash {hashes.get(ykey)}, "
                                f"the receipt says {r['y_sha256'][partition]}")
    if task == "presence":
        got = meta.get("presence_eligible_rows")
        if got != r["presence_eligible_rows"][partition]:
            raise LabelReceiptError(f"label_version {v}: {partition} presence-eligible clumps {got}, "
                                    f"the receipt says {r['presence_eligible_rows'][partition]}")


# ---- membership ---------------------------------------------------------------------------------------------------------------
def membership_path(root, version=None) -> Path:
    return Path(root) / receipt(version)["membership_rel"]


def verify_membership_file(path, version=None) -> str:
    v = resolve(version)
    got = sha256_file(path)
    if got != RECEIPTS[v]["membership_sha256"]:
        raise LabelReceiptError(f"label_version {v}: membership file {path} has sha256 {got}, "
                                f"the receipt says {RECEIPTS[v]['membership_sha256']}")
    return got


# ---- check 3: a bundle directory (works where the repository does not exist: pt10) --------------------------------------------
def verify_bundle(bundle_dir, version=None, *, require_pins: bool = True) -> dict:
    """Fail-closed check of a bundle directory against the receipt of `version`.  Returns a summary that the stages record."""
    v = resolve(version)
    r = RECEIPTS[v]
    d = Path(bundle_dir)
    mpath = d / "bundle_manifest.json"
    if not mpath.exists():
        raise LabelReceiptError(f"{d}: no bundle_manifest.json; rebuild with 01_build_bundle.py --label-version {v}")
    man = json.loads(mpath.read_text())
    # a bundle written before the switch existed (outputs/inputs, 2026-11-28) carries no label_version: it is the v3.1 bundle
    recorded = man.get("label_version", "v3.1" if v == "v3.1" and "label_version" not in man else None)
    if recorded != v:
        raise LabelReceiptError(f"{d}: the bundle was built with label_version {man.get('label_version')!r}, this run wants {v!r}")
    files = {}
    for name in BUNDLE_FILES:
        p = d / name
        if not p.exists():
            raise LabelReceiptError(f"{d}: {name} is missing")
        got = sha256_file(p)
        files[name] = got
        listed = man["files"].get(name, {}).get("sha256")
        if listed != got:
            raise LabelReceiptError(f"{d}/{name}: sha256 {got} differs from the bundle manifest ({listed})")
        pin = r["bundle_sha256"][name]
        if pin is None and require_pins:
            raise LabelReceiptError(f"label_version {v}: the receipt has no pinned hash for {name} yet")
        if pin is not None and got != pin:
            raise LabelReceiptError(f"{d}/{name}: sha256 {got} differs from the receipt of label_version {v} ({pin})")
    if files["membership.csv"] != r["membership_sha256"]:
        raise LabelReceiptError(f"{d}/membership.csv is not the membership of label_version {v}")
    for task in ("presence", "binary_class"):
        for part in PARTITIONS:
            lm = man["loader_metadata"][f"{task}/{part}"]
            verify_loader_meta(lm, v, part, "presence" if task == "presence" else "other")
            if lm["rows"] != r["loader_rows"][task][part]:
                raise LabelReceiptError(f"label_version {v}: {task}/{part} has {lm['rows']} loader rows, receipt {r['loader_rows'][task][part]}")
            pos = int(lm["class_counts"]["1"])
            if pos != r["loader_positives"][task][part]:
                raise LabelReceiptError(f"label_version {v}: {task}/{part} has {pos} positives, receipt {r['loader_positives'][task][part]}")
    for key, n in r["shared_rows"].items():
        if man["shared_cohort_rows"][key] != n:
            raise LabelReceiptError(f"label_version {v}: shared cohort {key} has {man['shared_cohort_rows'][key]} rows, receipt {n}")
    return describe(v, bundle_manifest_sha256=sha256_file(mpath), bundle_files=files)


def describe(version=None, **extra) -> dict:
    """What every output records about its labels."""
    v = resolve(version)
    r = RECEIPTS[v]
    return {"label_version": v, "label": r["label"], "assembly": r["assembly_rel"],
            "assembly_summary_sha256": r["assembly_summary_sha256"], "membership_sha256": r["membership_sha256"],
            "y_buffer0_sha256": dict(r["y_sha256"]), **extra}

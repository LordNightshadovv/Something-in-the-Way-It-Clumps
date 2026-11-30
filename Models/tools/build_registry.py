#!/usr/bin/env python3
"""Regenerate Models/registry.csv and verify every stored model copy.

Usage (from anywhere; paths resolve from this file):
    python3 Models/tools/build_registry.py            # verify, then (re)write Models/registry.csv
    python3 Models/tools/build_registry.py --check    # verify and compare with the committed registry.csv; write nothing
    python3 Models/tools/build_registry.py --round2-saved [--check]   # require the round-2 save-run's FROZEN.json (see below)
    python3 Models/tools/build_registry.py --round3-saved [--check]   # require the round-3 catalogue run's FROZEN_round3.json (see below)

Saved models are registered automatically once their freeze file exists: round 2 (Runs/2026-11-29_round2_save_v1) through
Models/round2_shared_clumps_2026-11-27/FROZEN.json instead of the "not_saved" rows, round 3 (Runs/2026-11-28_tabular_fair_comparison_v1)
through Runs/2026-11-28_tabular_fair_comparison_v1/FROZEN_round3.json instead of the six "not_yet_trained" catalogue placeholders.
The two flags only make a missing freeze file an error instead of falling back to the placeholders.

What it verifies (exit status 1 on any failure, nothing is written on failure):
  * every weight file stored under Models/ is byte-identical (SHA-256 and size) to its source under Runs/;
  * frozen_snapshot/SHA256.json: every listed file exists and matches;
  * "Model Backups/2026-11-21_week9_pretest_v1" is the expected relative symlink into Models/ and resolves;
  * external hashes (TabPFN checkpoints, ImageNet backbones) are read from the run files that record them and
    cross-checked against the second run record where one exists;
  * every file under Models/ larger than 5 MiB is git-ignored (such files travel in a release asset set);
  * every "not_saved" row points at an existing evidence file in Runs/;
  * every file listed in Models/round2_shared_clumps_2026-11-27/FROZEN.json exists and still has its recorded SHA-256 and size;
  * every file listed in FROZEN_round3.json exists with its recorded SHA-256 and size, the round-3 model directory holds no other file, and every
    sidecar names label_version v3.2.

It never loads, unpickles or executes a model file: only bytes are read. Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "Models"
REGISTRY = MODELS / "registry.csv"
BIG_BYTES = 5 * 1024 * 1024  # files above this are git-ignored and shipped in a release asset set
RELEASE_1129 = "release-2026-11-29"      # asset set already uploaded and verified (round 1 forests at their new Models/ paths)
RELEASE_PENDING = "release-2026-11-29b"  # above 5 MiB, git-ignored, in the private release asset set 2026-11-29b (uploaded 2026-11-30)
COLUMNS = ["round", "model_id", "family", "task", "cohort", "models_path", "source_path", "sha256",
           "bytes", "storage", "status", "notes"]

R1 = "Models/round1_original_cellD_2026-11-21"
SNAP = f"{R1}/frozen_snapshot"
OLD_LINK = "Model Backups/2026-11-21_week9_pretest_v1"
OLD_LINK_TARGET = "../Models/round1_original_cellD_2026-11-21/frozen_snapshot"
W9 = "Runs/2026-11-21_week9_maruccia"
TABPFN = "Runs/2026-11-26_tabpfn_v2/outputs"
P1 = "Runs/2026-11-27_image_probe_v1/outputs"
CR = "Runs/2026-11-27_catalogue_rerun_shared_v1/outputs"
R2 = "Models/round2_shared_clumps_2026-11-27"
R2_FROZEN = f"{R2}/FROZEN.json"         # written by Runs/2026-11-29_round2_save_v1/scripts/03_finalize.py --write-frozen
R3_RUN = "Runs/2026-11-28_tabular_fair_comparison_v1"
R3_FROZEN = f"{R3_RUN}/FROZEN_round3.json"   # written by Runs/2026-11-28_tabular_fair_comparison_v1/freeze_round3.py --write
R3_CAT = "Models/round3_post_antigravity/catalogue/2026-11-28_tabular_fair_comparison_v1__label_v3_2"

# ---------------------------------------------------------------------------------------------------------
# Declarative spec.  Task names are normalised to presence / binary_class / mean_class everywhere
# (the week-9 files call them presence / classification / regression).
# ---------------------------------------------------------------------------------------------------------
TASK_NORM = {"presence": "presence", "classification": "binary_class", "regression": "mean_class"}

# (relative path inside the snapshot, run-directory name used in Runs/2026-11-21_week9_maruccia, family, task, status, cohort)
WEEK9 = [
    ("cell_D_sweep_v1/classification_lightgbm.joblib", "lightgbm", "classification", "test_eligible_frozen", "cell_D_buffer0"),
    ("cell_D_sweep_v1/classification_random_forest.joblib", "random_forest", "classification", "test_eligible_frozen", "cell_D_buffer0"),
    ("cell_D_sweep_v1/regression_lightgbm.joblib", "lightgbm", "regression", "test_eligible_frozen", "cell_D_buffer0"),
    ("cell_D_sweep_v1/regression_random_forest.joblib", "random_forest", "regression", "test_eligible_frozen", "cell_D_buffer0"),
    ("cell_D_presence_v1/presence_lightgbm.joblib", "lightgbm", "presence", "test_eligible_frozen", "cell_D_buffer0"),
    ("cell_D_presence_v1/presence_random_forest.joblib", "random_forest", "presence", "test_eligible_frozen", "cell_D_buffer0"),
    ("pilot_cell_A_buffer_0/classification_lgbm/model.joblib", "lightgbm", "classification", "historical_pilot", "cell_A_buffer0"),
    ("pilot_cell_A_buffer_0/classification_rf/model.joblib", "random_forest", "classification", "historical_pilot", "cell_A_buffer0"),
    ("pilot_cell_A_buffer_0/regression_lgbm/model.joblib", "lightgbm", "regression", "historical_pilot", "cell_A_buffer0"),
    ("pilot_cell_A_buffer_0/regression_rf/model.joblib", "random_forest", "regression", "historical_pilot", "cell_A_buffer0"),
]

# the three large forests that were uploaded in release asset set 2026-11-26 (at the old paths)
IN_RELEASE_1126 = {"cell_D_presence_v1/presence_random_forest.joblib",
                   "pilot_cell_A_buffer_0/classification_rf/model.joblib",
                   "pilot_cell_A_buffer_0/regression_rf/model.joblib"}

NEURAL_TASKS = ["presence", "classification", "regression"]
HANDWRITTEN = [("presence", v) for v in range(4)] + [("regression", v) for v in range(4)]
HANDWRITTEN_FINAL = {"presence_v2", "regression_v3"}  # Runs/2026-11-21_handwritten_nn/FROZEN.json final_weights
HANDWRITTEN_FIRST = {"presence_v0", "regression_v0"}  # FROZEN.json first_weights; first and final are the two versions scored on held-out data

ROUND3_CATALOGUE = [
    ("rf_frozen", "random_forest", "frozen week-9 random-forest configuration"),
    ("rf_logloss_optimal", "random_forest", "random forest with the log-loss-optimal configuration"),
    ("lgbm_frozen", "lightgbm", "frozen week-9 LightGBM configuration"),
    ("lgbm_logloss_optimal", "lightgbm", "LightGBM with the log-loss-optimal configuration"),
    ("linear_l2_plain", "logistic_probe", "L2 logistic regression, plain"),
    ("linear_l2_missing_ind", "logistic_probe", "L2 logistic regression with missing-value indicators"),
]
ROUND3_PROBE_VARIANTS = [
    ("v1", "original background-subtraction rule"),
    ("allsub", "all bands background-subtracted"),
    ("nosub", "no band background-subtracted"),
]


class VerifyError(Exception):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def row(**kw) -> dict:
    d = {c: "" for c in COLUMNS}
    d.update({k: ("" if v is None else str(v)) for k, v in kw.items()})
    assert set(d) == set(COLUMNS), set(d) - set(COLUMNS)
    return d


class Builder:
    def __init__(self):
        self.rows: list[dict] = []
        self.errors: list[str] = []
        self.verified_copies = 0
        self.round2_registered: set[str] = set()
        self.round3_registered: set[str] = set()

    def err(self, msg: str):
        self.errors.append(msg)

    # -- stored copies ----------------------------------------------------------------------------------
    def stored(self, *, rnd, model_id, family, task, cohort, models_path, source_path, status, notes, extra_sha=None):
        mp, sp = ROOT / models_path, ROOT / source_path
        if not mp.is_file():
            self.err(f"missing in Models/: {models_path}")
            return
        if not sp.is_file():
            self.err(f"missing source in Runs/: {source_path}")
            return
        h_m, h_s = sha256_file(mp), sha256_file(sp)
        b_m, b_s = mp.stat().st_size, sp.stat().st_size
        if h_m != h_s or b_m != b_s:
            self.err(f"NOT byte-identical: {models_path} ({h_m[:12]}, {b_m} B) vs {source_path} ({h_s[:12]}, {b_s} B)")
            return
        if extra_sha is not None and extra_sha != h_m:
            self.err(f"snapshot SHA256.json disagrees with file: {models_path}")
            return
        self.verified_copies += 1
        big = b_m > BIG_BYTES
        self.rows.append(row(round=rnd, model_id=model_id, family=family, task=task, cohort=cohort,
                             models_path=models_path, source_path=source_path, sha256=h_m, bytes=b_m,
                             storage=RELEASE_1129 if big else "git", status=status, notes=notes))

    # -- round 2 models written by the save-run (not copies of anything in Runs/) -------------------------
    def saved_round2(self, *, model_id, family, task, cohort, source_path, entry, notes):
        """A round-2 model whose weights were saved by Runs/2026-11-29_round2_save_v1.  The file must exist and hash to the value
        FROZEN.json recorded when the models were frozen; every further file of the entry (native text, sidecar) is checked too."""
        mp = entry["models_path"]
        if not (ROOT / source_path).exists():
            self.err(f"missing evidence file: {source_path}")
        bad = False
        for relpath, rec in entry["files"].items():
            fp = ROOT / relpath
            if not fp.is_file():
                self.err(f"missing saved round-2 file: {relpath}")
                bad = True
            elif sha256_file(fp) != rec["sha256"] or fp.stat().st_size != rec["bytes"]:
                self.err(f"saved round-2 file changed since FROZEN.json: {relpath}")
                bad = True
        if mp not in entry["files"]:
            self.err(f"FROZEN.json entry of {model_id} does not list its main file {mp}")
            bad = True
        if bad:
            return
        main = entry["files"][mp]
        self.round2_registered.add(model_id)
        self.rows.append(row(round="2", model_id=model_id, family=family, task=task, cohort=cohort, models_path=mp,
                             source_path=source_path, sha256=main["sha256"], bytes=main["bytes"],
                             storage=RELEASE_PENDING if main["bytes"] > BIG_BYTES else "git", status="validation_only",
                             notes=notes + " " + entry.get("registry_note", "")))

    # -- round 3 catalogue models written by Runs/2026-11-28_tabular_fair_comparison_v1 (frozen by FROZEN_round3.json) -------------
    def saved_round3(self, *, stem, files, meta, frozen_created):
        """One saved round-3 model (all files sharing `stem`).  `files` = {relative path: {sha256, bytes}} from FROZEN_round3.json; every file
        must exist and still hash to the recorded value; the sidecar is read to describe the model (it is hash-checked first)."""
        main = [n for n in files if n.endswith(".joblib") or n.endswith(".npz")]
        if len(main) != 1:
            self.err(f"round 3 {stem}: expected exactly one .joblib or .npz main file, found {main}")
            return
        mp = main[0]
        bad = False
        for relpath, rec in files.items():
            fp = ROOT / relpath
            if not fp.is_file():
                self.err(f"missing saved round-3 file: {relpath}")
                bad = True
            elif sha256_file(fp) != rec["sha256"] or fp.stat().st_size != rec["bytes"]:
                self.err(f"saved round-3 file changed since FROZEN_round3.json: {relpath}")
                bad = True
        if bad:
            return
        evidence = f"{R3_RUN}/outputs/preds_v3_2/{stem}.csv"
        if not (ROOT / evidence).is_file():
            self.err(f"missing evidence file: {evidence}")
            return
        if meta.get("label_version") != "v3.2":
            self.err(f"round 3 {stem}: sidecar label_version {meta.get('label_version')!r}, expected 'v3.2'")
            return
        fam = meta["family"]
        kind = ("native LightGBM text (.lgbm.txt) as well as a joblib pickle" if fam == "lightgbm" else
                "numeric .npz (np.load(allow_pickle=False))" if mp.endswith(".npz") else "joblib pickle")
        pickle_note = "" if mp.endswith(".npz") else " The .joblib is a pickle: load it only after checking this SHA-256."
        tail = f"seed {meta['seed']}" if meta.get("seed") is not None else "no seed (deterministic solver)"
        notes = (f"Round 3 catalogue model, comparator {meta['comparator']} ({meta.get('setting')}), feature set {meta['feature_set']}, "
                 f"P1 mode {meta['p1_mode']}, {tail}; fitted by {R3_RUN} on shared sample {meta['sample']} train clumps "
                 f"(n={meta['n_train']}), label version v3.2, validation only (no held-out file was read), frozen by {R3_FROZEN}. "
                 f"Stored as {kind}.{pickle_note} LightGBM fitted on CPU, deterministic (two fits bit-identical).")
        mid = f"r3_catalogue_{stem}"
        self.round3_registered.add(mid)
        main_rec = files[mp]
        self.rows.append(row(round="3", model_id=mid, family=fam, task=meta["task"], cohort=f"shared_{meta['sample']}", models_path=mp,
                             source_path=evidence, sha256=main_rec["sha256"], bytes=main_rec["bytes"],
                             storage=RELEASE_PENDING if main_rec["bytes"] > BIG_BYTES else "git", status="validation_only", notes=notes))

    # -- external ---------------------------------------------------------------------------------------
    def external(self, *, rnd, model_id, family, task, cohort, source_path, sha, nbytes, status, notes):
        if not (ROOT / source_path).is_file():
            self.err(f"missing evidence file: {source_path}")
        self.rows.append(row(round=rnd, model_id=model_id, family=family, task=task, cohort=cohort,
                             source_path=source_path, sha256=sha, bytes=nbytes, storage="external",
                             status=status, notes=notes))

    # -- not saved / not yet trained --------------------------------------------------------------------
    def unsaved(self, *, rnd, model_id, family, task, cohort, source_path, storage, status, notes):
        if source_path and not (ROOT / source_path).exists():
            self.err(f"missing evidence file: {source_path}")
        self.rows.append(row(round=rnd, model_id=model_id, family=family, task=task, cohort=cohort,
                             source_path=source_path, storage=storage, status=status, notes=notes))


def parse_tabpfn(b: Builder):
    txt = (ROOT / TABPFN / "checkpoint_hashes.txt").read_text()
    js = json.loads((ROOT / TABPFN / "checkpoint_hashes.json").read_text())["files"]
    out = {}
    for line in txt.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        m = re.match(r"^([0-9a-f]{64})\s+(\S+)\s+(\d+) bytes\s+\((.*)\)\s*$", line)
        if not m:
            b.err(f"unparsed line in checkpoint_hashes.txt: {line[:60]}")
            continue
        sha, name, nbytes, desc = m.group(1), m.group(2), int(m.group(3)), m.group(4)
        j = js.get(name)
        if not j or j["sha256"] != sha or j["size"] != nbytes or j["official_sha256"] != sha:
            b.err(f"checkpoint_hashes.txt and .json disagree for {name}")
        out[name] = (sha, nbytes, desc, j["repo"] if j else "")
    return out


def load_round2_frozen() -> dict:
    """Models/round2_shared_clumps_2026-11-27/FROZEN.json -> {registry model_id: entry}; exits with a clear message if it is absent."""
    p = ROOT / R2_FROZEN
    if not p.is_file():
        raise SystemExit(f"--round2-saved needs {R2_FROZEN}, written by the save-run's 03_finalize.py --write-frozen (not found)")
    data = json.loads(p.read_text())
    if data.get("round") != 2 or data.get("test_partition_opened") is not False or "models" not in data:
        raise SystemExit(f"{R2_FROZEN} is not a round-2 FROZEN.json (round / test_partition_opened / models)")
    if data.get("partial"):
        print(f"WARNING: {R2_FROZEN} is PARTIAL (a smoke run): only the models it lists are registered; do not commit the result", file=sys.stderr)
    return data["models"]


def load_round3_frozen() -> dict:
    """FROZEN_round3.json -> the parsed record; exits with a clear message if it is absent or is not a round-3 validation freeze."""
    p = ROOT / R3_FROZEN
    if not p.is_file():
        raise SystemExit(f"--round3-saved needs {R3_FROZEN}, written by freeze_round3.py --write (not found)")
    data = json.loads(p.read_text())
    if (data.get("round") != 3 or data.get("label_version") != "v3.2" or data.get("test_partition", {}).get("opened") is not False
            or data.get("saved_models", {}).get("directory") != R3_CAT or "files" not in data.get("saved_models", {})):
        raise SystemExit(f"{R3_FROZEN} is not the round-3 v3.2 catalogue FROZEN record (round / label_version / test_partition / directory)")
    return data


# ===== BEGIN round-3 image probe v2 block (Runs/2026-11-28_image_probe_v2; added 2026-11-29 by the Claude Sonnet subagent of the image-probe training run) =====
# Registers the 540 saved probe heads (one row per head file) once Runs/2026-11-28_image_probe_v2/FROZEN_round3.json exists, instead of the three
# "not_yet_trained" r3_probe_v2_* placeholders; without that file nothing changes.  Verified: every file of the head directory against the freeze record
# (per-file SHA-256 listing digest, manifest.csv, saving.json), every sidecar's npz hash and label_version v3.2, and the fit each head came from.
R3_IMG_RUN = "Runs/2026-11-28_image_probe_v2"
R3_IMG_FROZEN = f"{R3_IMG_RUN}/FROZEN_round3.json"
R3_IMG = "Models/round3_post_antigravity/image_probe_v2/2026-11-28_image_probe_v2__label_v3_2"


def register_round3_image(b) -> bool:
    """Add the saved round-3 image-probe heads to the builder; False (nothing added) if the run's FROZEN_round3.json does not exist yet."""
    fp = ROOT / R3_IMG_FROZEN
    if not fp.is_file():
        return False
    fr = json.loads(fp.read_text())
    if fr.get("round") != 3 or fr.get("test_partition_opened") is not False or fr.get("label_version") != "v3.2" or "saved_heads" not in fr:
        b.err(f"{R3_IMG_FROZEN} is not a round-3 validation freeze of the image probe (round / test_partition_opened / label_version / saved_heads)")
        return False
    hd = ROOT / R3_IMG
    files = sorted(p for p in hd.iterdir() if p.is_file() and p.name != ".DS_Store")
    lines = [f"{sha256_file(p)}  {p.name}" for p in files]
    digest = hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest()
    sh = fr["saved_heads"]
    if digest != sh["sha256_of_sorted_sha256sum_listing"] or len(files) != sh["n_files"]:
        b.err(f"{R3_IMG}: the files differ from {R3_IMG_FROZEN} (listing digest or file count)")
        return False
    listed = {}
    with (hd / "manifest.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            listed[r["path"]] = r["sha256"]
    if {p.name: sha256_file(p) for p in files if p.name != "manifest.csv"} != listed:
        b.err(f"{R3_IMG}/manifest.csv does not list exactly the files of the directory with their SHA-256")
        return False
    n = 0
    for npz in sorted(hd.glob("*.npz")):
        side = json.loads((hd / f"{npz.stem}.json").read_text())
        sp = side["spec"]
        if side.get("label_version") != "v3.2" or side.get("smoke") or side.get("npz_sha256") != sha256_file(npz) or side.get("key") != npz.stem:
            b.err(f"image-probe head {npz.name}: sidecar disagrees (label_version / smoke / npz hash / key)")
            continue
        fit = f"{R3_IMG_RUN}/outputs/fits/{npz.stem}.json"
        if not (ROOT / fit).is_file():
            b.err(f"missing fit of image-probe head {npz.name}: {fit}")
            continue
        clf = sp["task"] != "mean_class"
        ctl = sp["family"] == "control"
        fam = ("control_" if ctl else "") + ("logistic_probe" if clf else "ridge_probe")
        what = (f"brightness control {sp['net']}" if ctl else f"{sp['net']} {sp['featset']}") + f", background variant {sp['variant']}" \
            + (" (primary)" if side.get("is_primary_variant") else " (comparison)") + f", representation {sp['rep']}, ln={sp['ln']}, area={sp['area']}, buffer {sp['buffer']}"
        nbytes = npz.stat().st_size
        b.rows.append(row(round="3", model_id=f"r3_probe_v2_{npz.stem}", family=fam, task=sp["task"],
                          cohort=f"image_{sp['sample']}" + ("" if sp["buffer"] == 0 else f"_buffer{sp['buffer']}"),
                          models_path=f"{R3_IMG}/{npz.name}", source_path=fit, sha256=sha256_file(npz), bytes=nbytes,
                          storage=RELEASE_PENDING if nbytes > BIG_BYTES else "git", status="validation_only",
                          notes=(f"{what}. Linear head on frozen ImageNet features (one npz per configuration, {len(side['saved_penalties'])} penalties saved; "
                                 "np.load(allow_pickle=False); keys coef, intercept, lam, feature_mean, feature_scale, ...). Fitted by Runs/2026-11-28_image_probe_v2 "
                                 "(label_version v3.2, train and validation only; test not approved); the features stay on pt10, the backbone is external and not saved.")))
        n += 1
    if n != fr["n_configurations"]:
        b.err(f"{R3_IMG}: registered {n} heads, {R3_IMG_FROZEN} says {fr['n_configurations']} configurations")
    return True
# ===== END round-3 image probe v2 block =====


# ===== BEGIN round-3 shared-train image probe refit block (Runs/2026-11-29_round3_shared_train_followup_v1; added 2026-11-29 by the Claude Sonnet subagent of the follow-up) =====
# Registers the 60 probe heads refitted on the SHARED-TRAIN cohort (primary variant allsub CNNs + brightness controls; train and validation only) when their directory
# exists.  Verified: manifest.csv against the files, every sidecar (label_version v3.2, not a smoke run, npz hash, training size = the shared-train size recorded in
# cohort_receipt.txt) and the fit each head came from.  Without the directory nothing changes.
R3_ST_RUN = "Runs/2026-11-29_round3_shared_train_followup_v1"
R3_ST = "Models/round3_post_antigravity/image_probe_v2_shared_train/2026-11-29_round3_shared_train_followup_v1__label_v3_2"


def register_round3_shared_train(b) -> bool:
    """Add the saved shared-train probe heads to the builder; False (nothing added) if their directory does not exist yet."""
    hd = ROOT / R3_ST
    if not hd.is_dir():
        return False
    files = sorted(p for p in hd.iterdir() if p.is_file() and p.name != ".DS_Store")
    listed = {}
    with (hd / "manifest.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            listed[r["path"]] = r["sha256"]
    if {p.name: sha256_file(p) for p in files if p.name != "manifest.csv"} != listed:
        b.err(f"{R3_ST}/manifest.csv does not list exactly the files of the directory with their SHA-256")
        return False
    receipt = json.loads((hd / "cohort_receipt.txt").read_text())
    if receipt.get("label_version") != "v3.2":
        b.err(f"{R3_ST}/cohort_receipt.txt is not a v3.2 receipt")
        return False
    n = 0
    for npz in sorted(hd.glob("*.npz")):
        side = json.loads((hd / f"{npz.stem}.json").read_text())
        sp = side["spec"]
        shared_n = receipt["cohort"][f"{sp['sample']}/{sp['task']}"]["n_train"]
        if (side.get("label_version") != "v3.2" or side.get("smoke") or side.get("npz_sha256") != sha256_file(npz) or side.get("key") != npz.stem
                or side.get("n_train") != shared_n):
            b.err(f"shared-train head {npz.name}: sidecar disagrees (label_version / smoke / npz hash / key / shared-train size)")
            continue
        fit = f"{R3_ST_RUN}/outputs/fits/{npz.stem}.json"
        if not (ROOT / fit).is_file():
            b.err(f"missing fit of shared-train head {npz.name}: {fit}")
            continue
        clf = sp["task"] != "mean_class"
        ctl = sp["family"] == "control"
        fam = ("control_" if ctl else "") + ("logistic_probe" if clf else "ridge_probe")
        what = (f"brightness control {sp['net']}" if ctl else f"{sp['net']} {sp['featset']}") + f", background variant {sp['variant']}" \
            + (" (primary)" if side.get("is_primary_variant") else " (comparison)") + f", representation {sp['rep']}, ln={sp['ln']}, area={sp['area']}, buffer {sp['buffer']}"
        nbytes = npz.stat().st_size
        b.rows.append(row(round="3", model_id=f"r3_probe_v2_shared_train_{npz.stem}", family=fam, task=sp["task"],
                          cohort=f"shared_{sp['sample']}", models_path=f"{R3_ST}/{npz.name}", source_path=fit, sha256=sha256_file(npz), bytes=nbytes,
                          storage=RELEASE_PENDING if nbytes > BIG_BYTES else "git", status="validation_only",
                          notes=(f"{what}. Linear head on frozen ImageNet features REFITTED ON THE SHARED-TRAIN COHORT ({side['n_train']} training clumps, the rows the catalogue "
                                 "models train on; like for like with them; one npz per configuration, all penalties saved; np.load(allow_pickle=False)). Fitted by "
                                 "Runs/2026-11-29_round3_shared_train_followup_v1 (label_version v3.2, train and validation only; test not approved); the features stay on pt10, "
                                 "the backbone is external and not saved.")))
        n += 1
    if n != receipt["n_configurations"]:
        b.err(f"{R3_ST}: registered {n} heads, cohort_receipt.txt says {receipt['n_configurations']} configurations")
    return True
# ===== END round-3 shared-train image probe refit block =====


def build(round2_saved: dict | None = None, round3_frozen: dict | None = None) -> Builder:
    """round2_saved: {model_id: FROZEN.json entry} to register the saved round-2 models; None keeps the 'not_saved' rows."""
    b = Builder()

    # ---- frozen snapshot sanity (SHA256.json, symlink) ----------------------------------------------------
    snap = ROOT / SNAP
    sums = json.loads((snap / "SHA256.json").read_text())
    n_bad = 0
    for k, v in sums.items():
        p = snap / k
        if not p.is_file() or sha256_file(p) != v:
            n_bad += 1
            b.err(f"frozen_snapshot/SHA256.json entry fails: {k}")
    link = ROOT / OLD_LINK
    if not link.is_symlink():
        b.err(f"{OLD_LINK} is not a symlink")
    elif os.readlink(link) != OLD_LINK_TARGET:
        b.err(f"{OLD_LINK} points to {os.readlink(link)}, expected {OLD_LINK_TARGET}")
    elif not (link / "SHA256.json").is_file():
        b.err(f"{OLD_LINK} does not resolve to the snapshot")
    snap_by_rel = sums

    # ---- round 1: week-9 LightGBM / random forest (live in frozen_snapshot; originals stay in Runs/) -------
    for rel_in_snap, family, task, status, cohort in WEEK9:
        tn = TASK_NORM[task]
        pilot = status == "historical_pilot"
        mid = f"r1_week9_{'pilotA_' if pilot else ''}{tn}_{family}"
        notes = ("Moved from 'Model Backups/2026-11-21_week9_pretest_v1' (old path is now a compatibility symlink); "
                 f"byte-identical to the original under {W9}/; listed in frozen_snapshot/SHA256.json. ")
        notes += ("Historical cell A pilot, NOT designated for test (Model Backups README)." if pilot else
                  "One of the six cell D models designated for test evaluation (Model Backups README).")
        if rel_in_snap in IN_RELEASE_1126:
            notes += " Also held in release asset set 2026-11-26 at the old 'Model Backups/...' and Runs/ paths."
        b.stored(rnd="1", model_id=mid, family=family, task=tn, cohort=cohort,
                 models_path=f"{SNAP}/{rel_in_snap}", source_path=f"{W9}/{rel_in_snap}", status=status,
                 notes=notes, extra_sha=snap_by_rel.get(rel_in_snap))

    # ---- round 1: catalogue_neural (numpy npz, 3 seeds each) -----------------------------------------------
    for t in NEURAL_TASKS:
        tn = TASK_NORM[t]
        b.stored(rnd="1", model_id=f"r1_cellD_neural_{tn}", family="mlp_numpy", task=tn, cohort="cell_D_buffer0",
                 models_path=f"{R1}/catalogue_neural/{t}_winner.npz",
                 source_path=f"Runs/2026-11-21_cell_D_neural/{t}_winner.npz", status="test_scored_benchmark",
                 notes=("npz keys columns, median, center, scale, w, b, v, a: one-hidden-layer ReLU MLP, three seeds (42, 17, 103) "
                        "stacked along axis 0. Weights were chosen on validation; the test partition was already scored by "
                        "Runs/2026-11-21_cell_D_neural/evaluate.py; not among the six designated test models. "
                        "Run was locked retroactively on 2026-11-28 (FROZEN.json)."))

    # ---- round 1: handwritten NN (human-reasoned, not trained) ---------------------------------------------
    for t, v in HANDWRITTEN:
        name = f"{t}_v{v}"
        final, first = name in HANDWRITTEN_FINAL, name in HANDWRITTEN_FIRST
        scored = final or first
        b.stored(rnd="1", model_id=f"r1_handwritten_{name}", family="handwritten_nn", task=TASK_NORM[t],
                 cohort="cell_D_buffer0", models_path=f"{R1}/handwritten_nn/{name}.json",
                 source_path=f"Runs/2026-11-21_handwritten_nn/weights/{name}.json",
                 status="test_scored_benchmark" if scored else "historical_pilot",
                 notes=("Hand-set 14->4 ReLU->1 network, no fitting. "
                        + ("Final weights (Runs/2026-11-21_handwritten_nn/FROZEN.json); first and final versions were scored on validation and test "
                           "by scripts/evaluate_heldout.py (outputs/heldout_scores.json). " if final else
                           "First version (FROZEN.json first_weights); first and final versions were scored on validation and test "
                           "by scripts/evaluate_heldout.py (outputs/heldout_scores.json). " if first else
                           "Intermediate revision kept for the revision history; not among the two versions scored on held-out data. ")))

    # ---- round 1: TabPFN v2 checkpoints (external; hashes from the run's checkpoint_hashes) -----------------
    tab = parse_tabpfn(b)
    for name, mid, tasks, which in [
        ("tabpfn-v2-classifier-finetuned-zk73skhh.ckpt", "r1_tabpfn_v2_classifier", "presence;binary_class", "classifier"),
        ("tabpfn-v2-regressor.ckpt", "r1_tabpfn_v2_regressor", "mean_class", "regressor"),
    ]:
        if name not in tab:
            b.err(f"TabPFN checkpoint {name} not found in checkpoint_hashes.txt")
            continue
        sha, nbytes, desc, repo = tab[name]
        b.external(rnd="1", model_id=mid, family="tabpfn", task=tasks, cohort="cell_D_buffer0",
                   source_path=f"{TABPFN}/checkpoint_hashes.txt", sha=sha, nbytes=nbytes, status="test_eligible_frozen",
                   notes=(f"Pretrained {which} checkpoint {name} from Hugging Face repo {repo} (fetched via hf-mirror.com, hash-verified); "
                          "NOT copied into this repository (in-context model, no weights were trained). Frozen by Runs/2026-11-26_tabpfn_v2/FROZEN.json "
                          "before its one-shot test scoring; not among the six models the Model Backups README designates."))

    # ---- rounds 2,3: ImageNet backbones --------------------------------------------------------------------
    wh = json.loads((ROOT / P1 / "weights_hashes.json").read_text())
    for key, mid, nm in [("resnet18", "shared_resnet18_imagenet", "ResNet-18"),
                         ("convnext_tiny", "shared_convnext_tiny_imagenet", "ConvNeXt-Tiny")]:
        w = wh[key]
        if w.get("prefix_matches") is not True or not w["sha256"].startswith(w["embedded_hash_prefix"]):
            b.err(f"weights_hashes.json prefix check failed for {key}")
        b.external(rnd="2,3", model_id=mid, family="pretrained_backbone", task="feature_extractor", cohort="imagenet",
                   source_path=f"{P1}/weights_hashes.json", sha=w["sha256"], nbytes=w["bytes"], status="validation_only",
                   notes=(f"Frozen torchvision {w['weights_enum']} weights ({w['url']}); not trained here and not copied into this repository. "
                          f"Used only as frozen feature extractors for the image probes of {nm}."))

    # ---- round 2: catalogue refits (not saved) -------------------------------------------------------------
    cat_json = sorted((ROOT / CR / "cat_preds").glob("*.json"))
    if len(cat_json) != 18:
        b.err(f"expected 18 cat_preds json files, found {len(cat_json)}")
    for p in cat_json:
        cohort, task, fam = p.stem.split("__")
        if round2_saved and f"r2_catalogue_{cohort}_{task}_{fam}" in round2_saved:
            b.saved_round2(model_id=f"r2_catalogue_{cohort}_{task}_{fam}", family=fam, task=task, cohort=cohort, source_path=rel(p),
                           entry=round2_saved[f"r2_catalogue_{cohort}_{task}_{fam}"],
                           notes=("Refit by Runs/2026-11-29_round2_save_v1 with the frozen round-1 configuration and seed 42 (labels v3.1) "
                                  "on the inputs of Runs/2026-11-27_catalogue_rerun_shared_v1, then saved (joblib pickle: load only after "
                                  "checking this SHA-256; LightGBM models also as native text). Validation only."))
            continue
        b.unsaved(rnd="2", model_id=f"r2_catalogue_{cohort}_{task}_{fam}", family=fam, task=task, cohort=cohort,
                  source_path=rel(p), storage="not_saved", status="validation_only",
                  notes=("Fitted in Runs/2026-11-27_catalogue_rerun_shared_v1 but the model object was not saved; only validation predictions and "
                         "metadata exist. To be produced by a separate save-run (pending). "
                         + ("'own' cohort = the frozen round-1 configuration refit on the full original training set (reproduction check)."
                            if cohort == "own" else "Frozen round-1 configuration refit on the clumps shared with the image dataset.")))

    # ---- round 2: image probe v1 fits (not saved: predictions and grid scores only) ------------------------
    for p in sorted((ROOT / P1 / "fits").glob("*.json")):
        meta = json.loads(p.read_text())
        sample, net, fset, validity, task = p.stem.split("__")
        fam = "ridge_probe" if task == "mean_class" else "logistic_probe"
        if round2_saved and f"r2_probe_v1_{p.stem}" in round2_saved:
            b.saved_round2(model_id=f"r2_probe_v1_{p.stem}", family=fam, task=task, cohort=f"image_{sample}", source_path=rel(p),
                           entry=round2_saved[f"r2_probe_v1_{p.stem}"],
                           notes=(f"net={net}, feature_set={fset}, validity={validity}. Refit by Runs/2026-11-29_round2_save_v1 at the penalty "
                                  "selected in image probe v1 on the probe's own training clumps and saved as numeric .npz (coef, intercept, "
                                  "mu, sd; np.load(allow_pickle=False)). Validation only."))
            continue
        b.unsaved(rnd="2", model_id=f"r2_probe_v1_{p.stem}", family=fam, task=task, cohort=f"image_{sample}",
                  source_path=rel(p), storage="not_saved", status="validation_only",
                  notes=(f"net={net}, feature_set={fset}, validity={validity}. Only the validation predictions for each penalty on the grid and "
                         "the grid scores were kept (the npz holds the single key val_pred); coefficients and intercepts were not saved. "
                         "Re-fit is cheap from the extracted features (Runs/2026-11-27_image_probe_v1/scripts/fit_probe.py)."))

    # ---- round 2: probe refits inside the catalogue re-run (not saved) -------------------------------------
    for p in sorted((ROOT / CR / "probe_preds").glob("*.npz")):
        parts = p.stem.split("__")
        if parts[-1] == "constant":
            continue  # constant baselines have no weights
        task = [x for x in parts if x in ("presence", "binary_class", "mean_class")][0]
        fam = "ridge_probe" if task == "mean_class" else "logistic_probe"
        sample = [x for x in parts if x in ("A", "B")][0]
        if round2_saved and f"r2_catrerun_{p.stem}" in round2_saved:
            b.saved_round2(model_id=f"r2_catrerun_{p.stem}", family=fam, task=task, cohort=f"shared_{sample}", source_path=rel(p),
                           entry=round2_saved[f"r2_catrerun_{p.stem}"],
                           notes=("Probe refit of Runs/2026-11-27_catalogue_rerun_shared_v1 repeated by Runs/2026-11-29_round2_save_v1 and "
                                  "saved as numeric .npz (coef, intercept, mu, sd; np.load(allow_pickle=False)). Validation only."))
            continue
        b.unsaved(rnd="2", model_id=f"r2_catrerun_{p.stem}", family=fam, task=task, cohort=f"shared_{sample}",
                  source_path=rel(p), storage="not_saved", status="validation_only",
                  notes="Probe refit on the shared clumps in Runs/2026-11-27_catalogue_rerun_shared_v1; only predictions kept, weights not saved.")

    if round2_saved:
        unknown = sorted(set(round2_saved) - b.round2_registered)
        if unknown:
            b.err(f"FROZEN.json lists {len(unknown)} model(s) the registry has no round-2 row for (or whose files failed verification): {unknown[:5]}")

    # ---- round 3: catalogue (saved by Runs/2026-11-28_tabular_fair_comparison_v1) or placeholders ---------------------
    if round3_frozen:
        models = round3_frozen["saved_models"]
        mdir = ROOT / R3_CAT
        listed = set(models["files"])
        if sha256_file(mdir / "manifest.csv") != models["manifest_csv_sha256"]:
            b.err(f"{R3_CAT}/manifest.csv changed since FROZEN_round3.json")
        stray = sorted(p.name for p in mdir.iterdir() if p.is_file() and p.name not in listed and p.name not in (".DS_Store", "manifest.csv"))
        if stray:
            b.err(f"{len(stray)} file(s) in {R3_CAT} are not listed in FROZEN_round3.json: {stray[:3]}")
        by_stem: dict[str, dict] = {}
        for name, rec in models["files"].items():
            stem = name
            for suf in (".lgbm.txt", ".joblib", ".npz", ".json"):
                if name.endswith(suf):
                    stem = name[: -len(suf)]
                    break
            by_stem.setdefault(stem, {})[f"{R3_CAT}/{name}"] = rec
        if len(by_stem) != models["n_models"]:
            b.err(f"FROZEN_round3.json says {models['n_models']} models, its file list has {len(by_stem)} stems")
        for stem, files in sorted(by_stem.items()):
            sidecar = ROOT / R3_CAT / f"{stem}.json"
            if not sidecar.is_file():
                b.err(f"round 3 model without a sidecar: {stem}")
                continue
            if sha256_file(sidecar) != files[f"{R3_CAT}/{stem}.json"]["sha256"]:
                b.err(f"round 3 sidecar changed since FROZEN_round3.json: {stem}.json")
                continue
            b.saved_round3(stem=stem, files=files, meta=json.loads(sidecar.read_text()), frozen_created=round3_frozen.get("created"))
    for key, fam, desc in (ROUND3_CATALOGUE if not round3_frozen else []):
        b.unsaved(rnd="3", model_id=f"r3_catalogue_{key}", family=fam, task="presence;binary_class", cohort="shared_A;shared_B",
                  source_path="Runs/2026-11-28_tabular_fair_comparison_v1/outputs/PLAN.md", storage="not_yet_trained", status="pending",
                  notes=(f"{desc}. Placeholder: will be filled by Runs/2026-11-28_tabular_fair_comparison_v1 (planned fits; not run yet). "
                         "Feature sets full / no_midir_derived / herschel_photometry_only; seeds 42, 17, 103."))
    # ===== BEGIN round-3 image probe v2 (call; the definition is above) =====
    r3_image_registered = register_round3_image(b)      # False (the placeholders below stay) until Runs/2026-11-28_image_probe_v2/FROZEN_round3.json exists
    # ===== END round-3 image probe v2 (call) =====
    # ===== BEGIN round-3 shared-train image probe refit (call; the definition is above) =====
    register_round3_shared_train(b)                     # False (nothing added) until Models/.../image_probe_v2_shared_train/<run-id>/ exists
    # ===== END round-3 shared-train image probe refit (call) =====
    for key, desc in (ROUND3_PROBE_VARIANTS if not r3_image_registered else []):
        b.unsaved(rnd="3", model_id=f"r3_probe_v2_{key}", family="logistic_probe;ridge_probe", task="presence;binary_class;mean_class",
                  cohort="image_A;image_B", source_path="Runs/2026-11-28_image_probe_v2/outputs/PLAN.md",
                  storage="not_yet_trained", status="pending",
                  notes=(f"Variant '{key}' ({desc}). Placeholder: will be filled by Runs/2026-11-28_image_probe_v2 (planned, not yet run; "
                         "the plan lists 540 configurations across all variants)."))
    return b


def check_models_tree(b: Builder):
    """Every file under Models/ above 5 MiB must be git-ignored; every registered models_path must exist."""
    registered = {r["models_path"] for r in b.rows if r["models_path"]}
    for p in sorted(MODELS.rglob("*")):
        if not p.is_file() or p.name == ".DS_Store":
            continue
        if p.stat().st_size > BIG_BYTES:
            try:
                ignored = subprocess.run(["git", "-C", str(ROOT), "check-ignore", "-q", rel(p)]).returncode == 0
            except FileNotFoundError:
                ignored = True
                print("warning: git not found, skipping ignore check", file=sys.stderr)
            if not ignored:
                b.err(f"file above 5 MiB is not git-ignored: {rel(p)}")
    for mp in registered:
        if not (ROOT / mp).is_file():
            b.err(f"registered models_path missing: {mp}")


def render(rows: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="verify and compare with the existing registry.csv; write nothing")
    ap.add_argument("--round2-saved", action="store_true",
                    help="require Models/round2_shared_clumps_2026-11-27/FROZEN.json (error if absent); without the flag the saved "
                         "round-2 models are registered whenever that file exists, else the 'not_saved' rows are written")
    ap.add_argument("--round3-saved", action="store_true",
                    help=f"require {R3_FROZEN} (error if absent); without the flag the saved round-3 catalogue models are registered "
                         "whenever that file exists, else the 'not_yet_trained' placeholders are written")
    args = ap.parse_args()

    use2 = args.round2_saved or (ROOT / R2_FROZEN).is_file()
    use3 = args.round3_saved or (ROOT / R3_FROZEN).is_file()
    b = build(load_round2_frozen() if use2 else None, load_round3_frozen() if use3 else None)
    check_models_tree(b)
    if b.errors:
        print("VERIFICATION FAILED:", file=sys.stderr)
        for e in b.errors:
            print("  -", e, file=sys.stderr)
        return 1
    text = render(b.rows)
    summary = f"{len(b.rows)} registry rows; {b.verified_copies} stored copies verified byte-identical to their sources"
    if args.check:
        if not REGISTRY.is_file():
            print("registry.csv does not exist", file=sys.stderr)
            return 1
        if REGISTRY.read_text() != text:
            print("registry.csv is out of date: run build_registry.py without --check to regenerate", file=sys.stderr)
            return 1
        print(f"OK (--check): registry.csv up to date; {summary}")
        return 0
    REGISTRY.write_text(text)
    print(f"wrote {rel(REGISTRY)}: {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

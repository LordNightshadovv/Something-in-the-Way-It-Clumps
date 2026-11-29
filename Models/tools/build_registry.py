#!/usr/bin/env python3
"""Regenerate Models/registry.csv and verify every stored model copy.

Usage (from anywhere; paths resolve from this file):
    python3 Models/tools/build_registry.py            # verify, then (re)write Models/registry.csv
    python3 Models/tools/build_registry.py --check    # verify and compare with the committed registry.csv; write nothing
    python3 Models/tools/build_registry.py --round2-saved [--check]
                                                      # AFTER the round-2 save-run (Runs/2026-11-29_round2_save_v1) and its FROZEN.json:
                                                      # register the saved round-2 models instead of the "not_saved" rows (off by default)

What it verifies (exit status 1 on any failure, nothing is written on failure):
  * every weight file stored under Models/ is byte-identical (SHA-256 and size) to its source under Runs/;
  * frozen_snapshot/SHA256.json: every listed file exists and matches;
  * "Model Backups/2026-11-21_week9_pretest_v1" is the expected relative symlink into Models/ and resolves;
  * external hashes (TabPFN checkpoints, ImageNet backbones) are read from the run files that record them and
    cross-checked against the second run record where one exists;
  * every file under Models/ larger than 5 MiB is git-ignored (such files travel in a release asset set);
  * every "not_saved" row points at an existing evidence file in Runs/;
  * with --round2-saved: every file listed in Models/round2_shared_clumps_2026-11-27/FROZEN.json exists and still has its recorded SHA-256 and size.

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
RELEASE_PENDING = "release-2026-11-29"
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
                             storage=RELEASE_PENDING if big else "git", status=status, notes=notes))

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


def build(round2_saved: dict | None = None) -> Builder:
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

    # ---- round 3: placeholders (not yet trained) -----------------------------------------------------------
    for key, fam, desc in ROUND3_CATALOGUE:
        b.unsaved(rnd="3", model_id=f"r3_catalogue_{key}", family=fam, task="presence;binary_class", cohort="shared_A;shared_B",
                  source_path="Runs/2026-11-28_tabular_fair_comparison_v1/outputs/PLAN.md", storage="not_yet_trained", status="pending",
                  notes=(f"{desc}. Placeholder: will be filled by Runs/2026-11-28_tabular_fair_comparison_v1 (planned fits; not run yet). "
                         "Feature sets full / no_midir_derived / herschel_photometry_only; seeds 42, 17, 103."))
    for key, desc in ROUND3_PROBE_VARIANTS:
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
                    help="register the saved round-2 models listed in Models/round2_shared_clumps_2026-11-27/FROZEN.json "
                         "(after the save-run) instead of the 'not_saved' rows; default off")
    args = ap.parse_args()

    b = build(load_round2_frozen() if args.round2_saved else None)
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

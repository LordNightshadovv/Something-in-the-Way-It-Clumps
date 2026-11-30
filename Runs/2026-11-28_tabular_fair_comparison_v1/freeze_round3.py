#!/usr/bin/env python3
"""Freeze record of the round-3 catalogue run: writes `FROZEN_round3.json` (Mac; reads and hashes only, nothing is loaded or unpickled).

Run after the fits, the aggregation, the provenance file and every README edit of this run:

    python -B freeze_round3.py            # dry run: verify everything, print the summary, write nothing
    python -B freeze_round3.py --write    # also write FROZEN_round3.json (never overwrites an existing one)

What it verifies before it writes (exit status 1 and nothing written otherwise):
  * the v3.2 input bundle against the label receipt (tfc_labels.verify_bundle);
  * every saved model: the sidecar names label_version v3.2, every file it lists exists with the recorded SHA-256, every file of the model
    directory is listed in manifest.csv and re-hashes to its manifest value, and the manifest lists nothing that is missing;
  * 188 prediction files (csv + json), each with a model sidecar of the same stem and the same label version;
  * no file name anywhere under the model directory, `outputs/preds_v3_2` or `outputs/results_v3_2` carries the held-out marker
    (the pattern of tfc_common.HELD_OUT_NAME), and `outputs/inputs_v3_2` holds exactly the five train / validation files plus the manifest.
The record lists the SHA-256 of the scripts, tests, config documents, the input bundle, the saved-model manifest and every saved model file,
every prediction file, every results file, the logs and `provenance.json`, with the environments the fits ran in.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN / "scripts"))

import tfc_common as C          # noqa: E402
import tfc_labels as LV         # noqa: E402
import tfc_modelio as MIO       # noqa: E402

VERSION = "v3.2"
RUN_REL = "Runs/2026-11-28_tabular_fair_comparison_v1"
MODELS_REL = "Models/round3_post_antigravity/catalogue/2026-11-28_tabular_fair_comparison_v1__label_v3_2"
OUT = RUN / "FROZEN_round3.json"
BIG_BYTES = 5 * 1024 * 1024
# the pt10 runtime of PLAN step 2b (checked on 2026-11-29 before the fits; the same values are in every LightGBM sidecar)
PT10_RUNTIME = {
    "machine": "pt10 (yons-Z790-EAGLE-AX), Linux 6.14.0-37-generic, 32 logical CPUs",
    "python_executable": "/home/yons/astro-week9-pilot-20261121/runtime/bin/python (-> miniconda3/envs/logos)",
    "lib_lightgbm_so_sha256": "77f732793f3b723b64d461f4458e65207f58f628d0d41f04264ce7aff4abaad9",
    "device": "cpu (device_type='cpu', deterministic=True, force_col_wise=True), --jobs 4, OMP_NUM_THREADS=4, --cpu-repeats 2",
    "pytest_for_tests_gpu": "pytest 8.3.4 copied from ~/astro-r2save-20261129/venv into ~/astro-tfc-20261128/pytest_only (PYTHONPATH); every other import from the runtime",
}


def rel(p: Path) -> str:
    return p.relative_to(C.ROOT).as_posix()


def hash_tree(directory: Path, pattern="*", *, skip=()) -> dict:
    out = {}
    for p in sorted(directory.glob(pattern)):
        if p.is_file() and p.name != ".DS_Store" and p.name not in skip:
            out[p.name] = {"sha256": C.sha256_file(p), "bytes": p.stat().st_size}
    return out


def verify(problems: list) -> dict:
    models = C.ROOT / MODELS_REL
    preds = C.preds_dir(VERSION)
    results = C.results_dir(VERSION)
    bundle = C.inputs_dir(VERSION)

    LV.set_active(VERSION)
    receipt = LV.verify_bundle(bundle, VERSION)                       # raises LabelReceiptError on any mismatch

    # saved models
    sidecars = {p.stem: json.loads(p.read_text()) for p in sorted(models.glob("*.json"))}
    man = MIO.read_manifest(models)
    on_disk = {p.name for p in models.iterdir() if p.is_file() and p.name not in (".DS_Store", "manifest.csv")}
    if on_disk != set(man):
        problems.append(f"manifest.csv and the directory disagree: only on disk {sorted(on_disk - set(man))[:3]}, only in manifest {sorted(set(man) - on_disk)[:3]}")
    model_files = {}
    for name in sorted(on_disk):
        h = C.sha256_file(models / name)
        if name in man and man[name] != h:
            problems.append(f"manifest.csv SHA-256 differs from the file: {name}")
        model_files[name] = {"sha256": h, "bytes": (models / name).stat().st_size}
    versions = Counter()
    for stem, meta in sidecars.items():
        if meta.get("label_version") != VERSION:
            problems.append(f"{stem}.json: label_version {meta.get('label_version')!r}")
        if meta.get("run_id") != MODELS_REL.rsplit("/", 1)[1]:
            problems.append(f"{stem}.json: run_id {meta.get('run_id')!r}")
        if meta.get("smoke"):
            problems.append(f"{stem}.json: is a smoke model")
        for name, sha in meta.get("model_files_sha256", {}).items():
            if name not in model_files or model_files[name]["sha256"] != sha:
                problems.append(f"{stem}.json: {name} missing or different from the recorded SHA-256")
        versions[json.dumps(meta.get("versions"), sort_keys=True)] += 1

    # predictions
    pred_files = hash_tree(preds)
    pred_csv = {n[:-4] for n in pred_files if n.endswith(".csv")}
    if len(pred_csv) != 188:
        problems.append(f"expected 188 prediction csv files, found {len(pred_csv)}")
    for stem in sorted(pred_csv):
        if stem not in sidecars:
            problems.append(f"prediction without a saved model sidecar: {stem}")
        pj = preds / f"{stem}.json"
        if not pj.is_file() or json.loads(pj.read_text()).get("label_version") != VERSION:
            problems.append(f"prediction sidecar missing or not {VERSION}: {stem}")
    extra = set(sidecars) - pred_csv
    if extra:
        problems.append(f"saved models without a prediction file: {sorted(extra)[:3]}")

    # held-out discipline (names only)
    for d in (models, preds, results, bundle):
        for p in d.rglob("*"):
            if C.HELD_OUT_NAME.search(p.name):
                problems.append(f"file name carries the held-out marker: {rel(p)}")
    if sorted(p.name for p in bundle.iterdir() if p.name != ".DS_Store") != sorted(
            ["bundle_manifest.json", "catalogue_binary_class_train.csv", "catalogue_binary_class_validation.csv",
             "catalogue_presence_train.csv", "catalogue_presence_validation.csv", "membership.csv"]):
        problems.append("outputs/inputs_v3_2 does not hold exactly the five train / validation files and the manifest")

    fam = Counter((m.get("family"), m.get("comparator")) for m in sidecars.values())
    return {"receipt": receipt, "sidecars": sidecars, "model_files": model_files, "pred_files": pred_files, "versions": versions, "fam": fam,
            "manifest_sha256": C.sha256_file(models / "manifest.csv")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help="write FROZEN_round3.json (default: dry run)")
    a = ap.parse_args(argv)
    problems: list = []
    v = verify(problems)
    sidecars, model_files = v["sidecars"], v["model_files"]
    big = sorted(n for n, r in model_files.items() if r["bytes"] > BIG_BYTES)

    fit_parameters, linear_selected_c = {}, {}
    for stem, meta in sidecars.items():
        key = f"{meta['comparator']}@{meta['task']}"
        params = {k: x for k, x in (meta.get("parameters") or {}).items() if k not in ("random_state", "n_jobs")}   # seed and threads vary by file
        rec = {k: meta.get(k) for k in ("family", "setting", "preprocessing", "device") if meta.get(k) is not None}
        if params:
            rec["parameters_without_seed_and_threads"] = params
        prev = fit_parameters.setdefault(key, rec)
        if prev != rec:
            problems.append(f"fit parameters of {key} differ between files ({stem})")
        if meta.get("selected_C") is not None:
            linear_selected_c[stem] = meta["selected_C"]

    scripts = hash_tree(RUN / "scripts", "*.py")
    scripts_all = {**{f"scripts/{k}": r["sha256"] for k, r in scripts.items()},
                   **{f"tests/{k}": r["sha256"] for k, r in hash_tree(RUN / "tests", "*.py").items()},
                   **{f"tests_gpu/{k}": r["sha256"] for k, r in hash_tree(RUN / "tests_gpu", "*.py").items()},
                   "freeze_round3.py": C.sha256_file(Path(__file__).resolve())}
    docs = {"README.md": C.sha256_file(RUN / "README.md"), "outputs/PLAN.md": C.sha256_file(RUN / "outputs/PLAN.md"),
            "provenance.json": C.sha256_file(RUN / "provenance.json")}
    logs = {f"outputs/{n}": r["sha256"] for n, r in hash_tree(RUN / "outputs", "*.log").items()}
    inputs = {f"outputs/inputs_v3_2/{n}": r["sha256"] for n, r in hash_tree(C.inputs_dir(VERSION)).items()}
    try:
        head = subprocess.run(["git", "-C", str(C.ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:           # noqa: BLE001
        head = "unknown"

    rec = {
        "schema": 1,
        "round": 3,
        "name": "round3_post_antigravity / catalogue",
        "run": RUN_REL,
        "created": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "label_version": VERSION,
        "label_receipt": v["receipt"],
        "partitions_used": ["train", "validation"],
        "test_partition": {"approved": False, "opened": False, "scored": False, "copied_to_any_machine": False},
        "statement": ("Frozen before any test scoring; test not approved. Every model of the validation-only round-3 catalogue run "
                      "(label version v3.2, plan outputs/PLAN.md) was fitted on train clumps, scored on validation clumps and saved before this file "
                      "was written. No held-out file was read, copied or scored. A later change of any listed file is a bug."),
        "protocol": "Models/ROUNDS.md section 5 (save, then freeze, then commit, all before any held-out file is copied to a scoring machine)",
        "git_head_at_freeze": head,
        "working_tree_note": "the repository had uncommitted files at freeze time; the hashes below, not the commit, identify the content",
        "environments": {
            "mac_forests_and_linear": [json.loads(k) for k in v["versions"] if json.loads(k).get("lightgbm") is None],
            "pt10_lightgbm": [json.loads(k) for k in v["versions"] if json.loads(k).get("lightgbm") is not None],
            "pt10_runtime": PT10_RUNTIME,
        },
        "code_sha256": scripts_all,
        "frozen_upstream_sha256": C.FROZEN_SHA256,
        "config_and_docs_sha256": docs,
        "fit_parameters": fit_parameters,
        "linear_selected_C_by_model": linear_selected_c,
        "inputs_sha256": inputs,
        "saved_models": {
            "directory": MODELS_REL,
            "manifest_csv_sha256": v["manifest_sha256"],
            "n_files": len(model_files),
            "n_models": len(sidecars),
            "n_models_by_comparator": {f"{c}": n for (f, c), n in sorted(v["fam"].items(), key=lambda kv: str(kv[0]))},
            "total_bytes": sum(r["bytes"] for r in model_files.values()),
            "files_above_5_MiB": big,
            "files": model_files,
        },
        "predictions": {"directory": "outputs/preds_v3_2", "n_files": len(v["pred_files"]), "files": v["pred_files"]},
        "metrics": {"directory": "outputs/results_v3_2", "files": hash_tree(C.results_dir(VERSION))},
        "logs_sha256": logs,
    }
    kinds = Counter(Path(n).suffix for n in model_files)
    print(f"models {len(sidecars)}  files {len(model_files)} {dict(kinds)}  total {rec['saved_models']['total_bytes'] / 1e6:.1f} MB  above 5 MiB: {len(big)}")
    print(f"predictions {len(v['pred_files'])} files; metrics {len(rec['metrics']['files'])} files; scripts/tests {len(scripts_all)}; logs {len(logs)}")
    print("by comparator:", rec["saved_models"]["n_models_by_comparator"])
    if problems:
        print("PROBLEMS:", file=sys.stderr)
        for p in problems:
            print("  -", p, file=sys.stderr)
        return 1
    if not a.write:
        print("DRY RUN: nothing written; add --write to freeze")
        return 0
    if OUT.exists():
        print(f"refusing to overwrite {OUT}", file=sys.stderr)
        return 1
    C.write_json(OUT, rec)
    print("wrote", OUT, "sha256", C.sha256_file(OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())

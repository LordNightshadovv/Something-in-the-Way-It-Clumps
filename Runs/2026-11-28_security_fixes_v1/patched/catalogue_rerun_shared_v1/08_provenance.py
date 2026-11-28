#!/usr/bin/env python3
"""PATCHED COPY (remediation S4, 2026-11-28) of Runs/2026-11-27_catalogue_rerun_shared_v1/scripts/08_provenance.py.

Differences from the original (the original is SHA-256 recorded in that run's outputs/provenance.json and is NOT edited):
  * No hard-coded ``/private/tmp/claude-502/...`` scratch path.  The directory holding ``A_brightness.npy`` / ``B_brightness.npy``
    (the probe's Mac scratch export) is given with ``--probe-export-dir`` or ``PROBE_EXPORT_DIR``.  If it is not given or does not
    exist, the two brightness hashes and their pt10-equality checks are recorded with status ``"not_checked"`` and a reason; the
    script does not crash.
  * The ``ssh pt10`` hash comparison runs only with ``--check-pt10`` (host from ``--pt10-host``).  Without the flag, or when ssh
    fails / times out / returns nothing parseable, the pt10 section is recorded as ``"not_checked"`` with the reason (offline
    fallback) instead of raising; ``all_pt10_equal_checks_true`` is then ``null``, never ``true``.  When pt10 IS reached and any
    comparison is false, the script still stops with an error as the original did.
  * Writes ONLY to ``--out-file`` (default: Runs/2026-11-28_security_fixes_v1/outputs/08_provenance/provenance_patched.json),
    never over the original run's provenance.json; refuses an existing file and any path inside the original run directory.
  * The Mac code hashes (``code_sha256_mac``) are those of the ORIGINAL run's scripts directory (the code the run claims), not of
    this patched directory.  ``cr_common`` is imported unmodified from there.  The module-level code was wrapped in functions.

Original docstring:
Stage 8 (Mac; one ssh call to pt10 for hashes): provenance.json with input, code and output hashes and the environments.
Written after README.md (its hash is listed); it does not list itself.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Optional

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
ORIGINAL_SCRIPTS = ROOT / "Runs" / "2026-11-27_catalogue_rerun_shared_v1" / "scripts"
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(ORIGINAL_SCRIPTS))               # cr_common, unmodified

import numpy as np
import pandas as pd
import sklearn

import cr_common as C                                      # noqa: E402

DEFAULT_OUT_FILE = HERE.parents[1] / "outputs" / "08_provenance" / "provenance_patched.json"
PT10_REMOTE_CMD = ("cd ~/astro-catrerun-20261127 && sha256sum scripts/*.py frozen/model.py inputs/*.csv inputs/*.json "
                   "inputs/probe/*.npy inputs/probe/*.csv inputs/probe/export_meta/* inputs/probe/features/*.npy; "
                   "uname -srm; python3 --version 2>&1 | head -1")
BRIGHTNESS = ("A_brightness.npy", "B_brightness.npy")


def not_checked(reason: str, **extra) -> dict:
    return {"status": "not_checked", "reason": reason, **extra}


def probe_export_hashes(export_dir: Optional[Path]) -> dict:
    """{"status": "checked", "hashes": {name: sha256}} if the scratch export directory exists with both files, else not_checked."""
    if export_dir is None:
        return not_checked("no --probe-export-dir / PROBE_EXPORT_DIR given")
    export_dir = Path(export_dir)
    missing = [n for n in BRIGHTNESS if not (export_dir / n).is_file()]
    if missing:
        return not_checked(f"{export_dir} lacks {', '.join(missing)} (scratch export removed or never copied)")
    return {"status": "checked", "directory": str(export_dir), "hashes": {n: C.sha256_file(export_dir / n) for n in BRIGHTNESS}}


def pt10_hashes(enabled: bool, host: str = "pt10", timeout: int = 120,
                runner: Callable = subprocess.run) -> dict:
    """Run the remote sha256sum only if ``enabled``; any failure becomes ``not_checked`` (never an exception)."""
    if not enabled:
        return not_checked("pt10 check not requested (pass --check-pt10); offline mode")
    try:
        done = runner(["ssh", "-o", "BatchMode=yes", "-o", f"ConnectTimeout={min(timeout, 30)}", host, PT10_REMOTE_CMD],
                      capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as e:
        return not_checked(f"ssh failed: {type(e).__name__}: {e}")
    lines = (done.stdout or "").strip().splitlines()
    hashes = {}
    for ln in lines:
        m = re.match(r"^([0-9a-f]{64})\s+(\S.*)$", ln)
        if m:
            hashes[m.group(2)] = m.group(1)
    if getattr(done, "returncode", 1) != 0 and not hashes:
        return not_checked(f"ssh exit status {done.returncode}: {(done.stderr or '').strip()[:200]}")
    if not hashes:
        return not_checked("ssh returned no parseable sha256sum lines")
    return {"status": "checked", "hashes": hashes, "uname": lines[-2] if len(lines) >= 2 else None}


def build(args) -> dict:
    OUT = C.RUN / "outputs"                              # read only
    H = C.sha256_file
    prov = {"written": time.strftime("%Y-%m-%d %H:%M:%S %z"), "run": "Runs/2026-11-27_catalogue_rerun_shared_v1",
            "label": "PATCHED provenance writer (remediation S4); second catalogue result, post hoc; validation only; does not replace the 21 November frozen result",
            "session": "06e09333-8e5a-477a-97e5-57579d667411",
            "patched_by": "Runs/2026-11-28_security_fixes_v1/patched/catalogue_rerun_shared_v1/08_provenance.py"}

    # ---- inputs --------------------------------------------------------------------------------------------------------
    inp = {}
    frozen = {f"scripts/{n}.py": H(C.FROZEN_SCRIPTS / f"{n}.py") for n in ("data", "model", "run", "score_frozen", "sweep_cell_d")}
    inp["frozen_week9_scripts"] = frozen
    inp["frozen_snapshot_manifest_SHA256.json"] = H(C.SNAPSHOT / "SHA256.json")
    inp["frozen_sweep_receipts"] = {f"{d}/sweep.json": H(C.SNAPSHOT / d / "sweep.json") for d in ("cell_D_sweep_v1", "cell_D_presence_v1")}
    inp["frozen_validation_predictions_21_nov"] = {p.name: H(p) for p in sorted((C.FROZEN_RUN / "cell_D_frozen_test_v1").glob("*_validation.csv"))}
    inp["frozen_metrics_json (validation entries only were used)"] = H(C.FROZEN_RUN / "cell_D_frozen_test_v1" / "metrics.json")
    inp["frozen_requirements_txt"] = H(C.FROZEN_RUN / "requirements.txt")
    ih = json.loads((OUT / "verification" / "input_hashes.json").read_text())
    inp["catalogue_loader_inputs_sha256 (train and validation; verified by the frozen loader)"] = ih["catalogue"]
    inp["image_dataset_catalogue_inputs (ids, y; verified against the dataset's assembly_summary.json)"] = ih["image"]
    inp["image_dataset_X_files"] = {f"{s}/X_{p}_buffer_0arcmin.csv": H(C.IMG_RUN / "outputs" / "catalogue_inputs" / s / f"X_{p}_buffer_0arcmin.csv")
                                    for s in C.SAMPLES for p in C.PARTITIONS}
    inp["assembly_v2_files_read_directly (identity check; train and validation)"] = {
        f"{k}_{p}_buffer_0arcmin.csv": H(C.ASSEMBLY_V2 / f"{k}_{p}_buffer_0arcmin.csv") for k in ("X", "y", "ids") for p in C.PARTITIONS}
    inp["cutout_manifest_csv"] = H(C.IMG_RUN / "outputs" / "cutout_manifest.csv")
    inp["image_dataset_readme"] = H(C.IMG_RUN / "README.md")
    PR = C.PROBE_RUN / "outputs"
    inp["probe"] = {
        "plan_sha256": H(C.ROOT / "Policies" / "image_probe_plan_v1.md"),
        "probe_lib.py": H(C.PROBE_RUN / "scripts" / "probe_lib.py"),
        "selected_configs.csv": H(PR / "selected_configs.csv"),
        "export_meta": {p.name: H(p) for p in sorted((PR / "export_meta").glob("*"))},
        "val_predictions": {p.name: H(p) for p in sorted(PR.glob("val_predictions_*.csv"))},
        "features": {p.name: H(p) for p in sorted((PR / "features").glob("*.npy"))},
        "fits_used": {p.name: H(p) for p in sorted((PR / "fits").glob("*")) if re.search(r"(resnet18__field_target|convnext_tiny__field_target|brightness__brightness)__none", p.name)},
    }
    export = probe_export_hashes(args.probe_export_dir)
    inp["probe"]["brightness_npy (from the probe's Mac scratch export; equal to the SHA-256 in export_sha256_mac.txt of that run)"] = export
    prov["inputs"] = inp

    # ---- code ----------------------------------------------------------------------------------------------------------
    mac_code = {f"scripts/{p.name}": H(p) for p in sorted(args.original_scripts_dir.glob("*.py"))}
    prov["code_sha256_mac"] = mac_code
    prov["code_sha256_mac_note"] = f"SHA-256 of the ORIGINAL scripts in {args.original_scripts_dir.relative_to(C.ROOT)}"
    remote = pt10_hashes(args.check_pt10, host=args.pt10_host)
    prov["pt10_status"] = {k: v for k, v in remote.items() if k != "hashes"}
    pt10 = remote.get("hashes", {})
    prov["pt10_files_sha256"] = pt10 if remote["status"] == "checked" else not_checked(remote["reason"])
    prov["pt10_uname"] = remote.get("uname")

    checks, unchecked = {}, {}
    if remote["status"] == "checked":
        for name, h in mac_code.items():
            if name in pt10:
                checks[name] = pt10[name] == h
        checks["frozen/model.py equals the frozen model.py"] = pt10.get("frozen/model.py") == frozen["scripts/model.py"]
        checks["scripts/probe_lib.py (pt10) equals the probe's probe_lib.py"] = pt10.get("scripts/probe_lib.py") == H(C.PROBE_RUN / "scripts" / "probe_lib.py")
        for p in sorted((OUT / "pt10_inputs").glob("*")):
            checks[f"inputs/{p.name} (pt10) equals the Mac bundle"] = pt10.get(f"inputs/{p.name}") == H(p)
        for n, h in inp["probe"]["features"].items():
            checks[f"inputs/probe/features/{n} (pt10) equals the probe's feature file"] = pt10.get(f"inputs/probe/features/{n}") == h
        for n in ("A_index.csv", "A_labels.csv", "B_index.csv", "B_labels.csv"):
            checks[f"inputs/probe/export_meta/{n} (pt10) equals the probe's"] = pt10.get(f"inputs/probe/export_meta/{n}") == inp["probe"]["export_meta"][n]
        for n in BRIGHTNESS:
            key = f"inputs/probe/{n} (pt10) equals the probe's export"
            if export["status"] == "checked":
                checks[key] = pt10.get(f"inputs/probe/{n}") == export["hashes"][n]
            else:
                unchecked[key] = export["reason"]
    else:
        unchecked["all pt10 equality checks"] = remote["reason"]
    prov["pt10_equals_mac"] = checks
    prov["pt10_equality_checks_not_run"] = unchecked
    prov["all_pt10_equal_checks_true"] = (all(checks.values()) if checks else None)
    prov["all_pt10_equal_checks_true_note"] = ("null: no pt10 comparison was run" if not checks else
                                                "over the comparisons that ran; see pt10_equality_checks_not_run for the rest")
    bad = [k for k, v in checks.items() if not v]
    if bad:
        raise SystemExit(f"pt10 comparison failed for: {bad}")

    # ---- outputs -------------------------------------------------------------------------------------------------------
    outs = {}
    for p in sorted(C.RUN.rglob("*")):
        if p.is_file() and p.name != "provenance.json" and "__pycache__" not in p.parts and "scripts" not in p.parts:
            outs[str(p.relative_to(C.RUN))] = H(p)
    prov["outputs_sha256 (everything under the run directory except scripts/ and provenance.json)"] = outs

    # ---- environments --------------------------------------------------------------------------------------------------
    prov["environment_catalogue_pt10"] = json.loads((OUT / "env_catalogue.json").read_text())
    prov["environment_probe_refit_pt10"] = json.loads((OUT / "env_probe_refit.json").read_text())
    prov["environment_mac"] = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
                               "numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                               "scipy": __import__("scipy").__version__, "joblib": __import__("joblib").__version__,
                               "used_for": "patched provenance writer; hashing only; no model fitting"}
    timings = {}
    for f in sorted((OUT / "pt10_logs").glob("*.log")):
        txt = f.read_text()
        m = re.findall(r"all done in (\d+)s", txt)
        timings[f.name] = {"all_done_seconds": int(m[-1]) if m else None, "lines": len(txt.splitlines())}
    prov["pt10_log_timings"] = timings
    prov["bootstrap"] = json.loads((OUT / "aggregate_summary.json").read_text())["bootstrap"]
    prov["not_in_this_file"] = "its own hash"
    return prov


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe-export-dir", type=Path, default=(Path(os.environ["PROBE_EXPORT_DIR"]) if os.environ.get("PROBE_EXPORT_DIR") else None),
                    help="directory with A_brightness.npy and B_brightness.npy (env PROBE_EXPORT_DIR); absent -> recorded as not_checked")
    ap.add_argument("--check-pt10", action="store_true", help="compare hashes with pt10 over ssh (default: offline, recorded as not_checked)")
    ap.add_argument("--pt10-host", default="pt10")
    ap.add_argument("--original-scripts-dir", type=Path, default=ORIGINAL_SCRIPTS)
    ap.add_argument("--out-file", type=Path, default=DEFAULT_OUT_FILE)
    args = ap.parse_args(argv)
    if args.out_file.exists():
        raise SystemExit(f"refusing to overwrite {args.out_file}")
    if args.out_file.resolve().is_relative_to(C.RUN.resolve()):
        raise SystemExit("refusing to write inside the original run directory")
    prov = build(args)
    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    C.write_json(args.out_file, prov)
    outs = prov["outputs_sha256 (everything under the run directory except scripts/ and provenance.json)"]
    print("patched provenance written;", len(outs), "output files hashed; pt10 status:", prov["pt10_status"]["status"],
          "| pt10 equality checks run:", len(prov["pt10_equals_mac"]), "| all true:", prov["all_pt10_equal_checks_true"])


if __name__ == "__main__":
    main()

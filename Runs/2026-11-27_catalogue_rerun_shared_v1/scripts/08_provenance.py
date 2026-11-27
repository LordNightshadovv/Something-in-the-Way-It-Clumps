#!/usr/bin/env python3
"""Stage 8 (Mac; one ssh call to pt10 for hashes): provenance.json with input, code and output hashes and the environments.
Written after README.md (its hash is listed); it does not list itself."""
from __future__ import annotations

import json
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import pandas as pd
import sklearn

import cr_common as C

OUT = C.RUN / "outputs"
H = C.sha256_file


def rel(p):
    return str(Path(p).relative_to(C.ROOT))


prov = {"written": time.strftime("%Y-%m-%d %H:%M:%S %z"), "run": "Runs/2026-11-27_catalogue_rerun_shared_v1",
        "label": "second catalogue result, post hoc; validation only; does not replace the 21 November frozen result",
        "session": "06e09333-8e5a-477a-97e5-57579d667411"}

# ---- inputs ------------------------------------------------------------------------------------------------------------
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
scratch_probe = Path("/private/tmp/claude-502/-Users-vold-Documents-Learning-Learning-Center-Out-of-School-Academic-Research---Brainstormed-Topics-Astro-x-AI/06e09333-8e5a-477a-97e5-57579d667411/scratchpad/probe/export")
inp["probe"]["brightness_npy (from the probe's Mac scratch export; equal to the SHA-256 in export_sha256_mac.txt of that run)"] = {
    n: H(scratch_probe / n) for n in ("A_brightness.npy", "B_brightness.npy")}
prov["inputs"] = inp

# ---- code ------------------------------------------------------------------------------------------------------------
mac_code = {f"scripts/{p.name}": H(p) for p in sorted(HERE.glob("*.py"))}
prov["code_sha256_mac"] = mac_code
ssh = subprocess.run(["ssh", "-o", "BatchMode=yes", "pt10",
                      "cd ~/astro-catrerun-20261127 && sha256sum scripts/*.py frozen/model.py inputs/*.csv inputs/*.json "
                      "inputs/probe/*.npy inputs/probe/*.csv inputs/probe/export_meta/* inputs/probe/features/*.npy; "
                      "uname -srm; python3 --version 2>&1 | head -1"], capture_output=True, text=True)
lines = ssh.stdout.strip().splitlines()
pt10_hashes = {}
for ln in lines:
    m = re.match(r"^([0-9a-f]{64})\s+(\S.*)$", ln)
    if m:
        pt10_hashes[m.group(2)] = m.group(1)
prov["pt10_files_sha256"] = pt10_hashes
prov["pt10_uname"] = lines[-2] if len(lines) >= 2 else None
checks = {}
for name, h in mac_code.items():
    if name in pt10_hashes:
        checks[name] = pt10_hashes[name] == h
checks["frozen/model.py equals the frozen model.py"] = pt10_hashes.get("frozen/model.py") == frozen["scripts/model.py"]
checks["scripts/probe_lib.py (pt10) equals the probe's probe_lib.py"] = pt10_hashes.get("scripts/probe_lib.py") == H(C.PROBE_RUN / "scripts" / "probe_lib.py")
for p in sorted((OUT / "pt10_inputs").glob("*")):
    checks[f"inputs/{p.name} (pt10) equals the Mac bundle"] = pt10_hashes.get(f"inputs/{p.name}") == H(p)
for n, h in inp["probe"]["features"].items():
    checks[f"inputs/probe/features/{n} (pt10) equals the probe's feature file"] = pt10_hashes.get(f"inputs/probe/features/{n}") == h
for n in ("A_index.csv", "A_labels.csv", "B_index.csv", "B_labels.csv"):
    checks[f"inputs/probe/export_meta/{n} (pt10) equals the probe's"] = pt10_hashes.get(f"inputs/probe/export_meta/{n}") == inp["probe"]["export_meta"][n]
for n in ("A_brightness.npy", "B_brightness.npy"):
    checks[f"inputs/probe/{n} (pt10) equals the probe's export"] = pt10_hashes.get(f"inputs/probe/{n}") == H(scratch_probe / n)
prov["pt10_equals_mac"] = checks
prov["all_pt10_equal_checks_true"] = all(checks.values())
assert all(checks.values()), [k for k, v in checks.items() if not v]

# ---- outputs ---------------------------------------------------------------------------------------------------------
outs = {}
for p in sorted(C.RUN.rglob("*")):
    if p.is_file() and p.name != "provenance.json" and "__pycache__" not in p.parts and "scripts" not in p.parts:
        outs[str(p.relative_to(C.RUN))] = H(p)
prov["outputs_sha256 (everything under the run directory except scripts/ and provenance.json)"] = outs

# ---- environments ----------------------------------------------------------------------------------------------------
prov["environment_catalogue_pt10"] = json.loads((OUT / "env_catalogue.json").read_text())
prov["environment_probe_refit_pt10"] = json.loads((OUT / "env_probe_refit.json").read_text())
prov["environment_mac"] = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
                           "numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                           "scipy": __import__("scipy").__version__, "joblib": __import__("joblib").__version__,
                           "used_for": "stages 1, 4 to 8 (shared sets, checks, aggregation, bootstrap, README, provenance); no model fitting",
                           "cpu_discipline": "every Mac process ran under nice -n 10 with OMP/OPENBLAS threads 1 or 2; the longest "
                                             "Mac steps were the 1.4 GB rsync of the probe features (about 8% CPU, 104 s) and the aggregation "
                                             "(3 s wall, 187% of one core of the machine's cores)"}
timings = {}
for f in sorted((OUT / "pt10_logs").glob("*.log")):
    txt = f.read_text()
    m = re.findall(r"all done in (\d+)s", txt)
    timings[f.name] = {"all_done_seconds": int(m[-1]) if m else None, "lines": len(txt.splitlines())}
prov["pt10_log_timings"] = timings
prov["bootstrap"] = json.loads((OUT / "aggregate_summary.json").read_text())["bootstrap"]
prov["not_in_this_file"] = "its own hash"
C.write_json(OUT / "provenance.json", prov)
print("provenance.json written;", len(outs), "output files hashed; pt10 equality checks:", len(checks), "all true:", prov["all_pt10_equal_checks_true"])

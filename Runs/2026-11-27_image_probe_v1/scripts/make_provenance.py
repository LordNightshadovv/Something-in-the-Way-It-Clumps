#!/usr/bin/env python3
"""Write outputs/provenance.json: hashes of the plan, inputs, code (Mac and pt10 copies), weights, features, fits,
outputs; versions; timings; GPU memory.  Mac side; calls ssh pt10 only to hash the pt10 copy of the scripts."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import sklearn

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
ROOT = RUN.parents[1]
OUT = RUN / "outputs"
DATA_RUN = ROOT / "Runs/2026-11-27_image_cutouts_v2"
PLAN = ROOT / "Policies/image_probe_plan_v1.md"
PLAN_SHA = "f042da4caec6eec7b37367512873c7710fff689f9ae6411f2a16c5ce348f6259"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    plan_hash = sha(PLAN)
    assert plan_hash == PLAN_SHA, plan_hash
    prov = {"written": time.strftime("%Y-%m-%d %H:%M:%S %z"), "plan": {"path": "Policies/image_probe_plan_v1.md", "sha256": plan_hash,
                                                                      "equals_expected": plan_hash == PLAN_SHA}}
    prov["freeze_record_sha256"] = sha(ROOT / "Policies/image_cutout_policy_v1_2_freeze.md")
    prov["dataset_inputs"] = {
        "dataset_readme_sha256": sha(DATA_RUN / "README.md"),
        "loader_model_input_v2_sha256": sha(DATA_RUN / "scripts/model_input_v2.py"),
        "normalization_constants_json_sha256": sha(DATA_RUN / "outputs/normalization_constants.json"),
        "arrays_index_csv_sha256": sha(DATA_RUN / "outputs/arrays/index.csv"),
        "arrays_raw_bands_sha256": "not hashed (1.1 GB array; read by row for train/validation clumps only; see dataset provenance)",
        "ids_and_y_files_read": [f"catalogue_inputs/{s}/{k}_{p}_buffer_0arcmin.csv" for s in ("A", "B") for k in ("ids", "y") for p in ("train", "validation")],
        "test_files_read": "none (only arrays/index.csv: clump_id, section, pmw_glon_deg of all clumps, to prove the export holds no test clump)",
    }
    exp = json.loads((OUT / "export_meta/export_manifest.json").read_text())
    prov["export"] = {"manifest": exp, "mac_vs_pt10_checksums": "see export_sha256_mac.txt and export_sha256_pt10.txt (all 16 files equal)"}
    mac = dict(l.split()[::-1] for l in (OUT / "export_sha256_mac.txt").read_text().splitlines())
    pt = dict(l.split()[::-1] for l in (OUT / "export_sha256_pt10.txt").read_text().splitlines())
    prov["export"]["n_files_compared"] = len(mac)
    prov["export"]["all_equal"] = mac == pt
    prov["weights"] = json.loads((OUT / "weights_hashes.json").read_text())
    scripts = sorted((RUN / "scripts").glob("*.py")) + sorted((RUN / "tests").glob("*.py"))
    code = {f"{p.parent.name}/{p.name}": sha(p) for p in scripts}
    prov["code_sha256_mac"] = code
    try:
        r = subprocess.check_output("ssh -o BatchMode=yes pt10 'cd ~/astro-probe-20261127 && sha256sum scripts/*.py tests/*.py'", shell=True, text=True, timeout=60)
        remote = {l.split()[1]: l.split()[0] for l in r.splitlines()}
        prov["code_sha256_pt10"] = remote
        prov["pt10_code_equals_mac_code"] = {k: (remote.get(k) == v) for k, v in code.items() if k in remote}
        prov["pt10_files_not_on_mac"] = sorted(set(remote) - set(code))
        prov["mac_files_not_on_pt10"] = sorted(set(code) - set(remote))
    except Exception as e:
        prov["code_sha256_pt10"] = f"unavailable: {e}"
    prov["features"] = {p.name: {"sha256": sha(p), "bytes": p.stat().st_size} for p in sorted((OUT / "features").glob("*.npy"))}
    prov["fits"] = {"n_json": len(list((OUT / "fits").glob("*.json"))), "n_npz": len(list((OUT / "fits").glob("*.npz"))),
                    "sha256_of_sorted_per_file_hashes": hashlib.sha256("".join(sha(p) for p in sorted((OUT / "fits").glob("*"))).encode()).hexdigest()}
    for name in ("grid_results.csv", "results_validation.csv", "selected_configs.csv", "results_tables.md", "aggregate_summary.json",
                 "determinism_gpu.json", "extraction_summary.json", "environment.json", "tests_mac.log", "tests_pt10.log"):
        p = OUT / name
        if p.exists():
            prov.setdefault("outputs_sha256", {})[name] = sha(p)
    nat = OUT / "native_reading"
    prov["native_reading_supplementary"] = {
        "n_json": len(list((nat / "fits").glob("*.json"))), "n_npz": len(list((nat / "fits").glob("*.npz"))),
        "sha256": {n: sha(nat / n) for n in ("grid_results.csv", "results_validation.csv", "selected_configs.csv", "results_tables.md", "aggregate_summary.json") if (nat / n).exists()}}
    prov["logs_sha256"] = {p.name: sha(p) for p in sorted((OUT / "logs").glob("*"))}
    prov["extraction"] = json.loads((OUT / "extraction_summary.json").read_text())
    prov["determinism_gpu"] = json.loads((OUT / "determinism_gpu.json").read_text())
    prov["environment_pt10"] = json.loads((OUT / "environment.json").read_text())
    prov["environment_mac"] = {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                               "platform": platform.platform(), "used_for": "export build, tests, aggregation (bootstrap, tables); no GPU work"}
    # timings
    g = pd.read_csv(OUT / "grid_results.csv")
    prov["timings"] = {
        "fit_seconds_sum_over_all_fits": float(g.fit_seconds.sum()), "n_fits": int(len(g)),
        "extraction_seconds_per_sample_network": {k: {"wall": v["seconds_wall_this_run"], "compute": v["seconds_compute_all_shards_recorded"]}
                                                   for k, v in prov["extraction"].items() if not k.startswith("_")},
    }
    prov["not_in_this_file"] = "this file is written before README.md and does not list it"
    (OUT / "provenance.json").write_text(json.dumps(prov, indent=2))
    print("provenance written; export all_equal:", prov["export"]["all_equal"], "; pt10 code equal:",
          all(prov.get("pt10_code_equals_mac_code", {}).values()))


if __name__ == "__main__":
    main()

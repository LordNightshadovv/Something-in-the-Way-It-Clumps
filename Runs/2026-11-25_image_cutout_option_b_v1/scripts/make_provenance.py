#!/usr/bin/env python3
"""Write ``outputs/provenance.json``: SHA-256 of the specs, every script and test (this run and the pilot
scripts it imports), every input table that was read, every output, and the source maps used to extract
pixels (full SHA-256 of image and coverage files; path, size and mtime for all 130 indexed maps).
Also records the environment, the read-only git state, the tile-cache signatures and the labels policy."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import astropy
import matplotlib
import numpy as np
import pandas as pd
import scipy

import option_b_lib as O

L = O.L


def rel(p: Path) -> str:
    p = Path(p)
    for base in (O.RUN, O.ROOT):
        try:
            return str(p.relative_to(base))
        except ValueError:
            continue
    return str(p)


def fh(p: Path) -> dict:
    p = Path(p)
    return {"sha256": L.sha256_file(p), "bytes": p.stat().st_size}


def git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=str(O.ROOT), capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as exc:  # pragma: no cover
        return f"unavailable: {exc}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=O.RUN / "outputs")
    ap.add_argument("--cache-dir", type=Path, required=True)
    args = ap.parse_args()
    out = args.out_dir
    t0 = time.time()
    index = L.load_v1().make_tile_index()
    man = pd.read_csv(out / "affected_manifest.csv")
    used = sorted({man[f"map_{b}"].iloc[i] for b in O.BANDS for i in range(len(man))} - {"NONE"})
    tiles = {t.image_path.name: t for b in O.BANDS for t in index[b]}
    pacs = json.loads(L.load_v1().PACS_MANIFEST.read_text())["files"]
    spire = json.loads(L.load_v1().SPIRE_MANIFEST.read_text())["files"]
    recorded = {e["path"]: e["sha256"] for e in pacs + spire}
    used_maps = []
    for name in used:
        t = tiles[name]
        img, cov = fh(t.image_path), fh(t.coverage_path)
        key = "/".join(t.coverage_path.parts[-2:])
        used_maps.append({"band": t.band, "nominal_longitude": t.longitude,
                          "image": {"path": rel(t.image_path), **img},
                          "coverage_gz": {"path": rel(t.coverage_path), **cov,
                                          "sha256_recorded_in_download_manifest": recorded.get(key),
                                          "matches_recorded": recorded.get(key) == cov["sha256"]}})
    all_maps, sigs = [], []
    for b in O.BANDS:
        for t in index[b]:
            si, sc = t.image_path.stat(), t.coverage_path.stat()
            all_maps.append({"band": b, "nominal_longitude": t.longitude, "image": rel(t.image_path),
                             "image_bytes": si.st_size, "image_mtime_ns": si.st_mtime_ns,
                             "coverage": rel(t.coverage_path), "coverage_bytes": sc.st_size,
                             "coverage_mtime_ns": sc.st_mtime_ns})
            sigs.append(L._signature(t))
    v2 = L.V2_OUT
    inputs = {
        "policy_v1": {"path": rel(O.POLICY_V1), **fh(O.POLICY_V1)},
        "policy_v1_1": {"path": rel(O.POLICY_V1_1), **fh(O.POLICY_V1_1)},
        "parent_table": {"path": rel(L.PARENT_CSV), **fh(L.PARENT_CSV)},
        "pilot_coverage_table": {"path": rel(O.PILOT_COVERAGE_CSV), **fh(O.PILOT_COVERAGE_CSV)},
        "pilot_manifest": {"path": rel(O.PILOT_MANIFEST), **fh(O.PILOT_MANIFEST)},
        "pilot_selection": {"path": rel(O.PILOT_SELECTION), **fh(O.PILOT_SELECTION)},
        "pilot_v1_max70_stats": {"path": rel(O.PILOT_OUT / "v1_cutout_stats.csv"), **fh(O.PILOT_OUT / "v1_cutout_stats.csv")},
        "pilot_v1_max250_stats": {"path": rel(O.PILOT_OUT / "v1_cutout_stats_250um.csv"),
                                  **fh(O.PILOT_OUT / "v1_cutout_stats_250um.csv")},
        "pilot_cutouts_compared_in_rebuild": "outputs/cutouts/clump_*.fits of the pilot (100 files; pilot provenance lists their hashes)",
        "v1_component_members": {"path": rel(O.COMPONENTS_CSV), **fh(O.COMPONENTS_CSV)},
        "v1_footprint_manifest": {"path": rel(L.V1_MANIFEST), **fh(L.V1_MANIFEST)},
        "v1_master_catalogue": {"path": rel(O.MASTER_CSV), **fh(O.MASTER_CSV),
                                "note": "read in two passes; rows with pmw_glon >= 47 skipped by the parser; only cell_D label columns "
                                        "of l < 47 rows used"},
        "elia_catalogue": {"path": rel(O.ELIA_CSV), **fh(O.ELIA_CSV),
                           "note": "read whole, rows restricted to l < 47 parent ids immediately; no test flux enters a statistic"},
        "ids_files_read": {f"ids_{s}_buffer_0arcmin.csv": fh(v2 / f"ids_{s}_buffer_0arcmin.csv")
                           for s in ("train", "validation", "test")},
        "label_files_read_train_validation_only": {f"y_{s}_buffer_0arcmin.csv": fh(v2 / f"y_{s}_buffer_0arcmin.csv")
                                                   for s in ("train", "validation")},
        "label_files_never_opened": ["y_test_buffer_0arcmin.csv", "y_test_buffer_1arcmin.csv", "y_test_buffer_5arcmin.csv"],
        "v1_build_cutouts_script": {"path": rel(L.V1_SCRIPT), **fh(L.V1_SCRIPT)},
        "v1_build_splits_script": {"path": rel(L.V1_RUN / "scripts/build_splits.py"), **fh(L.V1_RUN / "scripts/build_splits.py")},
        "pacs_download_manifest": {"path": rel(L.load_v1().PACS_MANIFEST), **fh(L.load_v1().PACS_MANIFEST)},
        "spire_download_manifest": {"path": rel(L.load_v1().SPIRE_MANIFEST), **fh(L.load_v1().SPIRE_MANIFEST)},
    }
    pilot_code = {rel(p): L.sha256_file(p) for p in sorted((O.PILOT_RUN / "scripts").glob("*.py"))}
    code = {rel(p): L.sha256_file(p) for p in sorted(list((O.RUN / "scripts").glob("*.py")) + list((O.RUN / "tests").glob("*.py")))}
    outputs = {}
    for f in sorted(out.iterdir()):
        if f.is_file() and f.name != "provenance.json":
            outputs[f.name] = fh(f)
    outputs["cutouts/*.fits"] = {p.name: L.sha256_file(p) for p in sorted((out / "cutouts").glob("clump_*.fits"))}
    outputs["sheets/*"] = {p.name: L.sha256_file(p) for p in sorted((out / "sheets").glob("*")) if p.is_file()}
    status = git("status", "--porcelain", "--", rel(O.RUN))
    prov = {
        "made": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "environment": {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "astropy": astropy.__version__, "pandas": pd.__version__,
                        "matplotlib": matplotlib.__version__},
        "git": {"HEAD": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                "note": "read-only queries; the run directory is untracked/uncommitted work in a dirty tree; hashes below are "
                        "the record, not the commit",
                "run_dir_status_lines": len(status.splitlines())},
        "inputs": inputs,
        "code_this_run": code,
        "code_pilot_imported": pilot_code,
        "source_maps_used_for_pixel_extraction": used_maps,
        "all_indexed_maps": all_maps,
        "tile_validity_cache": {"n_files": len(sigs), "sha256_of_sorted_signatures": hashlib.sha256("\n".join(sorted(sigs)).encode()).hexdigest(),
                                "location_note": "outside the run directory (scratch); verified by run_checks.py"},
        "outputs": outputs,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    O.atomic_write_text(out / "provenance.json", json.dumps(prov, indent=2, default=O.json_default) + "\n")
    print(f"provenance written: {len(used_maps)} source maps hashed in full, {len(code)} code files, {len(outputs)} output entries")


if __name__ == "__main__":
    main()

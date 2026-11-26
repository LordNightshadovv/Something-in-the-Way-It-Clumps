#!/usr/bin/env python3
"""Write ``outputs/provenance.json``: SHA-256 of the spec, every script and test, the parent
table, the v1 manifest and builder, the id/label files that were read, the pilot outputs, and
the source maps the pilot used (full SHA-256 of image and coverage files); path + size + mtime
for all 130 indexed maps."""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import astropy
import numpy as np
import pandas as pd
import scipy

import cutout_lib as L


def rel(p: Path) -> str:
    p = Path(p)
    for base in (L.RUN, L.ROOT):
        try:
            return str(p.relative_to(base))
        except ValueError:
            continue
    return str(p)


def fh(p: Path) -> dict:
    p = Path(p)
    st = p.stat()
    return {"sha256": L.sha256_file(p), "bytes": st.st_size}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=L.RUN / "outputs")
    ap.add_argument("--cache-dir", type=Path, default=L.RUN / "cache")
    args = ap.parse_args()
    out = args.out_dir
    man = pd.read_csv(out / "pilot_manifest.csv")
    index = L.load_v1().make_tile_index()
    tiles = {t.image_path.name: t for b in L.BANDS for t in index[b]}
    used_names = sorted({man[f"src_file_{b}"].iloc[i] for b in L.BANDS for i in range(len(man))} - {"NONE"})
    pacs = json.loads(L.load_v1().PACS_MANIFEST.read_text())["files"]
    spire = json.loads(L.load_v1().SPIRE_MANIFEST.read_text())["files"]
    recorded = {}
    for e in pacs + spire:
        recorded[e["path"]] = e["sha256"]
    used = []
    for name in used_names:
        t = tiles[name]
        img, cov = fh(t.image_path), fh(t.coverage_path)
        key = "/".join(t.coverage_path.parts[-2:])
        used.append({"band": t.band, "nominal_longitude": t.longitude,
                     "image": {"path": rel(t.image_path), **img, "mtime_ns": t.image_path.stat().st_mtime_ns},
                     "coverage_gz": {"path": rel(t.coverage_path), **cov, "mtime_ns": t.coverage_path.stat().st_mtime_ns,
                                     "sha256_recorded_in_download_manifest": recorded.get(key),
                                     "matches_recorded": recorded.get(key) == cov["sha256"]}})
    all_maps = []
    meta_summary = {"n_tiles": 0, "ds9_image_equals_gz_image_true": 0, "n_valid_total": 0, "n_pixels_total": 0,
                    "n_image_nan_total": 0, "n_cov_zero_total": 0, "n_cov_pos_image_nan_total": 0,
                    "n_cov_zero_image_finite_total": 0}
    for b in L.BANDS:
        for t in index[b]:
            si, sc = t.image_path.stat(), t.coverage_path.stat()
            _, meta = L.load_valid_mask(t, args.cache_dir)
            meta_summary["n_tiles"] += 1
            meta_summary["ds9_image_equals_gz_image_true"] += int(meta["ds9_image_equals_gz_image"])
            for k_out, k in (("n_valid_total", "n_valid"), ("n_pixels_total", "n_pixels"),
                             ("n_image_nan_total", "n_image_nan"), ("n_cov_zero_total", "n_cov_zero"),
                             ("n_cov_pos_image_nan_total", "n_cov_pos_image_nan"),
                             ("n_cov_zero_image_finite_total", "n_cov_zero_image_finite")):
                meta_summary[k_out] += int(meta[k])
            all_maps.append({"band": b, "nominal_longitude": t.longitude, "image": rel(t.image_path),
                             "image_bytes": si.st_size, "image_mtime_ns": si.st_mtime_ns,
                             "coverage": rel(t.coverage_path), "coverage_bytes": sc.st_size,
                             "coverage_mtime_ns": sc.st_mtime_ns})
    v2 = L.V2_OUT
    inputs = {
        "spec": {"path": rel(L.SPEC_PATH), **fh(L.SPEC_PATH)},
        "parent_table": {"path": rel(L.PARENT_CSV), **fh(L.PARENT_CSV)},
        "v1_footprint_manifest": {"path": rel(L.V1_MANIFEST), **fh(L.V1_MANIFEST)},
        "v1_build_cutouts_script": {"path": rel(L.V1_SCRIPT), **fh(L.V1_SCRIPT)},
        "v1_build_splits_script": {"path": rel(L.V1_RUN / "scripts/build_splits.py"),
                                   **fh(L.V1_RUN / "scripts/build_splits.py")},
        "pacs_download_manifest": {"path": rel(L.load_v1().PACS_MANIFEST), **fh(L.load_v1().PACS_MANIFEST)},
        "spire_download_manifest": {"path": rel(L.load_v1().SPIRE_MANIFEST), **fh(L.load_v1().SPIRE_MANIFEST)},
        "ids_files_read": {f"ids_{s}_buffer_0arcmin.csv": fh(v2 / f"ids_{s}_buffer_0arcmin.csv")
                           for s in ("train", "validation", "test")},
        "label_files_read_train_validation_only": {f"y_{s}_buffer_0arcmin.csv": fh(v2 / f"y_{s}_buffer_0arcmin.csv")
                                                   for s in ("train", "validation")},
        "label_files_never_opened": ["y_test_buffer_0arcmin.csv", "y_test_buffer_1arcmin.csv",
                                     "y_test_buffer_5arcmin.csv"],
        "v1_cutouts_read": "outputs/cutouts/clump_*.fits for the 14,146 parents with pmw_glon < 47, extension B70 only "
                           "(maximum), by select_pilot.py; no v1 cutout with pmw_glon >= 47 was opened",
    }
    outputs = {}
    for f in sorted(out.iterdir()):
        if f.is_file() and f.name != "provenance.json":
            outputs[f.name] = fh(f)
    outputs["cutouts/*.fits"] = {p.name: L.sha256_file(p) for p in sorted((out / "cutouts").glob("clump_*.fits"))}
    outputs["sheets/*"] = {p.name: L.sha256_file(p) for p in sorted((out / "sheets").glob("*")) if p.is_file()}
    code = {rel(p): L.sha256_file(p) for p in sorted(list((L.RUN / "scripts").glob("*.py")) +
                                                     list((L.RUN / "tests").glob("*.py")))}
    # ---- build record: when were the cutouts written vs. the last library edit, and the verification results ----
    import datetime as _dt
    import re as _re

    def _t(path):
        return _dt.datetime.fromtimestamp(Path(path).stat().st_mtime).astimezone().isoformat(timespec="seconds")

    first_cut = min((out / "cutouts").glob("clump_*.fits"), key=lambda q: q.stat().st_mtime)
    last_cut = max((out / "cutouts").glob("clump_*.fits"), key=lambda q: q.stat().st_mtime)
    record = {
        "cutouts_first_written": _t(first_cut), "cutouts_last_written": _t(last_cut),
        "pilot_manifest_written": _t(out / "pilot_manifest.csv"),
        "cutout_lib_py_last_modified": _t(L.RUN / "scripts/cutout_lib.py"),
        "cutout_lib_modified_after_cutouts_built": (L.RUN / "scripts/cutout_lib.py").stat().st_mtime
        > last_cut.stat().st_mtime,
        "last_cutout_lib_edit": "added Path(cache_dir).mkdir(parents=True, exist_ok=True) in load_valid_mask before an "
                                "on-demand tile-mask computation (the cached-mask path used by the build is unchanged); "
                                "earlier edits (shortened FITS comments, NOSTITCH keyword) preceded the build",
        "verification_rebuild_with_current_scripts": "see rebuild_comparison (outputs/rebuild_comparison.json): all 100 "
                                                      "clumps rebuilt into a scratch directory with the current scripts",
    }
    rc = out / "rebuild_comparison.json"
    if rc.exists():
        r = json.loads(rc.read_text())
        record["rebuild_comparison"] = {
            "all_identical": r["all_identical"], "n_hdus_compared": r["n_hdus_compared"],
            "arrays_byte_identical": r["arrays_byte_identical"], "arrays_nan_aware_equal": r["arrays_nan_aware_equal"],
            "header_cards_compared": r["header_cards_compared"], "header_differences": len(r["header_differences"]),
            "array_differences": len(r["array_differences"]),
            "pilot_manifest_identical": r["pilot_manifest"]["identical"],
            "pilot_manifest_cells_compared": r["pilot_manifest"]["n_cells_compared"],
            "partial_band_diagnostics_identical": r["partial_band_diagnostics"]["identical"],
            "sha256_of_comparison_file": L.sha256_file(rc)}
    tl = out / "tests.log"
    if tl.exists():
        txt = tl.read_text()
        mm = _re.search(r"=+ (.*?) in [0-9.]+s", txt.strip().splitlines()[-1])
        record["tests_log"] = {"path": "outputs/tests.log", "sha256": L.sha256_file(tl),
                               "summary_line": txt.strip().splitlines()[-1].strip("= ").strip(),
                               "passed": int(sum(1 for ln in txt.splitlines() if " PASSED" in ln)),
                               "failed": int(sum(1 for ln in txt.splitlines() if " FAILED" in ln)),
                               "skipped": int(sum(1 for ln in txt.splitlines() if " SKIPPED" in ln))}
    record["other_reruns_recorded_by_author"] = {
        "select_pilot_rerun_into_scratch": "pilot_selection.csv, v1_cutout_stats.csv, pilot_selection_summary.json byte-identical",
        "run_checks_rerun_into_scratch": "automatic_checks.json identical except elapsed_seconds",
        "coverage_all_rerun": "single_map_coverage_all.csv byte-identical on a second run (earlier today)"}
    if (L.RUN / "README.md").exists():
        code["README.md"] = L.sha256_file(L.RUN / "README.md")
    prov = {
        "run": "2026-11-25_image_cutout_pilot_v1", "date": "2026-11-25", "seed": L.SEED,
        "policy": {"path": rel(L.SPEC_PATH), "sha256": inputs["spec"]["sha256"],
                   "expected_sha256": "33848d38bd5053d0c08d079dacbad0ffa87180a1aca06ae2728c6e3f9772554e",
                   "matches_expected": inputs["spec"]["sha256"] == "33848d38bd5053d0c08d079dacbad0ffa87180a1aca06ae2728c6e3f9772554e"},
        "environment": {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
                        "pandas": pd.__version__, "astropy": astropy.__version__, "scipy": scipy.__version__},
        "code_sha256": code,
        "inputs": inputs,
        "outputs_sha256": outputs,
        "source_maps_used_by_pilot": used,
        "source_maps_all_indexed_path_size_mtime": all_maps,
        "build_record": record,
        "tile_validity_summary_all_130_maps": meta_summary,
        "tile_validity_definition": "valid = (coverage > 0) & isfinite(DS9-ready image); coverage read from the "
                                    "'coverage' extension of the gzipped source; cached per tile outside the run",
        "rebuild_commands": [
            "PYTHONDONTWRITEBYTECODE=1 python scripts/select_pilot.py",
            "PYTHONDONTWRITEBYTECODE=1 python scripts/build_pilot.py --cache-dir CACHE",
            "PYTHONDONTWRITEBYTECODE=1 python scripts/coverage_all.py --cache-dir CACHE",
            "PYTHONDONTWRITEBYTECODE=1 python scripts/run_checks.py --cache-dir CACHE",
            "PYTHONDONTWRITEBYTECODE=1 python scripts/analyze_pilot.py",
            "PYTHONDONTWRITEBYTECODE=1 python scripts/brightness_loss.py",
            "PYTHONDONTWRITEBYTECODE=1 python scripts/compare_rebuild.py --rebuild SCRATCH_OUT --out outputs/rebuild_comparison.json",
            "PYTHONDONTWRITEBYTECODE=1 python scripts/make_sheets.py --cache-dir CACHE",
            "PYTHONDONTWRITEBYTECODE=1 python -m pytest -p no:cacheprovider tests",
            "PYTHONDONTWRITEBYTECODE=1 python scripts/make_provenance.py --cache-dir CACHE"],
    }
    (out / "provenance.json").write_text(json.dumps(prov, indent=2, default=str) + "\n")
    print("used maps:", len(used), "all matches_recorded:", all(u["coverage_gz"]["matches_recorded"] for u in used))
    print("tile validity summary:", meta_summary)


if __name__ == "__main__":
    main()

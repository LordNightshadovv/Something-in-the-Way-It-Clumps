#!/usr/bin/env python3
"""Step 6d: write ``outputs/provenance.json`` (+ ``outputs/cutouts_sha256.csv``).

Records: sha256 of the three specification files (and whether v1 / v1.1 match the frozen hashes), every script and test of
this run and of the earlier code it imports, the inputs that were read (parent table, id lists, components, label sources
only through the assembly v1 / v2 recorded-hash checks), every output file (the 17,596 FITS individually in
``cutouts_sha256.csv``, with one aggregate digest here), the source maps (signature of all 130 indexed maps; full sha256 of
every map used for pixel extraction, compared with the download manifests), the tile-cache signatures, the environment, the
read-only git state, the worker count and the measured CPU use.  Runs single-process.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import astropy
import matplotlib
import numpy as np
import pandas as pd
import scipy

import cutouts_v2_lib as C

L, O = C.L, C.O
ROOT = C.ROOT


def rel(p: Path) -> str:
    p = Path(p)
    for base in (C.RUN, ROOT):
        try:
            return str(p.relative_to(base))
        except ValueError:
            continue
    return str(p)


def fh(p: Path) -> dict:
    return {"sha256": L.sha256_file(Path(p)), "bytes": Path(p).stat().st_size}


def git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as exc:  # pragma: no cover
        return f"unavailable: {exc}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=C.RUN / "outputs")
    ap.add_argument("--cache-dir", type=Path, required=True)
    args = ap.parse_args()
    out = args.out_dir
    t0 = time.time()
    shas = C.policy_hashes()
    index = L.load_v1().make_tile_index()
    man = pd.read_csv(out / "cutout_manifest.csv")
    used = sorted({m for b in C.BANDS for m in man[f"map_{b}"].unique()} - {"NONE"})
    tiles = {t.image_path.name: t for b in C.BANDS for t in index[b]}
    v1 = L.load_v1()
    recorded = {e["path"]: e["sha256"] for e in json.loads(v1.PACS_MANIFEST.read_text())["files"] +
                json.loads(v1.SPIRE_MANIFEST.read_text())["files"]}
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
    for b in C.BANDS:
        for t in index[b]:
            si, sc = t.image_path.stat(), t.coverage_path.stat()
            sig = L._signature(t)
            sigs.append(sig)
            all_maps.append({"band": b, "nominal_longitude": t.longitude, "image": rel(t.image_path), "image_bytes": si.st_size,
                             "image_mtime_ns": si.st_mtime_ns, "coverage": rel(t.coverage_path), "coverage_bytes": sc.st_size,
                             "coverage_mtime_ns": sc.st_mtime_ns, "signature": sig})
    # tile cache: every cache file's stored signature must equal the current signature of its source files
    cache_ok, cache_bad = 0, []
    for b in C.BANDS:
        for t in index[b]:
            f = L._mask_cache_file(args.cache_dir, t)
            try:
                with np.load(f) as z:
                    good = str(z["signature"]) == L._signature(t)
            except Exception:
                good = False
            cache_ok += int(good)
            if not good:
                cache_bad.append(t.image_path.name)
    # inputs
    v2out = ROOT / "Runs/2026-11-21_model_ready_assembly_v2/outputs"
    cat_summ = {S: json.loads((out / "catalogue_inputs" / S / "assembly_summary.json").read_text()) for S in C.SAMPLES
                if (out / "catalogue_inputs" / S / "assembly_summary.json").exists()}
    inputs = {
        "policy": {k: {"path": rel(p), **fh(p)} for k, p in C.POLICY_FILES.items()},
        "parent_table": {"path": rel(L.PARENT_CSV), **fh(L.PARENT_CSV)},
        "v1_footprint_manifest_not_used_for_split": "the November footprint manifest is not an input: support bounds are recomputed for 150 arcsec",
        "v1_component_members": {"path": "Runs/2026-11-15_spatial_datasets_v1/outputs/component_members.csv",
                                 **fh(ROOT / "Runs/2026-11-15_spatial_datasets_v1/outputs/component_members.csv")},
        "v1_master_include_flags_only": {"path": "Runs/2026-11-15_spatial_datasets_v1/outputs/master_spatial_catalogue.csv",
                                         **fh(ROOT / "Runs/2026-11-15_spatial_datasets_v1/outputs/master_spatial_catalogue.csv"),
                                         "note": "read with usecols: section, include flags, reasons, distance; no label column"},
        "option_b_rule_b_all": {"path": "Runs/2026-11-25_image_cutout_option_b_v1/outputs/rule_b_all.csv",
                                **fh(ROOT / "Runs/2026-11-25_image_cutout_option_b_v1/outputs/rule_b_all.csv")},
        "assembly_v2_ids_and_cutouts_pointer_files_for_reproduction": {
            f"{p}_{s}_buffer_{b}arcmin.csv": fh(v2out / f"{p}_{s}_buffer_{b}arcmin.csv")
            for p in ("ids", "cutouts") for s in C.PARTS for b in C.BUFFERS},
        "assembly_v2_summary": {"path": rel(v2out / "assembly_summary.json"), **fh(v2out / "assembly_summary.json")},
        "assembly_v1_verified_input_hashes_via_build_assembly_check": "see catalogue_inputs/<sample>/assembly_summary.json -> "
                                                                       "and Runs/2026-11-15_model_ready_assembly_v1/outputs/assembly_summary.json",
        "label_files_never_opened_by_this_run_for_analysis": [f"Runs/2026-11-21_model_ready_assembly_v2/outputs/y_test_buffer_{b}arcmin.csv"
                                                              for b in C.BUFFERS],
        "label_note": "train and validation y_ files of the NEW catalogue inputs were read (sheets, load_inputs); test y_ and diagnostics_ were "
                      "written by the assembly code path and never printed, read back into analysis or summarised",
    }
    earlier_code = {}
    for p in sorted(list(C.OB_SCRIPTS.glob("*.py")) + list(C.PILOT_SCRIPTS.glob("*.py")) +
                    [ROOT / "Runs/2026-11-15_spatial_datasets_v1/scripts/build_splits.py",
                     ROOT / "Runs/2026-11-15_spatial_datasets_v1/scripts/verify_exports.py",
                     ROOT / "Runs/2026-11-15_spatial_datasets_v1/scripts/build_cutouts.py",
                     ROOT / "Runs/2026-11-15_model_ready_assembly_v1/scripts/build_assembly.py",
                     ROOT / "Runs/2026-11-21_model_ready_assembly_v2/scripts/build_assembly_v2.py"]):
        earlier_code[rel(p)] = L.sha256_file(p)
    code = {rel(p): L.sha256_file(p) for p in sorted(list((C.RUN / "scripts").glob("*.py")) + list((C.RUN / "tests").glob("*.py")))}
    # outputs
    outputs = {}
    for f in sorted(out.rglob("*")):
        if not f.is_file() or f.name == "provenance.json" or f.parent.name == "cutouts" or f.suffix == ".tmp":
            continue
        outputs[str(f.relative_to(out))] = fh(f)
    cut = sorted((out / "cutouts").glob("clump_*.fits"))
    rows = [(p.name, L.sha256_file(p)) for p in cut]
    pd.DataFrame(rows, columns=["file", "sha256"]).to_csv(out / "cutouts_sha256.csv", index=False)
    agg = hashlib.sha256("\n".join(f"{n}:{h}" for n, h in rows).encode()).hexdigest()
    outputs["cutouts_sha256.csv"] = fh(out / "cutouts_sha256.csv")
    resource = {}
    rp = out / "progress" / "resource_cap.json"
    if rp.exists():
        resource = json.loads(rp.read_text())
    arrays_manifest = json.loads((out / "arrays" / "arrays_manifest.json").read_text())
    prov = {
        "made": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "policy_sha256": shas,
        "policy_v1_v1_1_match_frozen_hashes": True,
        "build_id_code_fingerprint": C.code_fingerprint(),
        "environment": {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "scipy": scipy.__version__,
                        "astropy": astropy.__version__, "pandas": pd.__version__, "matplotlib": matplotlib.__version__,
                        "python_executable": sys.executable, "PYTHONDONTWRITEBYTECODE": "1"},
        "git": {"HEAD": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                "note": "read-only queries; the run directory is untracked work in a dirty tree; the hashes below are the record"},
        "resource_cap": resource,
        "inputs": inputs,
        "code_this_run": code,
        "code_earlier_runs_imported_or_run": earlier_code,
        "source_maps": {"n_indexed_maps": len(all_maps), "n_used_for_extraction": len(used_maps),
                        "sha256_of_sorted_signatures": hashlib.sha256("\n".join(sorted(sigs)).encode()).hexdigest(),
                        "used_for_pixel_extraction": used_maps, "all_indexed_maps": all_maps},
        "tile_validity_cache": {"n_files": cache_ok + len(cache_bad), "signatures_equal_to_current_source_files": cache_ok,
                                "stale_or_missing": cache_bad,
                                "location_note": "outside the run directory (scratch); recomputed automatically when a signature differs"},
        "arrays": arrays_manifest["arrays"],
        "arrays_verification": arrays_manifest["verification"],
        "catalogue_inputs_output_sha256": {S: v["output_sha256"] for S, v in cat_summ.items()},
        "cutouts": {"n_files": len(cut), "aggregate_sha256_of_name_hash_lines": agg, "per_file_hashes": "cutouts_sha256.csv"},
        "outputs": outputs,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    C.atomic_write_json(out / "provenance.json", prov)
    print(f"provenance written: {len(used_maps)} source maps hashed in full ({sum(m['coverage_gz']['matches_recorded'] for m in used_maps)} "
          f"coverage files match the download manifests), {len(code)} code files, {len(outputs)} output entries, {len(cut)} FITS hashed")


if __name__ == "__main__":
    main()

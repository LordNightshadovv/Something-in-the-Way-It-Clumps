#!/usr/bin/env python3
"""Order contributing tile paths and summarize a completed cutout collection."""
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from astropy.io import fits

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "Runs/2026-11-15_spatial_datasets_v1"
OUT = RUN / "outputs"
PARENT = ROOT / (
    "Maps & Catalog/Data Exploration and Visualization Scripts/"
    "Elia 2021 Molinari 2016 accepted parent clump table/"
    "higal_parent_clumps_v1.csv"
)
MANIFEST = OUT / "footprint_coverage_manifest.csv"
BANDS = (70, 160, 250, 350, 500)


def nominal_longitude(entry: str) -> float:
    match = re.search(r"HiGAL_l(\d+(?:\.\d+)?)_", entry)
    if not match:
        raise ValueError(f"cannot decode field longitude from source path: {entry}")
    return float(match.group(1))


def main() -> None:
    parents = {int(r["clump_id"]): float(r["pmw_glon_deg"])
               for r in csv.DictReader(PARENT.open(newline="", encoding="utf-8"))}
    with MANIFEST.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)
    if len(rows) != len(parents):
        raise ValueError(f"expected {len(parents)} manifest rows, found {len(rows)}")

    # Manifest source lists contain only tiles that supplied at least one
    # covered output pixel. Reorder each list to match the runtime's stable
    # nearest nominal field-longitude priority.
    for row in rows:
        lon = parents[int(row["clump_id"])]
        for band in BANDS:
            key = f"source_{band}um"
            sources = [x for x in row[key].split(";") if x]
            sources.sort(key=lambda x: (abs(nominal_longitude(x) - lon), x))
            row[key] = ";".join(sources)

    tmp = MANIFEST.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(MANIFEST)

    reasons = Counter()
    multi_source_by_band = {}
    for row in rows:
        for reason in row["coverage_reason"].split(";"):
            if reason:
                reasons[reason] += 1
    for band in BANDS:
        multi_source_by_band[str(band)] = sum(
            len([x for x in r[f"source_{band}um"].split(";") if x]) > 1 for r in rows
        )

    sizes = Counter()
    byte_total = 0
    for row in rows:
        p = RUN / row["cutout_file"]
        if not p.is_file():
            raise FileNotFoundError(p)
        byte_total += p.stat().st_size
        with fits.open(p, memmap=True, lazy_load_hdus=True) as hdus:
            for band in BANDS:
                data_hdu = hdus[f"B{band}"]
                mask_hdu = hdus[f"M{band}"]
                shape = (int(data_hdu.header["NAXIS2"]), int(data_hdu.header["NAXIS1"]))
                mask_shape = (int(mask_hdu.header["NAXIS2"]), int(mask_hdu.header["NAXIS1"]))
                if shape != mask_shape:
                    raise ValueError(f"data/mask shape mismatch in {p}, band {band}")
                sizes[f"{band}:{shape[0]}x{shape[1]}"] += 1

    state = json.loads((OUT / "run_state.json").read_text())
    summary = {
        "manifest_rows": len(rows),
        "cutout_files": len(rows),
        "all5valid": sum(r["all5valid"] == "true" for r in rows),
        "partial_coverage": sum(r["all5valid"] != "true" for r in rows),
        "coverage_reason_counts": dict(sorted(reasons.items())),
        "multi_source_cutouts_by_band": multi_source_by_band,
        "total_cutout_bytes": byte_total,
        "per_band_shape_counts": {
            str(band): {shape.split(":", 1)[1]: count for shape, count in sorted(sizes.items())
                        if shape.startswith(f"{band}:")}
            for band in BANDS
        },
        "source_list_order": "nearest nominal field longitude first; only tiles supplying valid pixels are listed",
        "builder_run_state": "outputs/run_state.json",
        "builder_sha256": state["script_sha256"],
        "finalizer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (OUT / "image_build_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

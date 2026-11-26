#!/usr/bin/env python3
"""Compare a rebuild of the pilot (made with the current scripts, in a scratch directory) with the
cutouts and manifest already in ``outputs``.  Read-only on both sides.

For every clump and every HDU: data arrays byte-for-byte and NaN-aware equal; all header cards
equal (keyword, value, comment) except ``CHECKSUM`` (it embeds a write timestamp) and ``DATE``-type
cards; ``DATASUM`` values compared.  For ``pilot_manifest.csv`` every column of every row is compared
exactly (NaN-aware); the ``cutout_file`` column is compared by file name because the rebuild lives in a
different directory.  Also compares ``partial_band_diagnostics.csv``.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from astropy.io import fits

import cutout_lib as L

SKIP_CARDS = {"CHECKSUM"}


def cards(h):
    out = {}
    for c in h.cards:
        if c.keyword in SKIP_CARDS or c.keyword.startswith("DATE"):
            continue
        comment = "" if c.keyword == "DATASUM" else c.comment
        out[(c.keyword, len([k for k in out if k[0] == c.keyword]))] = (str(c.value), comment)
    return out


def df_diff(a: pd.DataFrame, b: pd.DataFrame, skip_basename=("cutout_file",)) -> dict:
    res = {"shape_a": list(a.shape), "shape_b": list(b.shape), "columns_equal": list(a.columns) == list(b.columns),
           "different_columns": {}, "n_cells_compared": int(a.size)}
    if a.shape != b.shape or not res["columns_equal"]:
        return res
    for c in a.columns:
        x, y = a[c], b[c]
        if c in skip_basename:
            x, y = x.map(lambda s: Path(str(s)).name), y.map(lambda s: Path(str(s)).name)
        same = (x == y) | (x.isna() & y.isna())
        if not same.all():
            res["different_columns"][c] = {"n_rows_different": int((~same).sum()),
                                           "clump_ids": [int(i) for i in a.clump_id[~same].tolist()][:20]}
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", type=Path, default=L.RUN / "outputs")
    ap.add_argument("--rebuild", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None, help="JSON result file (default: print only)")
    args = ap.parse_args()
    ref_files = sorted((args.reference / "cutouts").glob("clump_*.fits"))
    new_files = sorted((args.rebuild / "cutouts").glob("clump_*.fits"))
    res = {"n_reference_files": len(ref_files), "n_rebuild_files": len(new_files),
           "same_file_names": [p.name for p in ref_files] == [p.name for p in new_files],
           "n_hdus_compared": 0, "arrays_byte_identical": 0, "arrays_nan_aware_equal": 0,
           "header_cards_compared": 0, "header_differences": [], "array_differences": []}
    for fr, fn in zip(ref_files, new_files):
        with fits.open(fr, memmap=False) as a, fits.open(fn, memmap=False) as b:
            if [h.name for h in a] != [h.name for h in b]:
                res["array_differences"].append({"file": fr.name, "issue": "HDU names differ"})
                continue
            for ha, hb in zip(a, b):
                res["n_hdus_compared"] += 1
                ca, cb = cards(ha.header), cards(hb.header)
                res["header_cards_compared"] += len(ca)
                if ca != cb:
                    keys = sorted(set(ca) | set(cb), key=str)
                    diff = {f"{k[0]}": [ca.get(k), cb.get(k)] for k in keys if ca.get(k) != cb.get(k)}
                    res["header_differences"].append({"file": fr.name, "hdu": ha.name, "cards": diff})
                if ha.data is None and hb.data is None:
                    res["arrays_byte_identical"] += 1
                    res["arrays_nan_aware_equal"] += 1
                    continue
                da, db = np.asarray(ha.data), np.asarray(hb.data)
                same_bytes = da.dtype == db.dtype and da.shape == db.shape and da.tobytes() == db.tobytes()
                same_nan = da.shape == db.shape and bool(np.array_equal(da, db, equal_nan=True))
                res["arrays_byte_identical"] += int(same_bytes)
                res["arrays_nan_aware_equal"] += int(same_nan)
                if not (same_bytes and same_nan):
                    fin = np.isfinite(da) & np.isfinite(db) if da.dtype.kind == "f" else np.ones(da.shape, bool)
                    res["array_differences"].append({
                        "file": fr.name, "hdu": ha.name, "byte_identical": same_bytes, "nan_aware_equal": same_nan,
                        "n_pixels_different": int(np.sum(~((da == db) | (np.isnan(da) & np.isnan(db))))) if da.dtype.kind == "f"
                        else int(np.sum(da != db)),
                        "max_abs_diff_finite": float(np.max(np.abs(da.astype(float)[fin] - db.astype(float)[fin])))
                        if fin.any() else None})
    ma = pd.read_csv(args.reference / "pilot_manifest.csv")
    mb = pd.read_csv(args.rebuild / "pilot_manifest.csv")
    res["pilot_manifest"] = df_diff(ma, mb)
    res["pilot_manifest"]["identical"] = (not res["pilot_manifest"]["different_columns"]
                                          and res["pilot_manifest"]["columns_equal"]
                                          and res["pilot_manifest"]["shape_a"] == res["pilot_manifest"]["shape_b"])
    da_ = pd.read_csv(args.reference / "partial_band_diagnostics.csv")
    db_ = pd.read_csv(args.rebuild / "partial_band_diagnostics.csv")
    res["partial_band_diagnostics"] = df_diff(da_, db_, skip_basename=())
    res["partial_band_diagnostics"]["identical"] = (not res["partial_band_diagnostics"]["different_columns"]
                                                    and res["partial_band_diagnostics"]["columns_equal"]
                                                    and res["partial_band_diagnostics"]["shape_a"]
                                                    == res["partial_band_diagnostics"]["shape_b"])
    res["all_identical"] = bool(
        res["same_file_names"] and not res["header_differences"] and not res["array_differences"]
        and res["arrays_byte_identical"] == res["n_hdus_compared"] == res["arrays_nan_aware_equal"]
        and res["pilot_manifest"]["identical"] and res["partial_band_diagnostics"]["identical"])
    if args.out:
        args.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("header_differences", "array_differences")}, indent=2))
    print("header_differences:", len(res["header_differences"]), "array_differences:", len(res["array_differences"]))
    for d in (res["header_differences"] + res["array_differences"])[:10]:
        print(d)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Step 1b: confirm the full build against the earlier tested products.

(a) Pixels and masks: the new FITS of the 100 pilot clumps and of the 151 option-B clumps are compared HDU by HDU with
    the earlier files, bit for bit (``tobytes`` equality, so NaN positions and payloads are included).
(b) Headers: every card difference (keyword added / removed / value changed) is listed, per HDU kind, excluding only the
    CHECKSUM / DATASUM cards (the checksum comment holds a timestamp).  Output: ``prior_header_differences.csv``.
(c) Manifest vs the option-B whole-sample table ``rule_b_all.csv``: every per-band and per-clump decision column is
    compared for all 17,596 clumps; each difference is listed.

Writes ``outputs/prior_comparison.json`` and ``outputs/prior_header_differences.csv`` and, if any decision column
differs, ``outputs/prior_decision_differences.csv``.  Read-only with respect to the earlier runs.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from astropy.io import fits

import cutouts_v2_lib as C

L, O = C.L, C.O
PILOT = C.ROOT / "Runs/2026-11-25_image_cutout_pilot_v1/outputs/cutouts"
OBR = C.ROOT / "Runs/2026-11-25_image_cutout_option_b_v1/outputs"
SKIP = {"CHECKSUM", "DATASUM"}


def cards(h) -> dict:
    return {k: (None if v is None else v) for k, v in ((c.keyword, c.value) for c in h.cards) if k not in SKIP
            and k not in ("", "COMMENT", "HISTORY")}


def compare_set(name: str, old_dir: Path, new_dir: Path, ids) -> tuple:
    n_hdu = n_bad = 0
    bad_files = []
    hdr_diff = defaultdict(lambda: {"clumps": set(), "examples": []})
    shape_bad = 0
    for cid in ids:
        fo, fn = old_dir / f"clump_{cid:05d}.fits", new_dir / f"clump_{cid:05d}.fits"
        with fits.open(fo, memmap=False) as a, fits.open(fn, memmap=False) as b:
            names_a, names_b = [h.name for h in a], [h.name for h in b]
            if names_a != names_b:
                shape_bad += 1
                continue
            file_bad = False
            for ha, hb in zip(a, b):
                kind = "PRIMARY" if ha.name == "PRIMARY" else ha.name.rstrip("0123456789") if ha.name[0] in "BM" and ha.name[1:].isdigit() else ha.name
                if ha.data is not None:
                    n_hdu += 1
                    if ha.data.shape != hb.data.shape or ha.data.dtype != hb.data.dtype or ha.data.tobytes() != hb.data.tobytes():
                        n_bad += 1
                        file_bad = True
                ca, cb = cards(ha.header), cards(hb.header)
                for k in sorted(set(ca) | set(cb)):
                    if k not in ca:
                        d = ("added_in_new", None, cb[k])
                    elif k not in cb:
                        d = ("only_in_old", ca[k], None)
                    elif ca[k] != cb[k]:
                        d = ("value_changed", ca[k], cb[k])
                    else:
                        continue
                    key = (kind, k, d[0])
                    hdr_diff[key]["clumps"].add(cid)
                    if len(hdr_diff[key]["examples"]) < 2:
                        hdr_diff[key]["examples"].append((cid, d[1], d[2]))
            if file_bad:
                bad_files.append(cid)
    rows = [{"comparison": name, "hdu_kind": k[0], "keyword": k[1], "difference": k[2], "n_clumps": len(v["clumps"]),
             "example_old": str(v["examples"][0][1])[:60], "example_new": str(v["examples"][0][2])[:60],
             "example_clump": v["examples"][0][0]} for k, v in sorted(hdr_diff.items())]
    summary = {"n_clumps": len(ids), "hdus_with_data_compared": n_hdu, "hdus_not_bit_identical": n_bad,
               "clumps_with_any_difference": bad_files, "hdu_name_mismatch_files": shape_bad}
    return summary, rows


def compare_decisions(man: pd.DataFrame, rb: pd.DataFrame) -> tuple:
    """Manifest vs rule_b_all.csv."""
    assert (man.clump_id.to_numpy() == rb.clump_id.to_numpy()).all()
    pairs = []
    for b in C.BANDS:
        pairs += [(f"map_{b}", f"map_{b}"), (f"field_lon_{b}", f"field_lon_{b}"), (f"map_rule_{b}", f"map_rule_{b}"),
                  (f"v1_rule_map_{b}", f"v1_map_{b}"), (f"map_differs_v1_{b}", f"map_differs_v1_{b}"),
                  (f"n_valid_{b}", f"n_valid_{b}"), (f"n_invalid_{b}", f"n_invalid_{b}"),
                  (f"n_invalid_ellipse_{b}", f"n_invalid_ellipse_{b}"), (f"n_edge_{b}", f"n_edge_{b}"),
                  (f"n_interior_{b}", f"n_interior_{b}"), (f"filled_frac_{b}", f"filled_frac_{b}"),
                  (f"fill_gt5pct_{b}", f"fill_gt5pct_{b}"), (f"n_candidate_maps_{b}", f"n_cand_{b}"),
                  (f"n_complete_maps_{b}", f"n_complete_cand_{b}"), (f"n_missing_everywhere_{b}", f"n_missing_union_{b}")]
    pairs += [("section", "section"), ("section_support_pass", "section_support_pass"),
              ("support_glon_min", "support_glon_min"), ("support_glon_max", "support_glon_max"),
              ("support_glat_min", "support_glat_min"), ("support_glat_max", "support_glat_max"),
              ("strict_coverage", "strict_coverage"), ("B_coverage", "B_coverage"), ("C_fillable", "C_fillable"),
              ("incl_A", "strict_A"), ("incl_B", "B_pass"), ("incl_C", "C_pass_fillable"),
              ("reason_A", "reason_strict"), ("reason_B", "reason_B"), ("reason_C", "reason_C"),
              ("max_filled_frac", "max_filled_frac"), ("fill_gt5pct_any", "fill_gt5pct_any"),
              ("n_bands_filled", "n_bands_with_holes")]
    per_col, diffs = {}, []
    ncell = 0
    for mc, rc in pairs:
        a, b = man[mc], rb[rc]
        if a.dtype.kind == "f" or b.dtype.kind == "f":
            same = np.isclose(a.astype(float), b.astype(float), rtol=0, atol=0, equal_nan=True)
        else:
            same = (a.astype(str) == b.astype(str))
        same = np.asarray(same)
        ncell += len(same)
        per_col[mc] = int((~same).sum())
        for i in np.flatnonzero(~same)[:50]:
            diffs.append({"clump_id": int(man.clump_id.iloc[i]), "manifest_column": mc, "rule_b_column": rc,
                          "manifest_value": str(a.iloc[i]), "rule_b_value": str(b.iloc[i])})
    return {"columns_compared": len(pairs), "cells_compared": int(ncell), "n_mismatching_cells": int(sum(per_col.values())),
            "mismatches_per_column": {k: v for k, v in per_col.items() if v}}, diffs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=C.RUN / "outputs")
    args = ap.parse_args()
    out = args.out_dir
    t0 = time.time()
    new_dir = out / "cutouts"
    res = {}
    all_rows = []
    pilot_ids = sorted(int(p.stem.split("_")[1]) for p in PILOT.glob("clump_*.fits"))
    ob_ids = sorted(int(p.stem.split("_")[1]) for p in (OBR / "cutouts").glob("clump_*.fits"))
    res["pilot_100"], rows = compare_set("pilot", PILOT, new_dir, pilot_ids)
    all_rows += rows
    res["option_b_151"], rows = compare_set("option_b", OBR / "cutouts", new_dir, ob_ids)
    all_rows += rows
    res["overlap_pilot_option_b"] = len(set(pilot_ids) & set(ob_ids))
    res["union_clumps_compared"] = len(set(pilot_ids) | set(ob_ids))
    pd.DataFrame(all_rows).to_csv(out / "prior_header_differences.csv", index=False)
    man = pd.read_csv(out / "cutout_manifest.csv", float_precision="round_trip")
    rb = pd.read_csv(OBR / "rule_b_all.csv", float_precision="round_trip")
    res["manifest_vs_rule_b_all"], diffs = compare_decisions(man, rb)
    res["manifest_vs_rule_b_all"]["rule_b_all_csv_sha256"] = C.sha256_file(OBR / "rule_b_all.csv")
    if diffs:
        pd.DataFrame(diffs).to_csv(out / "prior_decision_differences.csv", index=False)
    # also: the earlier manifests' clump-level statistics that exist in both (pilot background values, option B manifest)
    pm = pd.read_csv(C.ROOT / "Runs/2026-11-25_image_cutout_pilot_v1/outputs/pilot_manifest.csv", float_precision="round_trip").set_index("clump_id")
    mm = man.set_index("clump_id")
    bad = 0
    for b in C.BANDS:
        for col_new, col_old in ((f"bkg_{b}_1p5", f"bkg_{b}_1p5"), (f"bkg_sig_{b}", f"bkg_sig_{b}"),
                                 (f"bkg_n_{b}_1p5", f"bkg_n_{b}_1p5"), (f"bkg_{b}_2p0", f"bkg_{b}_2p0"),
                                 (f"bkg_{b}_nonb", f"bkg_{b}_nonb"), (f"peak_off_arcsec_{b}", f"peak_off_arcsec_{b}"),
                                 (f"peak_value_{b}", f"peak_value_{b}")):
            a, o = mm.loc[pm.index, col_new].astype(float).to_numpy(), pm[col_old].astype(float).to_numpy()
            bad += int((~np.isclose(a, o, rtol=0, atol=0, equal_nan=True)).sum())
    res["pilot_manifest_statistics_vs_new_manifest"] = {"clumps": int(len(pm)), "mismatching_cells": bad}
    ob = pd.read_csv(OBR / "affected_manifest.csv", float_precision="round_trip").set_index("clump_id")
    bad2 = 0
    for b in C.BANDS:
        for col in (f"bkg_{b}_1p5", f"bkg_sig_{b}", f"bkg_n_{b}_1p5", f"peak_value_{b}", f"n_invalid_{b}",
                    f"n_invalid_ellipse_{b}", f"n_edge_{b}", f"n_interior_{b}"):
            a, o = mm.loc[ob.index, col].astype(float).to_numpy(), ob[col].astype(float).to_numpy()
            bad2 += int((~np.isclose(a, o, rtol=0, atol=0, equal_nan=True)).sum())
    res["option_b_manifest_statistics_vs_new_manifest"] = {"clumps": int(len(ob)), "mismatching_cells": bad2}
    res["elapsed_seconds"] = round(time.time() - t0, 1)
    C.atomic_write_json(out / "prior_comparison.json", res)
    print(json.dumps({k: v for k, v in res.items()}, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()

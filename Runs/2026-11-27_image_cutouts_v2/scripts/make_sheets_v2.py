#!/usr/bin/env python3
"""Step 7: blinded contact sheets for the by-eye check (TRAINING and VALIDATION clumps only; no test clump, no test label).

Sets
----
* ``rep_page_XX.png``: 100 random representative clumps, seed 20261127, from sample B (main sample), zero-buffer train and
  validation exports, stratified as in the pilot: section x longitude bin x cell-D label group.
  Cells: train 17-24.5, 24.5-32, 32-39.5, 39.5-47 and validation 10-13.5, 13.5-17, each x {presence 0, binary class 0,
  binary class 1} = 18 cells; 5 clumps per cell (90) plus 10 further draws, one each in 10 cells chosen at random (seed).
  Label groups are disjoint: presence 0 = eligible presence with value 0; binary 0 / 1 = eligible binary class 0 / 1.
* ``flag_page_XX.png``: every training / validation clump of the full set (sample C or any sample) that an automatic check
  flags with an information-bearing flag: extreme brightness, more than 5 % of a band filled, background insufficient, or
  failing any pass/fail check.  The three flags that are true for a large part of the sample (negative pixel after
  subtraction, brightest pixel > 15" from the centre, another parent in the field) are not enumerated here: their counts are
  in ``automatic_checks.json`` (a literal reading of 'every flagged clump' would put thousands of clumps on the sheets).
  A clump already on a representative page is not repeated.

Layout is the pilot's (``Runs/2026-11-25_image_cutout_pilot_v1/scripts/make_sheets.py``, imported by path): per row the five
bands (70 / 160 um background-subtracted, SPIRE unsubtracted, asinh stretch per panel, NaN = cyan) and a sixth panel with the
background-eligible pixels, the ellipses and the invalid pixels.  Rows are in random order (seed) and identified only by row
number and clump id.  ``KEY_unblinded.csv`` (separate file) holds sample membership, label group, labels and flags.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import warnings
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

import cutouts_v2_lib as C

L, O = C.L, C.O
PILOT_SHEETS = C.PILOT_SCRIPTS / "make_sheets.py"
TRAIN_BINS = [17.0, 24.5, 32.0, 39.5, 47.0]
VAL_BINS = [10.0, 13.5, 17.0]
GROUPS = ("presence0", "binary0", "binary1")
LON_LIMIT = 47.0


def load_pilot_sheets():
    spec = importlib.util.spec_from_file_location("pilot_make_sheets", PILOT_SHEETS)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["pilot_make_sheets"] = mod
    spec.loader.exec_module(mod)
    return mod


def label_table(out: Path) -> pd.DataFrame:
    """Cell-D labels of the zero-buffer TRAIN and VALIDATION clumps of sample C (a superset of A and B).  Test file never opened."""
    frames = []
    for part in ("train", "validation"):
        y = pd.read_csv(out / "catalogue_inputs" / "C" / f"y_{part}_buffer_0arcmin.csv",
                        usecols=["clump_id", "cell_D__has_detected_yso", "cell_D__binary_class", "cell_D__eligible_presence",
                                 "cell_D__eligible_binary_class"])
        y["split"] = part
        frames.append(y)
    y = pd.concat(frames, ignore_index=True)
    grp = np.full(len(y), "unlabelled", dtype=object)
    pres = (y.cell_D__eligible_presence == True) & (y.cell_D__has_detected_yso == 0)   # noqa: E712
    b0 = (y.cell_D__eligible_binary_class == True) & (y.cell_D__binary_class == 0)     # noqa: E712
    b1 = (y.cell_D__eligible_binary_class == True) & (y.cell_D__binary_class == 1)     # noqa: E712
    assert not ((pres & b0) | (pres & b1) | (b0 & b1)).any()
    grp[pres.to_numpy()] = "presence0"
    grp[b0.to_numpy()] = "binary0"
    grp[b1.to_numpy()] = "binary1"
    y["label_group"] = grp
    return y.rename(columns={"cell_D__has_detected_yso": "cellD_presence", "cell_D__binary_class": "cellD_binary_class"})[
        ["clump_id", "split", "label_group", "cellD_presence", "cellD_binary_class"]]


def lon_bin(lon: float, edges) -> str:
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo <= lon < hi:
            return f"{lo:g}-{hi:g}"
    return "outside"


def select_representative(cand: pd.DataFrame, seed: int = C.SEED_SHEETS, n_total: int = 100, per_cell: int = 5) -> pd.DataFrame:
    """Pure selection function (tested).  ``cand`` has clump_id, split, pmw_glon_deg, label_group (train/validation only)."""
    rng = np.random.default_rng(seed)
    cells = []
    for split, edges in (("train", TRAIN_BINS), ("validation", VAL_BINS)):
        for lo, hi in zip(edges[:-1], edges[1:]):
            for g in GROUPS:
                cells.append((split, lo, hi, g))
    extra_n = n_total - per_cell * len(cells)
    if extra_n < 0:
        raise ValueError("too few clumps requested for the cells")
    extra_cells = set(rng.choice(len(cells), size=extra_n, replace=False).tolist())
    taken, rows = set(), []
    for ci, (split, lo, hi, g) in enumerate(cells):
        pool = cand[(cand.split == split) & (cand.label_group == g) & (cand.pmw_glon_deg >= lo) & (cand.pmw_glon_deg < hi)
                    & ~cand.clump_id.isin(taken)].sort_values("clump_id")
        k = per_cell + (1 if ci in extra_cells else 0)
        pick = np.sort(rng.choice(len(pool), size=k, replace=False))
        for r in pool.iloc[pick].itertuples():
            taken.add(int(r.clump_id))
            rows.append({"clump_id": int(r.clump_id), "split": split, "lon_bin": f"{lo:g}-{hi:g}", "label_group": g,
                         "cell_pool": int(len(pool)), "cell_draw": k})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=C.RUN / "outputs")
    ap.add_argument("--rows-per-page", type=int, default=9)
    args = ap.parse_args()
    out = args.out_dir
    sheets = out / "sheets"
    sheets.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    PS = load_pilot_sheets()
    parents = L.load_parents()
    man = pd.read_csv(out / "cutout_manifest.csv")
    ck = json.loads((out / "automatic_checks.json").read_text())
    labels = label_table(out)
    # ---- representative ----
    b_ids = pd.read_csv(out / "splits" / "B" / "train_buffer_0arcmin.csv").clump_id.tolist() + \
        pd.read_csv(out / "splits" / "B" / "validation_buffer_0arcmin.csv").clump_id.tolist()
    cand = man[man.clump_id.isin(b_ids)][["clump_id", "pmw_glon_deg", "section"]].merge(labels, on="clump_id", how="left")
    assert (cand.pmw_glon_deg < LON_LIMIT).all() and cand.split.notna().all()
    rep = select_representative(cand)
    assert len(rep) == 100 and rep.clump_id.is_unique and (man.set_index("clump_id").loc[rep.clump_id, "pmw_glon_deg"] < LON_LIMIT).all()
    # ---- flagged ----
    fc = pd.read_csv(out / "flag_clumps.csv")
    info_flags = ["extreme_brightness", "band_filled_gt_5pct", "background_insufficient_70_160"]
    fail_ids = set()
    for v in ck["checks"].values():
        fail_ids |= {int(k) for k in v["failures"]}
    flagged = fc[fc[info_flags].any(axis=1) | fc.clump_id.isin(fail_ids)]
    flagged = flagged[flagged.section.isin(["train", "validation"]) & (flagged["sample"] != "none")]
    flagged = flagged[~flagged.clump_id.isin(rep.clump_id)]
    assert (man.set_index("clump_id").loc[flagged.clump_id, "pmw_glon_deg"] < LON_LIMIT).all()
    skipped_outside = int(fc[fc[info_flags].any(axis=1) & fc.section.isin(["train", "validation"]) & (fc["sample"] == "none")].shape[0])
    rng = np.random.default_rng(C.SEED_SHEETS + 1)
    sets = {"rep": rep.clump_id.tolist(), "flag": sorted(flagged.clump_id.tolist())}
    titles = {"rep": "Representative clumps, sample B (train / validation)",
              "flag": "Clumps flagged by an automatic check (extreme brightness, >5% of a band filled, background, check failure)"}
    keyrows = []
    for kind, ids in sets.items():
        order = [int(i) for i in rng.permutation(ids)]
        n_pages = int(np.ceil(len(order) / args.rows_per_page))
        pages = np.array_split(np.arange(len(order)), n_pages) if n_pages else []
        row_no = 1
        for pi, idx in enumerate(pages, 1):
            page_ids = [order[i] for i in idx]
            fname = f"{kind}_page_{pi:02d}.png"
            PS.make_page(sheets / fname, page_ids, row_no,
                         f"{titles[kind]} - blinded order, page {pi}/{n_pages} (rows {row_no}-{row_no + len(page_ids) - 1})",
                         out / "cutouts", parents)
            for k, cid in enumerate(page_ids):
                keyrows.append({"sheet_file": fname, "row": row_no + k, "clump_id": cid, "sheet_set": kind})
            row_no += len(page_ids)
        print(f"[{time.strftime('%H:%M:%S')}] {kind}: {len(ids)} clumps, {n_pages} pages", flush=True)
    key = pd.DataFrame(keyrows)
    mkeep = ["clump_id", "pmw_glon_deg", "section", "sample", "incl_A", "incl_B", "incl_C", "reason_A", "reason_B", "n_bands_filled",
             "max_filled_frac", "n_other_centres_in_field"]
    key = key.merge(man[mkeep], on="clump_id", how="left").merge(labels, on="clump_id", how="left")
    key = key.merge(rep[["clump_id", "lon_bin"]], on="clump_id", how="left")
    key = key.merge(fc[["clump_id"] + [c for c in fc.columns if c not in ("clump_id", "section", "sample")]], on="clump_id", how="left")
    assert (key.pmw_glon_deg < LON_LIMIT).all()
    O.atomic_to_csv(key, sheets / "KEY_unblinded.csv")
    O.atomic_write_text(sheets / "KEY_README.txt",
                        "KEY_unblinded.csv maps sheet row -> clump id and carries sample membership, label group, cell-D labels and flags.\n"
                        "Do not open it before the first by-eye pass.  Train and validation clumps only (pmw_glon < 47); the test partition "
                        "has no sheet and its labels were never read.  Labels: zero-buffer y_ files of sample C (v3.1).\n")
    C.atomic_write_json(sheets / "sheets_summary.json", {
        "seed": C.SEED_SHEETS, "n_representative": len(rep), "n_flagged_pages_clumps": len(sets["flag"]),
        "flagged_train_validation_clumps_outside_all_samples_not_shown": skipped_outside,
        "representative_cells": rep.groupby(["split", "lon_bin", "label_group"]).size().rename("n").reset_index().to_dict("records"),
        "n_pages": {k: int(np.ceil(len(v) / args.rows_per_page)) for k, v in sets.items()},
        "flags_not_enumerated": ["negative_pixel_after_subtraction_70_160", "peak_gt_15arcsec_from_centre_350um",
                                 "peak_gt_15arcsec_from_centre_any_band", "other_parents_in_field"],
        "elapsed_seconds": round(time.time() - t0, 1)})
    print("sheets written")


if __name__ == "__main__":
    main()

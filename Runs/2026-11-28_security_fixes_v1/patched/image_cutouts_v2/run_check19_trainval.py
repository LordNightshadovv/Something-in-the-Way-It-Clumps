#!/usr/bin/env python3
"""Run the independent check #19 (S4) on TRAIN and VALIDATION clumps only; report agreement counts.

For every train/validation clump whose section support passes and that has at least one invalid pixel in some band, the edge /
interior split of the invalid cutout pixels is re-derived from the source-map validity cache and the pixel geometry
(``check19_independent``; no builder library is imported) and compared with
  (a) the builder's FITS header cards NEDGE / NINTER (what the original check #19 trusted),
  (b) the independent readback's rule table ``Reviews/2026-11-27_claude_image_cutouts_v2_evidence/v03_my_rule_table.csv``
      (``n_edge_{b}`` / ``n_interior_{b}``; read WITHOUT the test rows), and
and INCL_A/B/C + SAMPLE are re-derived from the independent counts and compared with the header.

Test discipline: only rows of sections ``train`` and ``validation`` are selected from ``arrays/index.csv``; no test FITS file is opened,
no test row of ``valid.npy`` is read (fancy indexing of the memory map), and test lines of the rule table are skipped by ``skiprows``.
The tile validity caches / DS9-ready tile headers are source-map data, not labels.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
import warnings
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

import check19_cache as CC
import check19_independent as K

BANDS = (70, 160, 250, 350, 500)
IMG_OUT = ROOT / "Runs" / "2026-11-27_image_cutouts_v2" / "outputs"
TILES = ROOT / "Maps & Catalog" / "Map(DS9_Ready)"
RULE_TABLE = ROOT / "Reviews" / "2026-11-27_claude_image_cutouts_v2_evidence" / "v03_my_rule_table.csv"
DEFAULT_OUT = HERE.parents[1] / "outputs" / "check19_trainval_agreement.json"
ALLOWED_SECTIONS = ("train", "validation")


def select_rows(index: pd.DataFrame, valid_npy: Path) -> pd.DataFrame:
    sel = index[index.section.isin(ALLOWED_SECTIONS) & index.section_support_pass.astype(bool)]
    valid = np.load(valid_npy, mmap_mode="r")
    rows = sel.row.to_numpy()
    v = np.asarray(valid[rows])                                     # only train/validation rows are read
    has_invalid = (v == 0).any(axis=(1, 2, 3))
    return sel[has_invalid].copy()


def load_rule_table(path: Path, ids: set) -> pd.DataFrame:
    all_ids = pd.read_csv(path, usecols=["clump_id"]).clump_id.astype(int).to_numpy()
    skip = [i + 1 for i in np.flatnonzero(~np.isin(all_ids, list(ids)))]       # header is line 0; test lines are never parsed
    cols = ["clump_id"] + [f"{k}_{b}" for b in BANDS for k in ("map", "n_edge", "n_interior")]
    return pd.read_csv(path, usecols=cols, skiprows=skip).set_index("clump_id")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", type=Path, default=CC.DEFAULT_CACHE_DIR,
                    help="directory with valid_<tile>.npz source-validity caches and their CACHE_MANIFEST.json "
                         "(default: outputs/check19_cache of this run, the copy that the recorded evidence is tied to)")
    ap.add_argument("--no-verify-cache", action="store_true",
                    help="do not check the SHA-256 of every cache file against CACHE_MANIFEST.json (needed only for a cache directory without one)")
    ap.add_argument("--img-out", type=Path, default=IMG_OUT)
    ap.add_argument("--tiles-dir", type=Path, default=TILES)
    ap.add_argument("--rule-table", type=Path, default=RULE_TABLE)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--limit", type=int, default=None, help="debug: first N selected clumps")
    args = ap.parse_args(argv)
    if args.out_json.exists():
        raise SystemExit(f"refusing to overwrite {args.out_json}")
    t0 = time.time()
    index = pd.read_csv(args.img_out / "arrays" / "index.csv")
    sel = select_rows(index, args.img_out / "arrays" / "valid.npy")
    if args.limit:
        sel = sel.head(args.limit)
    assert set(sel.section) <= set(ALLOWED_SECTIONS)
    print(f"{len(sel)} train/validation clumps with support pass and >=1 invalid pixel "
          f"(of {int(index.section.isin(ALLOWED_SECTIONS).sum())} train/validation clumps)", flush=True)

    # ---- read the cutouts (train/validation only) -----------------------------------------------------------------------
    items, header_info = [], {}
    for cid in sel.clump_id.astype(int):
        with fits.open(args.img_out / "cutouts" / f"clump_{cid:05d}.fits", memmap=False, checksum=False) as hd:
            hh = hd[0].header
            assert hh["SECTION"] in ALLOWED_SECTIONS
            w0 = WCS(hd["B350"].header)
            yy, xx = np.mgrid[0:50, 0:50]
            lg, bg = w0.pixel_to_world_values(xx, yy)
            ell = hd["ELLIPSE"].data.astype(bool)
            info = {"INCL_A": bool(hh["INCL_A"]), "INCL_B": bool(hh["INCL_B"]), "INCL_C": bool(hh["INCL_C"]), "SAMPLE": hh["SAMPLE"],
                    "SECTPASS": bool(hh["SECTPASS"]), "bands": {}}
            for b in BANDS:
                bh = hd[f"B{b}"].header
                mask = hd[f"M{b}"].data.astype(bool)
                info["bands"][b] = {"src": bh.get("SRCFILE"), "nedge_card": int(bh["NEDGE"]), "ninter_card": int(bh["NINTER"]),
                                    "n_valid_card": int(bh["NVALID"]), "mask": mask}
                if mask.any():
                    items.append((cid, b, bh["SRCFILE"], mask, np.asarray(lg, float), np.asarray(bg, float), ell))
            header_info[cid] = info
    print(f"read {len(header_info)} cutout files, {len(items)} (clump, band) pairs with valid pixels; {time.time() - t0:.0f}s", flush=True)

    # ---- independent derivation, grouped by source tile ------------------------------------------------------------------
    derived = {}                                                       # (cid, band) -> counts + good-agreement
    by_tile = {}
    for it in items:
        by_tile.setdefault(it[2], []).append(it)
    listed = None
    if not args.no_verify_cache:
        if (args.cache_dir / CC.MANIFEST_NAME).exists():
            listed = CC.load_manifest(args.cache_dir)["files"]
        elif args.cache_dir.resolve() == CC.DEFAULT_CACHE_DIR.resolve():
            raise SystemExit(f"{CC.DEFAULT_CACHE_DIR} has no {CC.MANIFEST_NAME}")
        else:
            print(f"WARNING: {args.cache_dir} has no {CC.MANIFEST_NAME}; cache files are NOT verified", flush=True)
    cache_sha256 = {}
    for k, (tile_name, group) in enumerate(sorted(by_tile.items()), 1):
        name = CC.cache_name(tile_name)
        data = CC.read_verified_bytes(args.cache_dir, name, listed)         # read once; digest checked on these very bytes
        cache_sha256[name] = hashlib.sha256(data).hexdigest()
        with np.load(io.BytesIO(data)) as z:
            shape = tuple(int(s) for s in z["shape"])
            valid = K.unpack_validity(z["packed"], shape)
        hdr = fits.getheader(args.tiles_dir / tile_name)
        assert shape == (hdr["NAXIS2"], hdr["NAXIS1"]), (tile_name, shape)
        twcs = WCS(hdr, naxis=2)
        exterior = K.source_exterior(valid)
        lg = np.stack([g[4] for g in group]); bg = np.stack([g[5] for g in group])
        sky = SkyCoord(l=lg * u.deg, b=bg * u.deg, frame="galactic")
        px, py = twcs.world_to_pixel(sky)                              # independent coordinate path (astropy SkyCoord -> tile WCS)
        for j, (cid, b, _, mask, _, _, ell) in enumerate(group):
            r = K.classify_grid(px[j], py[j], valid, exterior)
            # the stored mask is the 'good' input of the edge test (as in the original check); the independent weights are compared
            c = K.band_counts(mask, r["edge"] & ~mask, r["interior"] & ~mask, ell)
            c["mask_disagrees_with_independent_weights"] = int((r["good"] != mask).sum())
            derived[(cid, b)] = c
        if k % 20 == 0 or k == len(by_tile):
            print(f"  tile {k}/{len(by_tile)} {tile_name}  {time.time() - t0:.0f}s", flush=True)

    # ---- v03 rule table (train/validation lines only) ---------------------------------------------------------------------
    rt = load_rule_table(args.rule_table, set(header_info))

    # ---- agreement ----------------------------------------------------------------------------------------------------------
    n_pairs = n_hdr_edge_eq = n_hdr_int_eq = n_rt_edge_eq = n_rt_int_eq = n_mask_dis = n_rt_missing = n_rt_map_diff = 0
    pair_mismatch_hdr, pair_mismatch_rt = [], []
    bound_viol = 0
    clump_rows = []
    for cid, info in header_info.items():
        per_band_ind, per_band_hdr, per_band_rt = [], [], []
        for b in BANDS:
            bi = info["bands"][b]
            mask = bi["mask"]
            if not mask.any():
                zero = {"n_valid": 0, "n_invalid": 2500, "n_invalid_ellipse": 0, "n_edge": 0, "n_interior": 0}
                per_band_ind.append(zero); per_band_hdr.append(zero); per_band_rt.append(zero)
                continue
            d = derived[(cid, b)]
            n_pairs += 1
            n_mask_dis += d["mask_disagrees_with_independent_weights"]
            he = (d["n_edge"] == bi["nedge_card"]); hi = (d["n_interior"] == bi["ninter_card"])
            n_hdr_edge_eq += he; n_hdr_int_eq += hi
            if not (he and hi) and len(pair_mismatch_hdr) < 25:
                pair_mismatch_hdr.append({"clump_id": cid, "band": b, "independent": [d["n_edge"], d["n_interior"]],
                                          "header": [bi["nedge_card"], bi["ninter_card"]]})
            bnd = K.mask_necessary_bounds(mask)
            bound_viol += int(bi["nedge_card"] > bnd["edge_upper"] or bi["ninter_card"] < bnd["interior_lower"] or
                              d["n_edge"] > bnd["edge_upper"] or d["n_interior"] < bnd["interior_lower"])
            if cid in rt.index and not pd.isna(rt.loc[cid, f"n_edge_{b}"]):
                if rt.loc[cid, f"map_{b}"] != bi["src"]:
                    n_rt_map_diff += 1
                re_, ri_ = int(rt.loc[cid, f"n_edge_{b}"]), int(rt.loc[cid, f"n_interior_{b}"])
                n_rt_edge_eq += (re_ == d["n_edge"]); n_rt_int_eq += (ri_ == d["n_interior"])
                if (re_ != d["n_edge"] or ri_ != d["n_interior"]) and len(pair_mismatch_rt) < 25:
                    pair_mismatch_rt.append({"clump_id": cid, "band": b, "independent": [d["n_edge"], d["n_interior"]], "rule_table_v03": [re_, ri_]})
            else:
                n_rt_missing += 1
                re_, ri_ = None, None
            n_inv = int((~mask).sum())
            ell_cnt = d["n_invalid_ellipse"]
            per_band_ind.append({"n_valid": d["n_valid"], "n_invalid": n_inv, "n_invalid_ellipse": ell_cnt, "n_edge": d["n_edge"], "n_interior": d["n_interior"]})
            per_band_hdr.append({**per_band_ind[-1], "n_edge": bi["nedge_card"], "n_interior": bi["ninter_card"]})
            per_band_rt.append({**per_band_ind[-1], "n_edge": d["n_edge"] if re_ is None else re_, "n_interior": d["n_interior"] if ri_ is None else ri_})
        f_ind = K.inclusion_flags(per_band_ind, info["SECTPASS"])
        f_hdr = K.inclusion_flags(per_band_hdr, info["SECTPASS"])         # what the original check #19 effectively compared
        f_rt = K.inclusion_flags(per_band_rt, info["SECTPASS"])
        ok_ind, msg = K.compare_with_header(f_ind, info)
        ok_rt, _ = K.compare_with_header(f_rt, info)
        ok_hdr, _ = K.compare_with_header(f_hdr, info)
        clump_rows.append({"clump_id": cid, "ok_independent": ok_ind, "ok_rule_table": ok_rt, "ok_header_cards_original_logic": ok_hdr,
                           "msg": msg, "INCL_B_header": info["INCL_B"], "INCL_B_independent": f_ind["B"], "SAMPLE_header": info["SAMPLE"],
                           "SAMPLE_independent": f_ind["sample"]})
    cr = pd.DataFrame(clump_rows)
    out = {
        "scope": "train and validation clumps only; section_support_pass == True; at least one invalid pixel in some band",
        "n_clumps_checked": int(len(cr)), "n_clump_bands_with_valid_pixels": int(n_pairs),
        "sections": sel.section.value_counts().to_dict(),
        "band_level_agreement": {
            "independent_vs_header_NEDGE_equal": int(n_hdr_edge_eq), "independent_vs_header_NINTER_equal": int(n_hdr_int_eq),
            "independent_vs_v03_rule_table_n_edge_equal": int(n_rt_edge_eq), "independent_vs_v03_rule_table_n_interior_equal": int(n_rt_int_eq),
            "pairs_without_v03_value": int(n_rt_missing), "v03_chosen_map_differs_from_header_SRCFILE": int(n_rt_map_diff),
            "pairs_violating_mask_necessary_bounds": int(bound_viol),
            "grid_pixels_where_independent_weight_validity_differs_from_stored_mask": int(n_mask_dis),
            "first_header_mismatches": pair_mismatch_hdr, "first_rule_table_mismatches": pair_mismatch_rt},
        "clump_level_agreement": {
            "inclusion_flags_independent_equal_header": int(cr.ok_independent.sum()),
            "inclusion_flags_from_v03_rule_table_equal_header": int(cr.ok_rule_table.sum()),
            "inclusion_flags_from_header_cards_equal_header (original check #19 logic)": int(cr.ok_header_cards_original_logic.sum()),
            "INCL_B_true_in_header": int(cr.INCL_B_header.sum()), "INCL_B_true_independent": int(cr.INCL_B_independent.sum()),
            "clumps_with_any_disagreement": cr[~cr.ok_independent][["clump_id", "msg"]].head(25).to_dict("records")},
        "source_validity_cache": {
            "dir": str(args.cache_dir.resolve().relative_to(ROOT)) if args.cache_dir.resolve().is_relative_to(ROOT) else str(args.cache_dir),
            "verified_against_manifest": listed is not None, "n_files_opened": len(cache_sha256), "sha256_of_files_opened": cache_sha256},
        "test_discipline": "no test-section FITS file opened; valid.npy read by fancy index of train/validation rows only; "
                           "rule-table test lines skipped (skiprows)",
        "elapsed_seconds": round(time.time() - t0, 1)}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("n_clumps_checked", "n_clump_bands_with_valid_pixels", "band_level_agreement", "clump_level_agreement")}, indent=1)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

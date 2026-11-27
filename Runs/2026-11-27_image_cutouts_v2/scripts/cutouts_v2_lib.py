#!/usr/bin/env python3
"""Shared library for the full Hi-GAL image-cutout build (frozen specification v1 + v1.1 + v1.2 freeze).

Specification (precedence freeze > v1.1 > v1), cited as "spec v1 sN", "v1.1 X", "freeze":
  Policies/image_cutout_policy_v1.md           sha256 33848d38...2554e
  Policies/image_cutout_policy_v1_1.md         sha256 5745fb59...0efc8d
  Policies/image_cutout_policy_v1_2_freeze.md  (freeze record; hash recorded, not self-hashed)

Credit and reuse
----------------
Everything numerical is imported, not re-implemented:
* ``Runs/2026-11-25_image_cutout_pilot_v1/scripts/cutout_lib.py`` (pilot): grid, ellipse, background, bilinear
  sampler, tile index, validity cache, support bounds.   Imported read-only.
* ``Runs/2026-11-25_image_cutout_option_b_v1/scripts/option_b_lib.py`` (option B): section-B map choice,
  exterior/edge classification, ``build_clump_product_b``, ``option_b_decision``.   Imported read-only.
* ``write_v2_fits`` below is ``option_b_lib.write_option_b_fits`` copied with attribution; the band, mask,
  ELLIPSE and BKGMASK HDUs are unchanged, only PRIMARY header cards are added (see ``PRIMARY_NEW_CARDS``).

What is new here: freeze-record inclusion flags A / B / C with reasons, the restartable per-clump build
(``build_one``, ``verify_existing``), the manifest row, and the code fingerprint stored in every FITS file.
Nothing in this module writes outside the directory it is given.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.dont_write_bytecode = True

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
SCRIPTS = Path(__file__).resolve().parent
OB_SCRIPTS = ROOT / "Runs/2026-11-25_image_cutout_option_b_v1/scripts"
PILOT_SCRIPTS = ROOT / "Runs/2026-11-25_image_cutout_pilot_v1/scripts"
for p in (str(SCRIPTS), str(OB_SCRIPTS), str(PILOT_SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import pandas as pd
from astropy.io import fits

import option_b_lib as O          # option B library (imports the pilot's cutout_lib as O.L)
import build_pilot as BP          # pilot: pacs_factor, ORIG_UNITS

L = O.L
BANDS = O.BANDS
NTOT = O.NTOT
NPIX = O.NPIX

POLICY_DIR = ROOT / "Policies"
POLICY_FILES = {"v1": POLICY_DIR / "image_cutout_policy_v1.md",
                "v1_1": POLICY_DIR / "image_cutout_policy_v1_1.md",
                "v1_2_freeze": POLICY_DIR / "image_cutout_policy_v1_2_freeze.md"}
# Hashes given by the freeze record (v1, v1.1).  The freeze record itself is not self-hashed; its observed hash is recorded.
EXPECTED_POLICY_SHA = {
    "v1": "33848d38bd5053d0c08d079dacbad0ffa87180a1aca06ae2728c6e3f9772554e",
    "v1_1": "5745fb593d199971616d966d505ce480fd514e2ff3e04534188ee0df050efc8d",
}
SEED_SHEETS = 20261127
SAMPLES = ("A", "B", "C")
PARTS = ("train", "validation", "test")
BUFFERS = (0, 1, 5)
EXT_NAMES = (["PRIMARY"] + [f"B{b}" for b in BANDS] + [f"M{b}" for b in BANDS] + ["ELLIPSE", "BKGMASK"])
PRIMARY_NEW_CARDS = ("POLSHA12", "SAMPLE", "INCL_C", "REASNA", "REASNB", "REASNC", "BUILD", "FREEZE")


class PolicyHashError(RuntimeError):
    """A frozen policy document differs from the recorded hash: stop and report."""


def policy_hashes(check: bool = True) -> Dict[str, str]:
    """sha256 of the three specification files.  Raises ``PolicyHashError`` if v1 or v1.1 differ."""
    out = {k: L.sha256_file(p) for k, p in POLICY_FILES.items()}
    if check:
        for k, exp in EXPECTED_POLICY_SHA.items():
            if out[k] != exp:
                raise PolicyHashError(f"policy {k} hash {out[k]} != expected {exp}")
    return out


def code_fingerprint() -> str:
    """16-hex build id: hash of the code that determines FITS content (this module, option B and pilot libraries,
    the v1 builder that supplies the PACS conversion and tile index, and the pilot's PACS-factor helper)."""
    h = hashlib.sha256()
    for p in (Path(__file__), Path(O.__file__), Path(L.__file__), Path(BP.__file__), L.V1_SCRIPT):
        h.update(L.sha256_file(Path(p)).encode())
    return h.hexdigest()[:16]


# ----------------------------------------------------------------------------
# Inclusion flags A / B / C and reasons (freeze record; v1 s5, v1.1 A.1/A.2, section support v1 s9)
# ----------------------------------------------------------------------------
def band_flags(binfo: dict) -> dict:
    """Band-level quantities from a builder ``binfo`` entry (see option_b_lib.assemble_band_b)."""
    has = binfo["n_valid"] > 0
    return {"has_valid": has,
            "complete": has and binfo["n_invalid"] == 0,
            "hole_in_ellipse": has and binfo["n_invalid_ellipse"] > 0,
            "map_edge": has and binfo["n_edge"] > 0}


def reasons_for(flags_by_band: Dict[int, dict], section_support_pass: bool) -> Tuple[str, str, str]:
    """(reason_A, reason_B, reason_C) strings, identical to option B's ``rule_b_all.csv`` tokens."""
    ta = [f"incomplete:{b}" for b in BANDS if not flags_by_band[b]["complete"]]
    tb = []
    for b in BANDS:
        f = flags_by_band[b]
        if not f["has_valid"]:
            tb.append(f"no_valid_pixels:{b}")
            continue
        if f["hole_in_ellipse"]:
            tb.append(f"hole_in_ellipse:{b}")
        if f["map_edge"]:
            tb.append(f"map_edge:{b}")
    if not section_support_pass:
        ta.append("section_support_fail")
        tb.append("section_support_fail")
    c_fillable = all(flags_by_band[b]["has_valid"] for b in BANDS)
    rc = ("included" if (section_support_pass and c_fillable)
          else ("no_valid_pixels" if section_support_pass else "section_support_fail"))
    return (";".join(ta) if ta else "included", ";".join(tb) if tb else "included", rc)


def inclusion(flags_by_band: Dict[int, dict], section_support_pass: bool) -> dict:
    """A: every band complete in one map + support.  B: v1.1 rule + support.  C: support (+ fillable)."""
    strict = all(flags_by_band[b]["complete"] for b in BANDS)
    b_cov = all(flags_by_band[b]["has_valid"] and not flags_by_band[b]["hole_in_ellipse"]
                and not flags_by_band[b]["map_edge"] for b in BANDS)
    fillable = all(flags_by_band[b]["has_valid"] for b in BANDS)
    sp = bool(section_support_pass)
    ra, rb, rc = reasons_for(flags_by_band, sp)
    inc_a, inc_b, inc_c = strict and sp, b_cov and sp, fillable and sp
    sample = "A" if inc_a else "B" if inc_b else "C" if inc_c else "none"
    return {"strict_coverage": strict, "B_coverage": b_cov, "C_fillable": fillable,
            "incl_A": inc_a, "incl_B": inc_b, "incl_C": inc_c, "sample": sample,
            "reason_A": ra, "reason_B": rb, "reason_C": rc}


def status_text(inc: dict) -> str:
    return {"A": "included_A", "B": "included_B_not_A", "C": "included_C_only", "none": "excluded_section_support"}[inc["sample"]]


# ----------------------------------------------------------------------------
# FITS writer (option_b_lib.write_option_b_fits, copied with attribution; primary header extended)
# ----------------------------------------------------------------------------
def write_v2_fits(product: dict, path: Path, shas: Dict[str, str], build_id: str, inc: dict, section: str,
                  section_pass: bool, orig_units: Dict[int, str], conv_factor: Dict[int, float]) -> None:
    """Pilot FITS layout: PRIMARY metadata, B70..B500 float32 MJy/sr unsubtracted with NaN where invalid,
    M70..M500 uint8, ELLIPSE, BKGMASK; CHECKSUM/DATASUM in every HDU.  Pixels are never filled in the file.
    Written to a temporary name and renamed (atomic)."""
    from astropy.io.fits import Header
    w = product["wcs"]
    wh = w.to_header()
    prim = Header()
    prim["CLUMPID"] = (product["clump_id"], "accepted parent clump id")
    prim["GLON"] = (product["lon"], "deg, PMW centre = tangent point")
    prim["GLAT"] = (product["lat"], "deg, PMW centre = tangent point")
    prim["FWHMA"] = (product["A"], "arcsec, full FWHM, catalogue order")
    prim["FWHMB"] = (product["B"], "arcsec, full FWHM, catalogue order")
    prim["PA"] = (product["PA"], "deg, raw catalogue PA")
    prim["PACONV"] = "A axis at PA CCW from Galactic west toward north"
    prim["FOV"] = (L.FIELD, "arcsec, square field")
    prim["NPIX"] = (NPIX, "pixels per side")
    prim["PIXSCALE"] = (L.PIXSCALE, "arcsec per pixel, same for all bands")
    prim["ORIENT"] = "Galactic north up, west right (CDELT1<0)"
    prim["POLICY"] = "image_cutout_policy_v1 + v1.1 (option B) + v1.2 freeze"
    prim["POLSHA"] = shas["v1"]
    prim["POLSHA11"] = shas["v1_1"]
    prim["POLSHA12"] = (shas["v1_2_freeze"], "sha256 of v1.2 freeze record")
    prim["STATUS"] = status_text(inc)
    prim["REASONS"] = inc["reason_B"]
    prim["SECTION"] = section
    prim["SECTPASS"] = bool(section_pass)
    prim["NOSTITCH"] = (True, "each band from one source map only")
    prim["UNSUBTR"] = (True, "stored pixels are NOT background subtracted")
    prim["NOFILL"] = (True, "NaN kept; fill only in model_input")
    prim["INCL_A"] = (bool(inc["incl_A"]), "sample A: every band complete + support")
    prim["INCL_B"] = (bool(inc["incl_B"]), "sample B: v1.1 option B + support")
    prim["INCL_C"] = (bool(inc["incl_C"]), "sample C: support (fill all)")
    prim["SAMPLE"] = (inc["sample"], "smallest of A<B<C containing clump")
    prim["REASNA"] = (inc["reason_A"], "A inclusion reason")
    prim["REASNB"] = (inc["reason_B"], "B inclusion reason")
    prim["REASNC"] = (inc["reason_C"], "C inclusion reason")
    prim["NNBCENT"] = (product["n_centres_in_field"], "other parent centres in field")
    prim["NNBREACH"] = (product["n_reaching_field"], "other parents reaching the field")
    prim["BUNIT"] = "MJy/sr"
    prim["BUILD"] = (build_id, "code fingerprint of the builder")
    prim["FREEZE"] = ("2026-11-27", "freeze record date")
    hdus = [fits.PrimaryHDU(header=prim)]
    for b in BANDS:
        res = product["bands"][b]
        h = fits.Header(wh)
        h["BUNIT"] = "MJy/sr"
        h["ORIGUNIT"] = orig_units[b]
        if b in L.SUBTRACT_BANDS:
            h["CONVFAC"] = (conv_factor[b], "Jy/pix->MJy/sr, applied pre-interp")
        h["BAND"] = (b, "wavelength, micron")
        h["RESAMP"] = "bilinear"
        h["BANDSTAT"] = res.status
        h["NSRCMAP"] = (1 if res.tile is not None else 0, "number of source maps used")
        h["SRCFILE"] = res.tile.image_path.name if res.tile is not None else "NONE"
        h["SRCCOV"] = res.tile.coverage_path.name if res.tile is not None else "NONE"
        h["SRCFLD"] = (L._hval(res.tile.longitude) if res.tile is not None else None, "nominal field longitude, deg")
        h["NVALID"] = (res.n_valid, "valid pixels of 2500")
        h["UNIONOK"] = (res.union_complete, "union of maps would be complete")
        for k, (v, c) in O.fits_header_cards_for_b(product, b).items():
            h[k] = (v, c)
        est = product["bkg"][b]["1p5"]
        h["BKGVAL"] = (L._hval(est["value"]), "bkg: clipped median, 1.5x mask")
        h["BKGSIG"] = (L._hval(est["scatter"]), "robust scatter of kept pixels")
        h["BKGNPIX"] = (est["n_input"], "eligible bkg pixels before clip")
        h["BKGNKEEP"] = (est["n_kept"], "pixels kept after sigma clipping")
        h["BKGOK"] = (bool(est["sufficient"]), ">=500 eligible pixels")
        h["SUBTRACT"] = (b in L.SUBTRACT_BANDS, "subtract bkg at model-input time")
        hdus.append(fits.ImageHDU(data=res.img.astype(np.float32), header=h, name=f"B{b}"))
    for b in BANDS:
        res = product["bands"][b]
        h = fits.Header(wh)
        h["BUNIT"] = "boolean"
        h["MASKDEF"] = "1 = valid (weight>=1-1e-6 and finite); equals isfinite(B)"
        hdus.append(fits.ImageHDU(data=res.mask.astype(np.uint8), header=h, name=f"M{b}"))
    h = fits.Header(wh)
    h["BUNIT"] = "boolean"
    h["MASKDEF"] = "1 = pixel centre inside target FWHM ellipse"
    hdus.append(fits.ImageHDU(data=product["ellipse"].astype(np.uint8), header=h, name="ELLIPSE"))
    h = fits.Header(wh)
    h["BUNIT"] = "boolean"
    h["MASKDEF"] = "1 = eligible background pixel, geometry only (spec s.6)"
    h["BKGSCALE"] = (1.5, "ellipse scale for target and other parents")
    hdus.append(fits.ImageHDU(data=product["geoms"]["1p5"].astype(np.uint8), header=h, name="BKGMASK"))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    fits.HDUList(hdus).writeto(tmp, overwrite=True, checksum=True)
    tmp.replace(path)


def verify_existing(path: Path, clump_id: int, build_id: str, shas: Dict[str, str]) -> bool:
    """True if ``path`` is a complete, checksum-valid FITS written by this build for this clump.

    Used to skip finished clumps on restart.  A truncated or stale file returns False (and is rebuilt)."""
    path = Path(path)
    try:
        if not path.is_file():
            return False
        with fits.open(path, memmap=False, checksum=False) as hd:
            if [h.name for h in hd] != EXT_NAMES:
                return False
            hh = hd[0].header
            if (int(hh.get("CLUMPID", -1)) != int(clump_id) or hh.get("BUILD") != build_id
                    or hh.get("POLSHA") != shas["v1"] or hh.get("POLSHA11") != shas["v1_1"]
                    or hh.get("POLSHA12") != shas["v1_2_freeze"]):
                return False
            for h in hd[1:]:
                if h.data is None or h.data.shape != (NPIX, NPIX):
                    return False
            for h in hd:
                if h.verify_checksum() != 1 or h.verify_datasum() != 1:
                    return False
        return True
    except Exception:
        return False


# ----------------------------------------------------------------------------
# One clump: build, write, manifest row
# ----------------------------------------------------------------------------
def _f(x):
    """JSON-safe float (NaN stays NaN; numpy scalars become Python)."""
    return float(x)


def manifest_row(prod: dict, inc: dict, section: str, support: Tuple[float, float, float, float],
                 sect_pass: bool, rel: str, row_index: int, array_hash: str) -> dict:
    r = {"clump_id": int(prod["clump_id"]), "row": int(row_index),
         "pmw_glon_deg": _f(prod["lon"]), "pmw_glat_deg": _f(prod["lat"]),
         "FWHMA": _f(prod["A"]), "FWHMB": _f(prod["B"]), "PA": _f(prod["PA"]),
         "section": section, "section_support_pass": bool(sect_pass),
         "support_glon_min": _f(support[0]), "support_glon_max": _f(support[1]),
         "support_glat_min": _f(support[2]), "support_glat_max": _f(support[3]),
         "strict_coverage": bool(inc["strict_coverage"]), "B_coverage": bool(inc["B_coverage"]),
         "C_fillable": bool(inc["C_fillable"]),
         "incl_A": bool(inc["incl_A"]), "incl_B": bool(inc["incl_B"]), "incl_C": bool(inc["incl_C"]),
         "sample": inc["sample"], "status": status_text(inc),
         "reason_A": inc["reason_A"], "reason_B": inc["reason_B"], "reason_C": inc["reason_C"],
         "n_other_centres_in_field": int(prod["n_centres_in_field"]),
         "n_other_reaching_field": int(prod["n_reaching_field"]),
         "cutout_file": rel, "array_hash": array_hash}
    n_bands_filled, max_fill, any_gt5 = 0, 0.0, False
    neg_any_sub, peak_any = False, False
    bkg_ok_sub = True
    for b in BANDS:
        res, bi, st = prod["bands"][b], prod["binfo"][b], prod["stats"][b]
        k = prod["bkg"][b]
        r[f"band_status_{b}"] = res.status
        r[f"map_{b}"] = res.tile.image_path.name if res.tile is not None else "NONE"
        r[f"field_lon_{b}"] = _f(res.tile.longitude) if res.tile is not None else float("nan")
        r[f"map_rule_{b}"] = bi["map_rule"]
        r[f"v1_rule_map_{b}"] = bi["v1_rule_tile"] or "NONE"
        r[f"map_differs_v1_{b}"] = bool(bi["differs_from_v1"])
        r[f"union_complete_{b}"] = bool(res.union_complete)
        r[f"n_missing_everywhere_{b}"] = int(res.n_missing_everywhere)
        r[f"n_candidate_maps_{b}"] = int(res.n_candidates)
        r[f"n_complete_maps_{b}"] = int(res.n_complete_candidates)
        r[f"n_valid_{b}"] = int(bi["n_valid"])
        r[f"n_invalid_{b}"] = int(bi["n_invalid"])
        r[f"n_invalid_ellipse_{b}"] = int(bi["n_invalid_ellipse"])
        r[f"n_edge_{b}"] = int(bi["n_edge"])
        r[f"n_interior_{b}"] = int(bi["n_interior"])
        r[f"invalid_class_{b}"] = st["invalid_class"]["class"]
        ff = bi["n_invalid"] / NTOT
        r[f"filled_frac_{b}"] = _f(ff)
        r[f"fill_gt5pct_{b}"] = bool(ff > O.FILL_FLAG_FRACTION)
        any_gt5 |= bool(ff > O.FILL_FLAG_FRACTION)
        max_fill = max(max_fill, ff)
        n_bands_filled += int(bi["n_invalid"] > 0)
        r[f"bkg_{b}_1p5"] = _f(k["1p5"]["value"])
        r[f"bkg_sig_{b}"] = _f(k["1p5"]["scatter"])
        r[f"bkg_n_{b}_1p5"] = int(k["1p5"]["n_input"])
        r[f"bkg_kept_{b}"] = int(k["1p5"]["n_kept"])
        r[f"bkg_ok_{b}"] = bool(k["1p5"]["sufficient"])
        r[f"bkg_{b}_2p0"] = _f(k["2p0"]["value"])
        r[f"bkg_n_{b}_2p0"] = int(k["2p0"]["n_input"])
        r[f"bkg_{b}_nonb"] = _f(k["nonb"]["value"])
        r[f"bkg_n_{b}_nonb"] = int(k["nonb"]["n_input"])
        r[f"peak_off_arcsec_{b}"] = _f(st["peak_offset_arcsec"])
        r[f"peak_value_{b}"] = _f(st["peak_value"])
        r[f"neg_frac_before_{b}"] = _f(st["neg_fraction_before"])
        r[f"neg_frac_after_{b}"] = _f(st["neg_fraction_after"])
        r[f"n_negative_after_{b}"] = int(st["n_negative_after"])
        if b in L.SUBTRACT_BANDS:
            bkg_ok_sub &= bool(k["1p5"]["sufficient"])
            if st["n_negative_after"] > 0:
                neg_any_sub = True
        if np.isfinite(st["peak_offset_arcsec"]) and st["peak_offset_arcsec"] > L.PEAK_FLAG_ARCSEC:
            peak_any = True
    r["n_bands_filled"] = int(n_bands_filled)
    r["max_filled_frac"] = _f(max_fill)
    r["fill_gt5pct_any"] = bool(any_gt5)
    r["background_ok_70_160"] = bool(bkg_ok_sub)
    r["flag_negative_after_subtraction_70_160"] = bool(neg_any_sub)
    p350 = prod["stats"][350]["peak_offset_arcsec"]
    r["flag_peak_gt15_350"] = bool(np.isfinite(p350) and p350 > L.PEAK_FLAG_ARCSEC)
    r["flag_peak_gt15_any_band"] = bool(peak_any)
    r["flag_other_parents_in_field"] = bool(prod["n_centres_in_field"] > 0)
    return r


@dataclass
class BuildContext:
    parents: pd.DataFrame
    pidx: pd.DataFrame
    row_of: Dict[int, int]
    index: dict
    store: object
    ext_store: object
    shas: Dict[str, str]
    build_id: str
    out_dir: Path


def make_context(cache_dir: Path, out_dir: Path, max_open: int = 8, shas: Optional[dict] = None) -> BuildContext:
    parents = L.load_parents()
    index = L.load_v1().make_tile_index()
    if not L.tiles_share_frame(index):
        raise SystemExit("tile WCS frames differ; the shared-frame shortcut does not apply")
    shas = shas or policy_hashes()
    return BuildContext(parents=parents, pidx=parents.set_index("clump_id"),
                        row_of={int(c): i for i, c in enumerate(parents.clump_id.to_numpy())},
                        index=index, store=L.TileStore(cache_dir, max_open=max_open),
                        ext_store=O.ExteriorStore(cache_dir), shas=shas, build_id=code_fingerprint(),
                        out_dir=Path(out_dir))


def fits_path(out_dir: Path, cid: int) -> Path:
    return Path(out_dir) / "cutouts" / f"clump_{int(cid):05d}.fits"


def rel_cutout(cid: int) -> str:
    return f"outputs/cutouts/clump_{int(cid):05d}.fits"


def build_one(ctx: BuildContext, cid: int, support: Tuple[float, float, float, float],
              path: Optional[Path] = None) -> dict:
    """Build the clump product, write its FITS (atomic) and return the manifest row (a dict)."""
    prow = ctx.pidx.loc[int(cid)]
    row = {"clump_id": int(cid), "pmw_glon_deg": float(prow.pmw_glon_deg), "pmw_glat_deg": float(prow.pmw_glat_deg),
           "FWHMA": float(prow.FWHMA), "FWHMB": float(prow.FWHMB), "PA": float(prow.PA)}
    prod = O.build_clump_product_b(row, ctx.parents, ctx.index, ctx.store, ctx.ext_store)
    section = L.assign_section(row["pmw_glon_deg"])
    sect_pass = L.support_within_section(section, support[0], support[1])
    flags = {b: band_flags(prod["binfo"][b]) for b in BANDS}
    inc = inclusion(flags, sect_pass)
    conv = {b: BP.pacs_factor(prod["bands"][b].tile or ctx.index[b][0]) for b in L.SUBTRACT_BANDS}
    path = Path(path) if path is not None else fits_path(ctx.out_dir, cid)
    write_v2_fits(prod, path, ctx.shas, ctx.build_id, inc, section, sect_pass, BP.ORIG_UNITS, conv)
    ah = L.array_hash([prod["bands"][b].img for b in BANDS])
    return manifest_row(prod, inc, section, support, sect_pass, rel_cutout(cid), ctx.row_of[int(cid)], ah)


# ----------------------------------------------------------------------------
# Small shared helpers
# ----------------------------------------------------------------------------
def log_line(fh, msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    if fh is not None:
        fh.write(line + "\n")
        fh.flush()
        try:
            os.fsync(fh.fileno())
        except OSError:
            pass


def read_jsonl(path: Path) -> Dict[int, dict]:
    """Rows of an append-only JSONL file keyed by clump_id (last wins).  A torn final line is ignored."""
    rows: Dict[int, dict] = {}
    path = Path(path)
    if not path.exists():
        return rows
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows[int(r["clump_id"])] = r
    return rows


def atomic_write_json(path: Path, obj) -> None:
    O.atomic_write_text(path, json.dumps(obj, indent=2, default=O.json_default) + "\n")


def sha256_file(path: Path) -> str:
    return L.sha256_file(Path(path))

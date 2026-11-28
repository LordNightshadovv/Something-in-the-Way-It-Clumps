#!/usr/bin/env python3
"""PATCHED COPY (remediation S4, 2026-11-28) of Runs/2026-11-27_image_cutouts_v2/scripts/run_checks_v2.py.

Differences from the original (the original is SHA-256 recorded in that run's outputs/provenance.json and is NOT edited):
  * Check #19 ``inclusion_rederived``: the edge / interior split of the invalid pixels is re-derived from the source-map validity
    and the pixel geometry (``check19_independent``: own connected-component labelling and own stencil test, coordinates through
    ``tile.wcs.world_to_pixel`` on a SkyCoord grid) instead of trusting the builder's header cards ``NEDGE`` / ``NINTER``.
    INCL_A / INCL_B / INCL_C and SAMPLE are re-derived from the independent counts; the cards are compared with the independent
    counts, every disagreement fails the check, and the totals are reported in
    ``checks.inclusion_rederived.independent_vs_header_cards``.
  * ``--out-dir`` is only READ (manifest, cutouts, arrays).  Results (automatic_checks*.json, flag_clumps.csv, log) go to the required
    ``--results-dir``, which must be outside the original run directory, so the frozen outputs are never overwritten.
  * ``--sections train validation`` restricts the run to those clumps and skips the flag block (which reads every pixel array,
    test rows included); the default (all sections) behaves as the original.
  * ``cutouts_v2_lib`` and the libraries below it are imported unmodified from the original scripts directory.
  Everything else (the other 19 checks, the flags, the thresholds) is unchanged.

Original docstring:
Step 6a: automatic checks of spec v1 s10 over ALL 17,596 cutouts (builder side; not the independent check).

Adapted from ``Runs/2026-11-25_image_cutout_pilot_v1/scripts/run_checks.py`` (same 20 checks, same independent bilinear
formula) with these changes: it runs over every clump, in parallel (``--workers``, default 4); the bilinear spot check is
batched (25 valid pixels per band, ``tile.wcs.world_to_pixel`` on a SkyCoord array: a coordinate path different from the
builder's) and the relative error is measured against the size of the interpolated inputs (sum of weight x |value|, v1.1 C);
three checks are added (inclusion flags A/B/C re-derived from the stored masks, section/support re-derived from the parent
table, manifest-header agreement for the new cards).

Checks (all clumps): file opens; 13 HDUs, 50 x 50, dtypes; identical WCS in every image HDU; centre within 0.01"; orientation;
3" pixel scale and 150" edges; units MJy/sr; mask == isfinite, invalid = NaN never zero; one source map per band and equal to
the manifest; re-sampling ONLY that map reproduces every stored pixel and mask; independent-formula 25-pixel spot check per
band; array-hash duplicates (clump and band level); FITS CHECKSUM/DATASUM; ELLIPSE and BKGMASK re-derived; header/manifest/
parent-table consistency; policy hashes; not empty; inclusion flags A/B/C and reasons re-derived; section and support re-derived.
Flags (reported, nobody excluded): negative pixel after subtraction; brightest pixel > 15" from the centre; extreme brightness
(threshold fitted on TRAINING clumps of sample B only); other parents in the field; more than 5 % of a band filled.

Test partition: the test clumps are checked and counted like the others.  Pixels of test clumps are read only to run the
checks; nothing is displayed, summarised or used for a threshold.  The extreme-brightness threshold uses training clumps only.
Writes ``outputs/automatic_checks.json`` and ``outputs/flag_clumps.csv`` (one row per flagged clump id; no pixel values).
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
import warnings
from pathlib import Path

sys.dont_write_bytecode = True
ORIGINAL_SCRIPTS = Path(__file__).resolve().parents[4] / "Runs" / "2026-11-27_image_cutouts_v2" / "scripts"
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(ORIGINAL_SCRIPTS))                 # cutouts_v2_lib and below, unmodified
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

import cutouts_v2_lib as C
import check19_independent as K19

L, O = C.L, C.O
BANDS = C.BANDS
WCS_KEYS = ["WCSAXES", "CRPIX1", "CRPIX2", "CDELT1", "CDELT2", "CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2",
            "LONPOLE", "LATPOLE", "CUNIT1", "CUNIT2"]
CHECK_DESC = {
    "file_opens": "FITS file opens without error",
    "structure": "13 named HDUs; 50x50; B float32, masks/ELLIPSE/BKGMASK uint8 with values in {0,1}",
    "wcs_identical": "identical WCS keywords and identical pixel->sky arrays in every image extension",
    "centre_001arcsec": "pixel (24.5,24.5) is within 0.01 arcsec of the catalogue PMW position",
    "orientation": "GLON/GLAT-TAN, CDELT1<0, CDELT2>0 (north up, west right); l falls and b rises across the grid",
    "pixel_scale_3arcsec": "adjacent pixel centres 3.0 arcsec apart; opposite pixel edges 150 arcsec apart",
    "units_mjy_sr": "BUNIT == MJy/sr in all five band images",
    "mask_equals_finite": "M_b == isfinite(B_b) exactly; invalid pixels are NaN, never zero",
    "single_source_map": "one source map recorded per band (NSRCMAP==1) equal to the manifest, of the right band",
    "single_map_reproduces_pixels": "re-sampling ONLY the recorded map reproduces every stored pixel and mask (no other map contributed)",
    "spot_resample_independent_formula": "25 valid pixels per band equal an independent manual bilinear sample of the raw recorded map (error vs size of the interpolated inputs < 1e-5)",
    "array_hash_duplicates": "no two clumps (or two band arrays with data) share an array hash",
    "fits_checksums": "CHECKSUM and DATASUM verify in every HDU",
    "ellipse_rederived": "ELLIPSE equals the FWHM ellipse recomputed from header A, B, PA",
    "bkgmask_rederived": "BKGMASK equals the 1.5x target/other-parent geometry recomputed from the full parent table",
    "metadata_consistent": "header centre/FWHM/PA equal the parent table; header and manifest agree (status, maps, counts, background, flags, reasons)",
    "policy_sha256": "header POLSHA / POLSHA11 / POLSHA12 equal the current sha256 of the three policy files; v1 and v1.1 equal the frozen hashes",
    "not_empty": "every band has non-constant, non-zero finite data",
    "inclusion_rederived": "INCL_A / INCL_B / INCL_C, SAMPLE and nesting A<=B<=C re-derived from the stored masks, ELLIPSE and INDEPENDENTLY re-derived edge/interior counts (source validity + geometry); the NEDGE/NINTER cards are compared with them, not trusted",
    "section_support_rederived": "SECTION and SECTPASS re-derived from the parent table (centre rule; 150 arcsec + 29.7 arcsec guard support inside the section)",
}

_G = {}


def _init(cache_dir: str, out_dir: str) -> None:
    warnings.filterwarnings("ignore")
    parents = L.load_parents()
    index = L.load_v1().make_tile_index()
    man = pd.read_csv(Path(out_dir) / "cutout_manifest.csv", float_precision="round_trip").set_index("clump_id")
    _G.update(parents=parents, pidx=parents.set_index("clump_id"), index=index,
              tiles={t.image_path.name: t for b in BANDS for t in index[b]},
              store=L.TileStore(Path(cache_dir), max_open=6), man=man, out=Path(out_dir),
              shas=C.policy_hashes(check=False), raw={}, w0=None)


def manual_bilinear_scaled(raw: np.ndarray, px: float, py: float):
    """Independent bilinear interpolation (not scipy).  Returns (value, size of the interpolated inputs).  Corners with weight
    < 1e-6 that are non-finite or outside the array are ignored and the weights renormalised (the builder's validity rule); one
    with larger weight gives NaN."""
    ny, nx = raw.shape
    x0, y0 = int(math.floor(px)), int(math.floor(py))
    fx, fy = px - x0, py - y0
    v = wsum = size = 0.0
    for dy, wy in ((0, 1 - fy), (1, fy)):
        for dx, wx in ((0, 1 - fx), (1, fx)):
            w = wx * wy
            if w == 0.0:
                continue
            xx, yy = x0 + dx, y0 + dy
            val = float(raw[yy, xx]) if (0 <= xx < nx and 0 <= yy < ny) else float("nan")
            if not math.isfinite(val):
                if w >= 1e-6:
                    return float("nan"), float("nan")
                continue
            v += w * val
            size += w * abs(val)
            wsum += w
    return (v / wsum, size / wsum) if wsum > 0 else (float("nan"), float("nan"))


def raw_tile(tile):
    cache = _G["raw"]
    key = tile.image_path.name
    if key not in cache:
        if len(cache) >= 3:
            cache.pop(next(iter(cache)))
        cache[key] = L._read_raw(tile)
    return cache[key]


def check_one(cid: int, sb_row: tuple) -> dict:
    """All per-clump checks.  Returns {"ok": {name: bool}, "why": {name: str}, "hash": ..., "band_hash": ..., "err": float}."""
    G = _G
    out_ok, why = {}, {}

    def rec(name, ok, msg=""):
        out_ok[name] = bool(ok)
        if not ok:
            why[name] = str(msg)[:300]

    p = G["pidx"].loc[cid]
    m = G["man"].loc[cid]
    path = C.fits_path(G["out"], cid)
    try:
        hd = fits.open(path, memmap=False, checksum=False)
    except Exception as e:  # noqa: BLE001
        return {"ok": {"file_opens": False}, "why": {"file_opens": repr(e)}, "hash": None, "band_hash": {}, "err": float("nan")}
    rec("file_opens", True)
    res = {"ok": out_ok, "why": why, "hash": None, "band_hash": {}, "err": 0.0}
    with hd:
        names = [h.name for h in hd]
        s_ok = names == C.EXT_NAMES
        if s_ok:
            for h in hd[1:]:
                d = h.data
                isb = h.name in [f"B{b}" for b in BANDS]
                if d.shape != (50, 50):
                    s_ok = False
                if isb and not (d.dtype.kind == "f" and d.dtype.itemsize == 4):
                    s_ok = False
                if not isb and not (d.dtype.kind == "u" and d.dtype.itemsize == 1 and set(np.unique(d).tolist()) <= {0, 1}):
                    s_ok = False
        rec("structure", s_ok, f"names={names}")
        if not s_ok:
            return res
        hh = hd[0].header
        ref = {k: hd["B350"].header[k] for k in WCS_KEYS}
        same_keys = all({k: h.header[k] for k in WCS_KEYS} == ref for h in hd[1:])
        xs, ys = np.meshgrid(np.arange(50.0), np.arange(50.0))
        w0 = WCS(hd["B350"].header)
        l0, b0 = w0.pixel_to_world_values(xs, ys)
        same_arr = True
        for h in hd[1:]:
            l1, b1 = WCS(h.header).pixel_to_world_values(xs, ys)
            same_arr &= bool(np.array_equal(l0, l1) and np.array_equal(b0, b1))
        rec("wcs_identical", same_keys and same_arr)
        lc, bc = w0.pixel_to_world_values(24.5, 24.5)
        sep = SkyCoord(l=lc * u.deg, b=bc * u.deg, frame="galactic").separation(
            SkyCoord(l=p.pmw_glon_deg * u.deg, b=p.pmw_glat_deg * u.deg, frame="galactic")).arcsec
        rec("centre_001arcsec", sep < 0.01, f"sep={sep}")
        hdr = hd["B350"].header
        orient = (hdr["CTYPE1"] == "GLON-TAN" and hdr["CTYPE2"] == "GLAT-TAN" and hdr["CDELT1"] < 0 < hdr["CDELT2"]
                  and l0[24, 0] > l0[24, 49] and b0[49, 24] > b0[0, 24])
        rec("orientation", bool(orient))

        def sky(x, y):
            return SkyCoord(*(np.asarray(v) * u.deg for v in w0.pixel_to_world_values(x, y)), frame="galactic")

        a_ = sky(24.5, 24.5)
        s1, s2 = a_.separation(sky(25.5, 24.5)).arcsec, a_.separation(sky(24.5, 25.5)).arcsec
        sx_, sy_ = sky(-0.5, 24.5).separation(sky(49.5, 24.5)).arcsec, sky(24.5, -0.5).separation(sky(24.5, 49.5)).arcsec
        rec("pixel_scale_3arcsec", abs(s1 - 3) < 2e-3 and abs(s2 - 3) < 2e-3 and abs(sx_ - 150) < 3e-3 and abs(sy_ - 150) < 3e-3,
            f"{s1:.5f} {s2:.5f} {sx_:.4f} {sy_:.4f}")
        rec("units_mjy_sr", all(hd[f"B{b}"].header["BUNIT"] == "MJy/sr" for b in BANDS))
        mf = nz = True
        for b in BANDS:
            img, msk = hd[f"B{b}"].data, hd[f"M{b}"].data
            mf &= bool(np.array_equal(msk.astype(bool), np.isfinite(img)))
            nz &= bool(np.all(np.isnan(img[msk == 0])))
        rec("mask_equals_finite", mf and nz)
        # ---- single source map, reproduction, spot check ----
        src_ok = repro_ok = spot_ok = True
        w_src, w_rep, w_spot = [], [], []
        lg, bg = L.grid_lonlat(WCS(hd["B350"].header))
        ra, dec = L.galactic_to_tile_frame(lg, bg, G["index"][70][0])
        sky_all = SkyCoord(l=lg * u.deg, b=bg * u.deg, frame="galactic")
        rng = np.random.default_rng([C.SEED_SHEETS, cid])
        for b in BANDS:
            h = hd[f"B{b}"].header
            nsrc, name = h["NSRCMAP"], h["SRCFILE"]
            if not (nsrc == 1 and name == m[f"map_{b}"] and name in G["tiles"]):
                src_ok = False
                w_src.append(f"{b}:{nsrc}:{name}:{m[f'map_{b}']}")
                continue
            tile = G["tiles"][name]
            if tile.band != b:
                src_ok = False
                w_src.append(f"{b}:wrong band map {name}")
                continue
            data, valid = G["store"].get(tile)
            px, py = L.tile_pixels(tile, ra, dec)
            img_re, good_re, _ = L.bilinear_sample(data, valid, px, py)
            stored = hd[f"B{b}"].data
            msk = hd[f"M{b}"].data.astype(bool)
            if not (np.array_equal(good_re, msk) and np.array_equal(np.isfinite(img_re), np.isfinite(stored))
                    and np.array_equal(img_re[msk], stored[msk])):
                repro_ok = False
                w_rep.append(str(b))
            if msk.any():
                raw = raw_tile(tile)
                fac = h["CONVFAC"] if b in L.SUBTRACT_BANDS else 1.0
                valid_idx = np.flatnonzero(msk.ravel())
                pick = rng.choice(valid_idx, size=min(25, valid_idx.size), replace=False)
                js, is_ = np.divmod(pick, 50)
                sxs, sys_ = tile.wcs.world_to_pixel(sky_all[js, is_])
                for k in range(len(pick)):
                    ref_v, size = manual_bilinear_scaled(raw, float(sxs[k]), float(sys_[k]))
                    got = float(stored[js[k], is_[k]])
                    scale = size * fac
                    err = abs(got - ref_v * fac) / scale if scale > 0 else abs(got - ref_v * fac)
                    res["err"] = max(res["err"], err if np.isfinite(err) else float("inf"))
                    if not np.isfinite(err) or err > 1e-5:
                        spot_ok = False
                        w_spot.append(f"{b}:({js[k]},{is_[k]}) {got} vs {ref_v * fac}")
                        break
        rec("single_source_map", src_ok, ";".join(w_src))
        rec("single_map_reproduces_pixels", repro_ok, ";".join(w_rep))
        rec("spot_resample_independent_formula", spot_ok, ";".join(w_spot[:3]))
        arrs = [hd[f"B{b}"].data for b in BANDS]
        res["hash"] = L.array_hash(arrs)
        res["band_hash"] = {b: L.array_hash([a]) for b, a in zip(BANDS, arrs) if np.isfinite(a).any()}
        bad = [h.name for h in hd if (h.verify_checksum() != 1 or h.verify_datasum() != 1)]
        rec("fits_checksums", not bad, ",".join(bad))
        dx, dy = L.pixel_offsets()
        ell = L.ellipse_inside(dx, dy, hh["FWHMA"], hh["FWHMB"], hh["PA"], 1.0)
        rec("ellipse_rederived", np.array_equal(ell, hd["ELLIPSE"].data.astype(bool)))
        nb = L.neighbour_table(G["parents"], cid, w0)
        geom = L.background_geometry(dx, dy, (hh["FWHMA"], hh["FWHMB"], hh["PA"]), nb, 1.5, True)
        rec("bkgmask_rederived", np.array_equal(geom, hd["BKGMASK"].data.astype(bool)))
        # ---- metadata ----
        meta_ok = (hh["CLUMPID"] == cid and abs(hh["GLON"] - p.pmw_glon_deg) < 1e-9 and abs(hh["GLAT"] - p.pmw_glat_deg) < 1e-9
                   and abs(hh["FWHMA"] - p.FWHMA) < 1e-9 and abs(hh["FWHMB"] - p.FWHMB) < 1e-9 and abs(hh["PA"] - p.PA) < 1e-9
                   and hh["STATUS"] == m.status and hh["FOV"] == 150.0 and hh["PIXSCALE"] == 3.0
                   and hh["NNBCENT"] == m.n_other_centres_in_field and hh["NNBREACH"] == m.n_other_reaching_field
                   and hh["INCL_A"] == bool(m.incl_A) and hh["INCL_B"] == bool(m.incl_B) and hh["INCL_C"] == bool(m.incl_C)
                   and hh["SAMPLE"] == m["sample"] and hh["REASNA"] == m.reason_A and hh["REASNB"] == m.reason_B
                   and hh["REASNC"] == m.reason_C and hh["SECTION"] == m.section and bool(hh["SECTPASS"]) == bool(m.section_support_pass))
        for b in BANDS:
            bh = hd[f"B{b}"].header
            v, mv = bh.get("BKGVAL"), m[f"bkg_{b}_1p5"]
            meta_ok &= (v is None and pd.isna(mv)) or (v is not None and abs(v - mv) <= 1e-12 * max(1.0, abs(mv)))
            sg, ms = bh.get("BKGSIG"), m[f"bkg_sig_{b}"]
            meta_ok &= (sg is None and pd.isna(ms)) or (sg is not None and abs(sg - ms) <= 1e-12 * max(1.0, abs(ms)))
            meta_ok &= (bh["BANDSTAT"] == m[f"band_status_{b}"] and bh["NINVALID"] == m[f"n_invalid_{b}"]
                        and bh["NINVELL"] == m[f"n_invalid_ellipse_{b}"] and bh["NEDGE"] == m[f"n_edge_{b}"]
                        and bh["NINTER"] == m[f"n_interior_{b}"] and bh["MAPRULE"] == m[f"map_rule_{b}"]
                        and bh["NVALID"] == m[f"n_valid_{b}"])
        rec("metadata_consistent", bool(meta_ok))
        shas = G["shas"]
        rec("policy_sha256", (hh["POLSHA"] == shas["v1"] == C.EXPECTED_POLICY_SHA["v1"]
                              and hh["POLSHA11"] == shas["v1_1"] == C.EXPECTED_POLICY_SHA["v1_1"]
                              and hh["POLSHA12"] == shas["v1_2_freeze"]))
        ne = True
        for b in BANDS:
            a = hd[f"B{b}"].data
            fin = a[np.isfinite(a)]
            if fin.size and not (np.nanmax(a) > np.nanmin(a) and np.any(fin != 0)):
                ne = False
        rec("not_empty", ne)
        # ---- inclusion flags re-derived (S4: edge/interior from source validity + geometry, NOT from NEDGE / NINTER) ----
        ell_b = hd["ELLIPSE"].data.astype(bool)
        per_band, card_diffs = [], []
        res["edge_indep"] = {}
        for b in BANDS:
            msk = hd[f"M{b}"].data.astype(bool)
            bh = hd[f"B{b}"].header
            n_inv = int((~msk).sum())
            n_inv_ell = int((~msk & ell_b).sum())
            ok_cards = (bh["NINVALID"] == n_inv and bh["NINVELL"] == n_inv_ell and bh["NVALID"] == int(msk.sum())
                        and bh["NEDGE"] + bh["NINTER"] == n_inv)
            if not ok_cards:
                rec("inclusion_rederived", False, f"band {b} cards disagree with masks")
            counts = {"n_valid": int(msk.sum()), "n_invalid": n_inv, "n_invalid_ellipse": n_inv_ell, "n_edge": 0, "n_interior": n_inv}
            if msk.any() and n_inv:
                tile = G["tiles"].get(bh.get("SRCFILE"))
                if tile is None or bh["NSRCMAP"] != 1:
                    rec("inclusion_rederived", False, f"band {b}: source map {bh.get('SRCFILE')} unavailable for the independent edge derivation")
                else:
                    _, src_valid = G["store"].get(tile)
                    pxi, pyi = tile.wcs.world_to_pixel(sky_all)             # coordinate path of the spot check, not tile_pixels
                    r = K19.classify_grid(pxi, pyi, src_valid > 0.5)
                    counts["n_edge"] = int((r["edge"] & ~msk).sum())
                    counts["n_interior"] = int((r["interior"] & ~msk).sum())
                    res["edge_indep"][b] = [counts["n_edge"], counts["n_interior"], int(bh["NEDGE"]), int(bh["NINTER"])]
                    if (counts["n_edge"], counts["n_interior"]) != (int(bh["NEDGE"]), int(bh["NINTER"])):
                        card_diffs.append(f"{b}:indep({counts['n_edge']},{counts['n_interior']})!=cards({bh['NEDGE']},{bh['NINTER']})")
            per_band.append(counts)
        flags_ind = K19.inclusion_flags(per_band, bool(hh["SECTPASS"]))
        incl_ok, incl_msg = K19.compare_with_header(flags_ind, {"INCL_A": hh["INCL_A"], "INCL_B": hh["INCL_B"], "INCL_C": hh["INCL_C"],
                                                                "SAMPLE": hh["SAMPLE"]})
        if card_diffs:
            incl_ok = False
            incl_msg += " | NEDGE/NINTER cards differ from the independent derivation: " + ";".join(card_diffs)
        if "inclusion_rederived" not in out_ok:
            rec("inclusion_rederived", incl_ok, incl_msg)
        # ---- section and support ----
        section = L.assign_section(float(p.pmw_glon_deg))
        support_ok = L.support_within_section(section, sb_row[0], sb_row[1])
        man_b = (abs(m.support_glon_min - sb_row[0]) == 0 and abs(m.support_glon_max - sb_row[1]) == 0
                 and abs(m.support_glat_min - sb_row[2]) == 0 and abs(m.support_glat_max - sb_row[3]) == 0)
        rec("section_support_rederived", hh["SECTION"] == section and bool(hh["SECTPASS"]) == support_ok and man_b,
            f"{hh['SECTION']} {section} {hh['SECTPASS']} {support_ok} {man_b}")
    return res


def _check_chunk(cids: list) -> list:
    pidx = _G["pidx"]
    sb = L.support_bounds(pidx.loc[cids, "pmw_glon_deg"].to_numpy(float), pidx.loc[cids, "pmw_glat_deg"].to_numpy(float))
    return [(cid, check_one(cid, (float(sb[0][k]), float(sb[1][k]), float(sb[2][k]), float(sb[3][k]))))
            for k, cid in enumerate(cids)]


# ----------------------------------------------------------------------------
# Flags from the consolidated arrays (vectorised; independent of the builder's flag columns)
# ----------------------------------------------------------------------------
def flags_from_arrays(out: Path, man: pd.DataFrame, index: pd.DataFrame) -> tuple:
    arr = out / "arrays"
    raw = np.load(arr / "raw_bands.npy", mmap_mode="r")
    val = np.load(arr / "valid.npy", mmap_mode="r")
    bkg = np.load(arr / "background.npy")
    n = len(man)
    peak_off = np.full((n, 5), np.nan)
    peak_val = np.full((n, 5), np.nan)
    neg_after = np.zeros((n, 5), int)
    for s in range(0, n, 500):
        r = np.asarray(raw[s:s + 500], dtype=np.float64)
        v = np.asarray(val[s:s + 500]).astype(bool)
        flat = np.where(v, r, -np.inf).reshape(r.shape[0], 5, -1)
        am = flat.argmax(axis=2)
        jj, ii = np.divmod(am, 50)
        peak_off[s:s + 500] = np.hypot(ii - 24.5, jj - 24.5) * 3.0
        peak_val[s:s + 500] = flat.max(axis=2)
        for j, b in enumerate(BANDS):
            bk = bkg[s:s + 500, j].astype(np.float64)[:, None, None]
            x = r[:, j] - bk
            neg_after[s:s + 500, j] = ((x < 0) & v[:, j]).sum(axis=(1, 2))
    return peak_off, peak_val, neg_after, bkg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=C.RUN / "outputs", help="outputs of the build (READ only)")
    ap.add_argument("--results-dir", type=Path, required=True, help="where automatic_checks*.json etc. are written (outside the original run)")
    ap.add_argument("--sections", nargs="+", choices=["train", "validation", "test"], default=None,
                    help="restrict to these sections (default all); a restricted run skips the flag block (it reads every pixel array)")
    ap.add_argument("--cache-dir", type=Path, default=Path(__file__).resolve().parents[2] / "outputs" / "check19_cache",
                    help="valid_<tile>.npz source-validity caches (default: outputs/check19_cache of this run; see check19_cache.py). "
                         "A missing file would be computed from the raw maps AND WRITTEN into this directory (original TileStore behaviour)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=40)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tests-log", type=Path, default=None, help="pytest log to attach (outputs/tests.log)")
    args = ap.parse_args()
    out = args.out_dir
    results_dir = args.results_dir
    if results_dir.resolve().is_relative_to(C.RUN.resolve()):
        raise SystemExit(f"refusing to write results inside the original run directory {C.RUN}")
    results_dir.mkdir(parents=True, exist_ok=True)
    logf = open(results_dir / "run_checks.log", "a")
    log = lambda m: C.log_line(logf, m)  # noqa: E731
    t0 = time.time()
    man = pd.read_csv(out / "cutout_manifest.csv", float_precision="round_trip")
    index = pd.read_csv(out / "arrays" / "index.csv")
    restricted = args.sections is not None and set(args.sections) != {"train", "validation", "test"}
    man_sel = man[man.section.isin(args.sections)] if args.sections else man
    order = man_sel.sort_values(["pmw_glon_deg", "clump_id"]).clump_id.astype(int).tolist()
    if args.limit:
        order = order[: args.limit]
    chunks = [order[i:i + args.chunk] for i in range(0, len(order), args.chunk)]
    results = {}
    ctx = mp.get_context("spawn")
    log(f"checking {len(order)} cutouts with {args.workers} workers")
    with ctx.Pool(args.workers, initializer=_init, initargs=(str(args.cache_dir), str(out))) as pool:
        for i, res in enumerate(pool.imap_unordered(_check_chunk, chunks), 1):
            for cid, r in res:
                results[cid] = r
            if i % 25 == 0 or i == len(chunks):
                log(f"  {i}/{len(chunks)} chunks")
    # aggregate
    names = list(CHECK_DESC)
    fails = {n: {} for n in names}
    npass = {n: 0 for n in names}
    max_err = 0.0
    dup_clump, dup_band = {}, {}
    for cid, r in results.items():
        for n in names:
            if n == "array_hash_duplicates":
                continue
            ok = r["ok"].get(n)
            if ok is None:
                if r["ok"].get("file_opens") is False or r["ok"].get("structure") is False:
                    fails[n][cid] = "prior failure"
                else:
                    fails[n][cid] = "check not run"
            elif ok:
                npass[n] += 1
            else:
                fails[n][cid] = r["why"].get(n, "")
        max_err = max(max_err, r["err"] if np.isfinite(r["err"]) else float("inf"))
        if r["hash"] is not None:
            dup_clump.setdefault(r["hash"], []).append(cid)
        for b, h in r["band_hash"].items():
            dup_band.setdefault((b, h), []).append(cid)
    dc = [v for v in dup_clump.values() if len(v) > 1]
    db = {f"{b}:{h[:12]}": v for (b, h), v in dup_band.items() if len(v) > 1}
    dup_members = {c for v in dc for c in v} | {c for v in db.values() for c in v}
    for cid in results:
        if cid in dup_members:
            fails["array_hash_duplicates"][cid] = "duplicate array hash"
        else:
            npass["array_hash_duplicates"] += 1
    # builder hash equals recomputed hash
    hash_mismatch = [int(c) for c in results if results[c]["hash"] is not None
                     and results[c]["hash"] != man.set_index("clump_id").loc[c, "array_hash"]]
    checks = {n: {"description": CHECK_DESC[n], "n_pass": npass[n], "n_fail": len(fails[n]), "passed": len(fails[n]) == 0,
                  "failures": {str(k): v for k, v in sorted(fails[n].items())}} for n in names}
    cmp_ = {"n_clump_bands_independently_derived": 0, "NEDGE_differs": 0, "NINTER_differs": 0}
    for r in results.values():
        for ne, ni, he, hi in r.get("edge_indep", {}).values():
            cmp_["n_clump_bands_independently_derived"] += 1
            cmp_["NEDGE_differs"] += int(ne != he)
            cmp_["NINTER_differs"] += int(ni != hi)
    checks["inclusion_rederived"]["independent_vs_header_cards"] = cmp_
    checks["spot_resample_independent_formula"]["max_relative_error_seen"] = max_err
    checks["spot_resample_independent_formula"]["pixels_per_band"] = 25
    checks["spot_resample_independent_formula"]["pixels_checked"] = int(25 * 5 * len(results))
    checks["array_hash_duplicates"].update({"duplicate_clump_groups": dc, "duplicate_band_groups": db,
                                            "n_distinct_clump_hashes": len(dup_clump),
                                            "builder_hash_differs_from_recomputed": hash_mismatch})
    # flags -------------------------------------------------------------------------------------------------
    if restricted:
        log("restricted run: flag block skipped (it reads every pixel array, test rows included)")
        res_r = {"title": "Automatic checks (PATCHED; restricted to sections " + ",".join(args.sections) + "); builder-side; not the independent check",
                 "overall_pass": bool(all(v["passed"] for v in checks.values())), "n_clumps_checked": len(results),
                 "sections": args.sections, "build_id": C.code_fingerprint(), "policy_sha256": C.policy_hashes(), "checks": checks,
                 "flags": "skipped (restricted run)", "elapsed_seconds": round(time.time() - t0, 1)}
        C.atomic_write_json(results_dir / "automatic_checks_restricted.json", res_r)
        log(f"overall_pass={res_r['overall_pass']}; checks: " + ", ".join(f"{k}={v['n_pass']}/{v['n_pass'] + v['n_fail']}" for k, v in checks.items()))
        logf.close()
        return
    log("flags from the consolidated arrays")
    peak_off, peak_val, neg_after, bkg = flags_from_arrays(out, man, index)
    sec = man.section.to_numpy()
    incl = {S: man[f"incl_{S}"].to_numpy() for S in C.SAMPLES}
    train_B = (sec == "train") & incl["B"]
    thr = {}
    ext = np.zeros(len(man), bool)
    for j, b in enumerate(BANDS):
        pv = peak_val[train_B, j]
        lp = np.log10(pv[pv > 0])
        med = float(np.median(lp))
        sig = float(1.4826 * np.median(np.abs(lp - med)))
        thr[b] = {"log10_threshold": med + 4 * sig, "threshold_MJy_sr": float(10 ** (med + 4 * sig)),
                  "median_log10": med, "mad_sigma_log10": sig, "n_training_clumps_B": int(pv.size)}
        ext |= np.log10(np.where(peak_val[:, j] > 0, peak_val[:, j], np.nan)) > med + 4 * sig
    neg_sub = (neg_after[:, :2] > 0).any(axis=1)
    peak350 = peak_off[:, BANDS.index(350)] > L.PEAK_FLAG_ARCSEC
    peak_any = (peak_off > L.PEAK_FLAG_ARCSEC).any(axis=1)
    other = man.n_other_centres_in_field.to_numpy() > 0
    fill5 = man.fill_gt5pct_any.to_numpy()
    bkg_bad = ~man.background_ok_70_160.to_numpy()
    flag_arrays = {"negative_pixel_after_subtraction_70_160": neg_sub, "peak_gt_15arcsec_from_centre_350um": peak350,
                   "peak_gt_15arcsec_from_centre_any_band": peak_any, "extreme_brightness": ext,
                   "other_parents_in_field": other, "band_filled_gt_5pct": fill5, "background_insufficient_70_160": bkg_bad}
    # agreement with the builder's own flag columns
    agree = {"negative_pixel_after_subtraction_70_160": int((neg_sub != man.flag_negative_after_subtraction_70_160.to_numpy()).sum()),
             "peak_gt_15arcsec_from_centre_350um": int((peak350 != man.flag_peak_gt15_350.to_numpy()).sum()),
             "peak_gt_15arcsec_from_centre_any_band": int((peak_any != man.flag_peak_gt15_any_band.to_numpy()).sum()),
             "other_parents_in_field": int((other != man.flag_other_parents_in_field.to_numpy()).sum())}
    fl = {}
    for name, a in flag_arrays.items():
        tab = {}
        for S in ("all",) + C.SAMPLES:
            sel = np.ones(len(man), bool) if S == "all" else incl[S]
            tab[S] = {s: int((a & sel & (sec == s)).sum()) for s in ("train", "validation", "test")}
            tab[S]["total"] = int((a & sel).sum())
        fl[name] = tab
    fl["extreme_brightness_definition"] = {
        "rule": "band peak (unsubtracted valid maximum) > median + 4 x 1.4826 MAD of log10(peak) over the TRAINING clumps of sample B "
                "(placeholder: the spec gives no threshold; fitted without validation or test pixels)", "per_band": thr}
    fl["builder_vs_array_flag_disagreements"] = agree
    flagged_any = np.zeros(len(man), bool)
    for name in ("extreme_brightness", "band_filled_gt_5pct", "background_insufficient_70_160"):
        flagged_any |= flag_arrays[name]
    fc = pd.DataFrame({"clump_id": man.clump_id, "section": man.section, "sample": man["sample"],
                       **{k: v for k, v in flag_arrays.items()}})
    fc = fc[fc[list(flag_arrays)].any(axis=1)]
    fc.to_csv(results_dir / "flag_clumps.csv", index=False)
    # fit / pass summary ------------------------------------------------------------------------------------
    info = {"n_files_checked": len(results), "sample_counts_all_parents": {S: int(incl[S].sum()) for S in C.SAMPLES},
            "by_section_and_sample": {s: {"n": int((sec == s).sum()), **{S: int((incl[S] & (sec == s)).sum()) for S in C.SAMPLES}}
                                      for s in ("validation", "train", "test")},
            "status_counts": man.status.value_counts().to_dict(),
            "background_insufficient_clumps_70_160": int(bkg_bad.sum()),
            "workers": args.workers}
    required = all(v["passed"] for v in checks.values()) and len(results) == (17596 if not args.limit else len(order))
    res_all = {"title": "Automatic checks, full image-cutout build (builder-side; not the independent check)",
               "overall_pass": bool(required), "n_clumps_checked": len(results), "build_id": C.code_fingerprint(),
               "policy_sha256": C.policy_hashes(), "checks": checks, "flags": fl, "info": info,
               "elapsed_seconds": round(time.time() - t0, 1)}
    C.atomic_write_json(results_dir / "automatic_checks.json", res_all)
    log(f"overall_pass={required}; checks: " + ", ".join(f"{k}={v['n_pass']}/{v['n_pass'] + v['n_fail']}" for k, v in checks.items()))
    log(f"max relative error of the independent spot check: {max_err:.3g}")
    logf.close()


if __name__ == "__main__":
    main()

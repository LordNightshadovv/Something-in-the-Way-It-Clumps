#!/usr/bin/env python3
"""Automatic checks of the pilot cutouts (spec s.10 'Automatic, every clump') and of the
pilot-level conditions that can be tested by code.  Writes ``outputs/automatic_checks.json``.

This is the builder-side check.  It is NOT the independent check (spec s.10, >= 64 clumps
recomputed by code that does not import the builder); that is done separately.

Checks (all 100 clumps):
  opens; 13 extensions (B70..B500, M70..M500, ELLIPSE, BKGMASK) 50x50 with float32/uint8 data;
  identical WCS in every image extension; centre within 0.01" of the catalogue position;
  orientation (north up, west right, GLON/GLAT-TAN); units MJy/sr; mask == isfinite exactly and
  invalid pixels NaN (never 0); one source map per band recorded in header and manifest, and the
  band re-derived from that single map reproduces the stored pixels (no pixel from any other
  map); independent-formula bilinear spot check of 25 pixels per band against the source map;
  array-hash duplicates (clump level and band level); FITS CHECKSUM/DATASUM of every HDU;
  ELLIPSE and BKGMASK re-derived from the header geometry and the full parent table; header,
  manifest and parent table agree; spec sha256 matches; no clump with glon >= 47.
Flags (reported, nobody excluded): negative pixel after subtraction (70, 160 um), brightest pixel
more than 15" from the centre, extreme brightness, other parents in the field.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

import cutout_lib as L

EXT_NAMES = (["PRIMARY"] + [f"B{b}" for b in L.BANDS] + [f"M{b}" for b in L.BANDS] + ["ELLIPSE", "BKGMASK"])
WCS_KEYS = ["WCSAXES", "CRPIX1", "CRPIX2", "CDELT1", "CDELT2", "CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2",
            "LONPOLE", "LATPOLE", "CUNIT1", "CUNIT2"]
EXPECTED_SPEC_SHA = "33848d38bd5053d0c08d079dacbad0ffa87180a1aca06ae2728c6e3f9772554e"


class Check:
    def __init__(self, name: str, description: str):
        self.name, self.description = name, description
        self.fail: dict = {}
        self.n_pass = 0
        self.info: dict = {}

    def ok(self, cid, cond: bool, why: str = ""):
        if cond:
            self.n_pass += 1
        else:
            self.fail[int(cid)] = why

    def to_json(self):
        return {"description": self.description, "n_pass": self.n_pass, "n_fail": len(self.fail),
                "passed": len(self.fail) == 0,
                "failures": {str(k): v for k, v in sorted(self.fail.items())}, **self.info}


def manual_bilinear(raw: np.ndarray, px: float, py: float) -> float:
    """Independent bilinear interpolation (not scipy).  Neighbours with weight < 1e-6 that are
    non-finite are ignored and the weights renormalised (the builder's validity rule); a
    non-finite neighbour with larger weight gives NaN."""
    x0, y0 = int(math.floor(px)), int(math.floor(py))
    fx, fy = px - x0, py - y0
    v, wsum = 0.0, 0.0
    for dy, wy in ((0, 1 - fy), (1, fy)):
        for dx, wx in ((0, 1 - fx), (1, fx)):
            w = wx * wy
            if w == 0.0:
                continue
            val = float(raw[y0 + dy, x0 + dx])
            if not math.isfinite(val):
                if w >= 1e-6:
                    return float("nan")
                continue
            v += w * val
            wsum += w
    return v / wsum if wsum > 0 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=L.RUN / "outputs")
    ap.add_argument("--cache-dir", type=Path, default=L.RUN / "cache")
    args = ap.parse_args()
    t0 = time.time()
    out = args.out_dir
    cut_dir = out / "cutouts"
    parents = L.load_parents()
    pidx = parents.set_index("clump_id")
    man = pd.read_csv(out / "pilot_manifest.csv").set_index("clump_id")
    sel = pd.read_csv(out / "pilot_selection.csv").set_index("clump_id")
    index = L.load_v1().make_tile_index()
    tiles_by_name = {t.image_path.name: t for b in L.BANDS for t in index[b]}
    store = L.TileStore(args.cache_dir, max_open=12)
    spec_sha = L.sha256_file(L.SPEC_PATH)

    C = {n: Check(n, d) for n, d in [
        ("file_opens", "FITS file opens without error"),
        ("structure", "13 named HDUs; 50x50; B float32, masks/ELLIPSE/BKGMASK uint8 with values in {0,1}"),
        ("wcs_identical", "identical WCS keywords and identical pixel->sky arrays in every image extension"),
        ("centre_001arcsec", "pixel (24.5,24.5) of every band is within 0.01 arcsec of the catalogue PMW position"),
        ("orientation", "GLON/GLAT-TAN, CDELT1<0, CDELT2>0 (north up, west right); l falls and b rises across the grid"),
        ("pixel_scale_3arcsec", "adjacent pixel centres 3.0 arcsec apart; opposite pixel edges 150 arcsec apart"),
        ("units_mjy_sr", "BUNIT == MJy/sr in all five band images"),
        ("mask_equals_finite", "M_b == isfinite(B_b) exactly; invalid pixels are NaN, never zero"),
        ("single_source_map", "one source map recorded per band (NSRCMAP==1 or 0 with NONE) and equal to the manifest"),
        ("single_map_reproduces_pixels", "re-sampling ONLY the recorded map reproduces every stored pixel and the mask (no other map contributed)"),
        ("spot_resample_independent_formula", "25 random valid pixels per band equal an independent manual bilinear sample of the recorded source map (rel. error < 1e-5)"),
        ("array_hash_duplicates", "no two clumps (or two band arrays with data) share an array hash"),
        ("fits_checksums", "CHECKSUM and DATASUM verify in every HDU"),
        ("ellipse_rederived", "ELLIPSE equals the FWHM ellipse recomputed from header A, B, PA"),
        ("bkgmask_rederived", "BKGMASK equals the 1.5x target/other-parent geometry recomputed from the full parent table"),
        ("metadata_consistent", "header centre/FWHM/PA equal the parent table; header status/background equal the manifest"),
        ("policy_sha256", "header POLSHA equals the current sha256 of Policies/image_cutout_policy_v1.md"),
        ("not_empty", "every band with valid pixels has non-constant, non-zero finite data"),
        ("longitude_limit", "pmw_glon < 47 for every clump (no test-section clump extracted)"),
        ("coverage_all_agrees_with_builder", "whole-sample coverage run (coverage_all.py, a separate code path) gives the same per-band single-map status, field and missing-pixel count as the builder"),
    ]}
    hashes_clump, hashes_band = {}, {}
    per_clump = {}
    rng_master = np.random.default_rng(L.SEED)
    files = sorted(cut_dir.glob("clump_*.fits"))
    for f in files:
        cid = int(f.stem.split("_")[1])
        try:
            hd = fits.open(f, memmap=False, checksum=False)
        except Exception as e:  # noqa: BLE001
            C["file_opens"].ok(cid, False, repr(e))
            continue
        C["file_opens"].ok(cid, True)
        with hd:
            p = pidx.loc[cid]
            m = man.loc[cid]
            names = [h.name for h in hd]
            struct_ok = names == EXT_NAMES
            if struct_ok:
                for h in hd[1:]:
                    d = h.data
                    if d.shape != (50, 50):
                        struct_ok = False
                    is_band = h.name in [f"B{b}" for b in L.BANDS]
                    if is_band and not (d.dtype.kind == "f" and d.dtype.itemsize == 4):
                        struct_ok = False
                    if not is_band and not (d.dtype.kind == "u" and d.dtype.itemsize == 1
                                                           and set(np.unique(d).tolist()) <= {0, 1}):
                        struct_ok = False
            C["structure"].ok(cid, struct_ok, f"names={names}")
            if not struct_ok:
                continue
            # ---- WCS ----
            ref = {k: hd["B350"].header[k] for k in WCS_KEYS}
            same_keys = all({k: h.header[k] for k in WCS_KEYS} == ref for h in hd[1:])
            xs, ys = np.meshgrid(np.arange(50.0), np.arange(50.0))
            w0 = WCS(hd["B350"].header)
            l0, b0 = w0.pixel_to_world_values(xs, ys)
            same_arr = True
            for h in hd[1:]:
                l1, b1 = WCS(h.header).pixel_to_world_values(xs, ys)
                same_arr &= bool(np.array_equal(l0, l1) and np.array_equal(b0, b1))
            C["wcs_identical"].ok(cid, same_keys and same_arr)
            lc, bc = w0.pixel_to_world_values(24.5, 24.5)
            sep = SkyCoord(l=lc * u.deg, b=bc * u.deg, frame="galactic").separation(
                SkyCoord(l=p.pmw_glon_deg * u.deg, b=p.pmw_glat_deg * u.deg, frame="galactic")).arcsec
            C["centre_001arcsec"].ok(cid, sep < 0.01, f"sep={sep}")
            hdr = hd["B350"].header
            orient = (hdr["CTYPE1"] == "GLON-TAN" and hdr["CTYPE2"] == "GLAT-TAN" and hdr["CDELT1"] < 0
                      < hdr["CDELT2"] and l0[24, 0] > l0[24, 49] and b0[49, 24] > b0[0, 24])
            C["orientation"].ok(cid, bool(orient))
            c = lambda x, y: SkyCoord(*(np.asarray(v) * u.deg for v in w0.pixel_to_world_values(x, y)), frame="galactic")
            s_adj = max(c(24.5, 24.5).separation(c(25.5, 24.5)).arcsec, c(24.5, 24.5).separation(c(24.5, 25.5)).arcsec)
            s_adj_min = min(c(24.5, 24.5).separation(c(25.5, 24.5)).arcsec, c(24.5, 24.5).separation(c(24.5, 25.5)).arcsec)
            s_x = c(-0.5, 24.5).separation(c(49.5, 24.5)).arcsec
            s_y = c(24.5, -0.5).separation(c(24.5, 49.5)).arcsec
            C["pixel_scale_3arcsec"].ok(cid, abs(s_adj - 3) < 2e-3 and abs(s_adj_min - 3) < 2e-3
                                        and abs(s_x - 150) < 3e-3 and abs(s_y - 150) < 3e-3,
                                        f"{s_adj_min:.5f} {s_adj:.5f} {s_x:.4f} {s_y:.4f}")
            C["units_mjy_sr"].ok(cid, all(hd[f"B{b}"].header["BUNIT"] == "MJy/sr" for b in L.BANDS))
            # ---- masks ----
            mf, nanzero = True, True
            for b in L.BANDS:
                img, msk = hd[f"B{b}"].data, hd[f"M{b}"].data
                mf &= bool(np.array_equal(msk.astype(bool), np.isfinite(img)))
                nanzero &= bool(np.all(np.isnan(img[msk == 0])))
            C["mask_equals_finite"].ok(cid, mf and nanzero)
            # ---- single source map ----
            src_ok, repro_ok, spot_ok, spot_err = True, True, True, 0.0
            why_src, why_repro, why_spot = [], [], []
            lg, bg = L.grid_lonlat(WCS(hd["B350"].header))
            ra, dec = L.galactic_to_tile_frame(lg, bg, index[70][0])
            sky_all = SkyCoord(l=lg * u.deg, b=bg * u.deg, frame="galactic")
            rng = np.random.default_rng([L.SEED, cid])
            for b in L.BANDS:
                h = hd[f"B{b}"].header
                nsrc, name = h["NSRCMAP"], h["SRCFILE"]
                exp_name = m[f"src_file_{b}"]
                if not ((nsrc == 1 and name == exp_name and name in tiles_by_name) or
                        (nsrc == 0 and name == "NONE" and exp_name == "NONE")):
                    src_ok = False
                    why_src.append(f"{b}:{nsrc}:{name}:{exp_name}")
                if name == "NONE":
                    continue
                tile = tiles_by_name[name]
                if tile.band != b:
                    src_ok = False
                    why_src.append(f"{b}:wrong band map {name}")
                    continue
                data, valid = store.get(tile)
                px, py = L.tile_pixels(tile, ra, dec)
                img_re, good_re, _ = L.bilinear_sample(data, valid, px, py)
                stored = hd[f"B{b}"].data
                msk = hd[f"M{b}"].data.astype(bool)
                if not (np.array_equal(good_re, msk) and np.array_equal(np.isfinite(img_re), np.isfinite(stored))
                        and np.array_equal(img_re[msk], stored[msk])):
                    repro_ok = False
                    why_repro.append(f"{b}")
                # independent manual bilinear spot check from the RAW source map
                if msk.any():
                    raw = L._read_raw(tile)
                    fac = hd[f"B{b}"].header["CONVFAC"] if b in L.SUBTRACT_BANDS else 1.0
                    valid_idx = np.flatnonzero(msk.ravel())
                    pick = rng.choice(valid_idx, size=min(25, valid_idx.size), replace=False)
                    for k in pick:
                        j, i = divmod(int(k), 50)
                        sx, sy = tile.wcs.world_to_pixel(sky_all[j, i])
                        ref_v = manual_bilinear(raw, float(sx), float(sy)) * fac
                        got = float(stored[j, i])
                        err = abs(got - ref_v) / max(abs(ref_v), 1e-30)
                        spot_err = max(spot_err, err)
                        if not np.isfinite(err) or err > 1e-5:
                            spot_ok = False
                            why_spot.append(f"{b}:({j},{i}) {got} vs {ref_v}")
                            break
            C["single_source_map"].ok(cid, src_ok, ";".join(why_src))
            C["single_map_reproduces_pixels"].ok(cid, repro_ok, ";".join(why_repro))
            C["spot_resample_independent_formula"].ok(cid, spot_ok, ";".join(why_spot[:3]))
            C["spot_resample_independent_formula"].info["max_relative_error_seen"] = max(
                C["spot_resample_independent_formula"].info.get("max_relative_error_seen", 0.0), spot_err)
            # ---- hashes ----
            arrs = [hd[f"B{b}"].data for b in L.BANDS]
            hashes_clump[cid] = L.array_hash(arrs)
            for b, a in zip(L.BANDS, arrs):
                if np.isfinite(a).any():
                    hashes_band.setdefault((b, L.array_hash([a])), []).append(cid)
            # ---- checksums ----
            bad = [h.name for h in hd if (h.verify_checksum() != 1 or h.verify_datasum() != 1)]
            C["fits_checksums"].ok(cid, not bad, ",".join(bad))
            # ---- ellipse / bkgmask ----
            dx, dy = L.pixel_offsets()
            hh = hd[0].header
            ell = L.ellipse_inside(dx, dy, hh["FWHMA"], hh["FWHMB"], hh["PA"], 1.0)
            C["ellipse_rederived"].ok(cid, bool(np.array_equal(ell, hd["ELLIPSE"].data.astype(bool))))
            nb = L.neighbour_table(parents, cid, w0)
            geom = L.background_geometry(dx, dy, (hh["FWHMA"], hh["FWHMB"], hh["PA"]), nb, 1.5, True)
            C["bkgmask_rederived"].ok(cid, bool(np.array_equal(geom, hd["BKGMASK"].data.astype(bool))))
            # ---- metadata ----
            meta_ok = (hh["CLUMPID"] == cid and abs(hh["GLON"] - p.pmw_glon_deg) < 1e-9
                       and abs(hh["GLAT"] - p.pmw_glat_deg) < 1e-9 and abs(hh["FWHMA"] - p.FWHMA) < 1e-9
                       and abs(hh["FWHMB"] - p.FWHMB) < 1e-9 and abs(hh["PA"] - p.PA) < 1e-9
                       and hh["STATUS"] == m.status and hh["FOV"] == 150.0 and hh["PIXSCALE"] == 3.0
                       and hh["NNBCENT"] == m.n_other_centres_in_field)
            for b in L.BANDS:
                bh = hd[f"B{b}"].header
                v = bh.get("BKGVAL")
                mv = m[f"bkg_{b}_1p5"]
                meta_ok &= (v is None and (pd.isna(mv))) or (v is not None and abs(v - mv) <= 1e-9 * max(1, abs(mv)))
                meta_ok &= bh["BANDSTAT"] == m[f"band_status_{b}"]
            C["metadata_consistent"].ok(cid, bool(meta_ok))
            C["policy_sha256"].ok(cid, hh["POLSHA"] == spec_sha == EXPECTED_SPEC_SHA)
            ne = True
            for b in L.BANDS:
                a = hd[f"B{b}"].data
                fin = a[np.isfinite(a)]
                if fin.size and not (np.nanmax(a) > np.nanmin(a) and np.any(fin != 0)):
                    ne = False
            C["not_empty"].ok(cid, ne)
            C["longitude_limit"].ok(cid, p.pmw_glon_deg < 47.0)
            per_clump[cid] = {"status": hh["STATUS"]}
    # cross-check against the whole-sample coverage run
    cov_path = out / "single_map_coverage_all.csv"
    if cov_path.exists():
        cov = pd.read_csv(cov_path).set_index("clump_id")
        for cid in man.index:
            r, c = man.loc[cid], cov.loc[cid]
            bad = []
            for b in L.BANDS:
                ok_b = r[f"band_status_{b}"] == "ok"
                if bool(c[f"single_complete_{b}"]) != ok_b:
                    bad.append(f"{b}:single")
                if ok_b and abs(float(c[f"single_field_lon_{b}"]) - float(r[f"src_field_lon_{b}"])) > 1e-9:
                    bad.append(f"{b}:field")
                if bool(c[f"union_complete_{b}"]) != bool(r[f"union_complete_{b}"]):
                    bad.append(f"{b}:union")
                if int(c[f"n_missing_union_{b}"]) != int(r[f"n_missing_everywhere_{b}"]):
                    bad.append(f"{b}:nmissing")
            C["coverage_all_agrees_with_builder"].ok(cid, not bad, ",".join(bad))
    # duplicates
    dup_clump = {}
    for cid, h in hashes_clump.items():
        dup_clump.setdefault(h, []).append(cid)
    dup_c = [v for v in dup_clump.values() if len(v) > 1]
    dup_b = {f"{b}:{h[:12]}": v for (b, h), v in hashes_band.items() if len(v) > 1}
    for cid in hashes_clump:
        C["array_hash_duplicates"].ok(cid, not any(cid in v for v in dup_c) and not any(cid in v for v in dup_b.values()))
    C["array_hash_duplicates"].info["duplicate_clump_groups"] = dup_c
    C["array_hash_duplicates"].info["duplicate_band_groups"] = dup_b
    C["array_hash_duplicates"].info["n_distinct_clump_hashes"] = len(dup_clump)

    # ---------------- flags (no exclusion) ----------------
    m = man.reset_index()
    rep = m[m.group.isin(["train_rep", "val_rep"])]
    extreme = {}
    for b in L.BANDS:
        lp = np.log10(rep[f"peak_value_{b}"].where(rep[f"peak_value_{b}"] > 0).dropna())
        med = float(np.median(lp))
        sig = float(1.4826 * np.median(np.abs(lp - med)))
        thr = med + 4.0 * sig
        pk = m[f"peak_value_{b}"]
        extreme[b] = {"log10_threshold": thr, "threshold_MJy_sr": 10 ** thr,
                      "clump_ids": [int(x) for x in m.clump_id[(pk > 0) & (np.log10(pk.where(pk > 0)) > thr)]]}
    ext_ids = sorted({c for v in extreme.values() for c in v["clump_ids"]})
    flags = {
        "negative_pixel_after_subtraction_70_160": {
            "n": int(m.flag_negative_after_subtraction_70_160.sum()),
            "clump_ids": [int(x) for x in m.clump_id[m.flag_negative_after_subtraction_70_160]],
            "note": "subtraction = 1.5x-mask background of the band; counts only clumps with sufficient background"},
        "peak_gt_15arcsec_from_centre_350um": {"n": int(m.flag_peak_gt15_350.sum()),
                                                "clump_ids": [int(x) for x in m.clump_id[m.flag_peak_gt15_350]]},
        "peak_gt_15arcsec_from_centre_any_band": {"n": int(m.flag_peak_gt15_any_band.sum()),
                                                   "clump_ids": [int(x) for x in m.clump_id[m.flag_peak_gt15_any_band]]},
        "extreme_brightness": {
            "definition": "band peak > median + 4 x 1.4826 MAD of log10(peak) over the 72 representative pilot "
                          "clumps (placeholder: spec gives no threshold)",
            "per_band": extreme, "n_any_band": len(ext_ids), "clump_ids": ext_ids},
        "other_parents_in_field": {"n": int(m.flag_other_parents_in_field.sum()),
                                   "distribution_of_n_other_centres": {str(k): int(v) for k, v in
                                                                      m.n_other_centres_in_field.value_counts().sort_index().items()}},
    }
    # ---------------- informational: validity / status ----------------
    info = {
        "status_counts": m.status.value_counts().to_dict(),
        "band_status_counts": {str(b): m[f"band_status_{b}"].value_counts().to_dict() for b in L.BANDS},
        "in_main_sample": int(m.in_main_sample.sum()),
        "not_all_bands_valid_clump_ids": [int(x) for x in m.clump_id[m.status != "ok"]],
        "explanation": "status 'partial' = pixels missing in every nearby source map (NaN in the source "
                       "images of 250 um [and 70/160/350/500 for clump 22962]); no clump is 'no_single_map' or "
                       "'background_insufficient'. These are reported, not check failures.",
        "section_support_fail": int((~m.section_support_pass).sum()),
        "max_pmw_glon_deg": float(m.pmw_glon_deg.max()),
        "group_counts": m.group.value_counts().to_dict(),
        "n_files": len(files),
    }
    checks = {k: v.to_json() for k, v in C.items()}
    required = all(v["passed"] for v in checks.values()) and len(files) == 100
    res = {"title": "Automatic checks, image-cutout pilot v1 (builder-side; not the independent check)",
           "overall_pass": bool(required), "n_clumps_checked": len(files),
           "policy_sha256": spec_sha, "checks": checks, "flags": flags, "info": info,
           "elapsed_seconds": round(time.time() - t0, 1)}
    (out / "automatic_checks.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({"overall_pass": res["overall_pass"], "n_clumps_checked": len(files),
                      "checks": {k: (v["n_pass"], v["n_fail"]) for k, v in checks.items()},
                      "flags": {k: v.get("n", v.get("n_any_band")) for k, v in flags.items()},
                      "info": {k: info[k] for k in ("status_counts", "in_main_sample")}}, indent=2))


if __name__ == "__main__":
    main()

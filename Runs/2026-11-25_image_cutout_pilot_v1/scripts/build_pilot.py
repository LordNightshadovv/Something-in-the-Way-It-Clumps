#!/usr/bin/env python3
"""Build the 100-clump 150-arcsec Hi-GAL image-cutout pilot (policy v1).

For every clump of ``outputs/pilot_selection.csv`` this writes
``outputs/cutouts/clump_XXXXX.fits`` (unsubtracted float32 B70..B500 on one shared
50x50x3" Galactic TAN grid, uint8 masks M70..M500, ELLIPSE, BKGMASK, checksummed) and
one row of ``outputs/pilot_manifest.csv``.  Each band comes from exactly ONE source map;
maps are never stitched.  Clumps without a complete single map are still written (the
single map with the most valid pixels, NaN elsewhere) with an explicit status.

Reuses the v1 tile index, PACS conversion and sampler conventions
(``Runs/2026-11-15_spatial_datasets_v1/scripts/build_cutouts.py``) through ``cutout_lib``.
Nothing is written outside this run directory except the tile-validity cache, whose
location is given by ``--cache-dir``.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import wcs_to_celestial_frame
from scipy import ndimage as ndi

import cutout_lib as L

ORIG_UNITS = {70: "Jy/pixel", 160: "Jy/pixel", 250: "MJy/sr", 350: "MJy/sr", 500: "MJy/sr"}


def make_index():
    return L.load_v1().make_tile_index()


def pacs_factor(tile) -> float:
    v1 = L.load_v1()
    _, factor, _ = v1.convert_pacs_to_surface_brightness(np.ones((1, 1), np.float32), tile.wcs)
    return float(factor)


def _stats(x: np.ndarray) -> dict:
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"n": 0, "median": np.nan, "p90": np.nan, "max": np.nan}
    return {"n": int(x.size), "median": float(np.median(x)), "p90": float(np.percentile(x, 90)),
            "max": float(x.max())}


_RAW_CACHE: dict = {}


def raw_source(tile):
    """Raw science image (MJy/sr after PACS conversion) and raw coverage for diagnostics."""
    key = L.tile_key(tile)
    if key not in _RAW_CACHE:
        if len(_RAW_CACHE) > 3:
            _RAW_CACHE.clear()
        img = L._read_raw(tile)
        if tile.band in (70, 160):
            img, _, _ = L.load_v1().convert_pacs_to_surface_brightness(img, tile.wcs)
        with fits.open(tile.coverage_path, memmap=False) as hd:
            cov = np.asarray(hd["coverage"].data, dtype=np.float64)
        _RAW_CACHE[key] = (np.asarray(img, np.float64), cov)
    return _RAW_CACHE[key]


def diagnose_invalid(product: dict, band: int, valid_all_tile: np.ndarray, ring_px: int = 3) -> dict:
    """What is missing in a not-complete band, and what surrounds it (source-map level)."""
    res: L.BandResult = product["bands"][band]
    tile = res.tile
    inv = ~res.mask
    ellipse = product["ellipse"]
    w15 = L.ellipse_inside(*L.pixel_offsets(), product["A"], product["B"], product["PA"], 1.5)
    out = {"clump_id": product["clump_id"], "band": band, "band_status": res.status,
           "source_file": tile.image_path.name if tile is not None else "NONE",
           "n_invalid": int(inv.sum()), "invalid_fraction": float(inv.mean()),
           "invalid_in_ellipse": int((inv & ellipse).sum()),
           "invalid_in_1p5_ellipse": int((inv & w15).sum()),
           "n_filled_by_other_map": int(inv.sum()) - res.n_missing_everywhere,
           "n_missing_in_every_map": res.n_missing_everywhere,
           "union_complete": res.union_complete}
    cls = L.classify_invalid(inv)
    out.update({f"cutout_{k}": v for k, v in cls.items()})
    if tile is None or not inv.any():
        return out
    img_raw, cov_raw = raw_source(tile)
    ny, nx = tile.shape
    px, py = res.px[inv], res.py[inv]
    ix, iy = np.rint(px).astype(int), np.rint(py).astype(int)
    outside = (ix < 0) | (ix >= nx) | (iy < 0) | (iy >= ny)
    ixc, iyc = np.clip(ix, 0, nx - 1), np.clip(iy, 0, ny - 1)
    im_n = img_raw[iyc, ixc]
    cv_n = cov_raw[iyc, ixc]
    reason = np.full(inv.sum(), "bilinear_support", dtype=object)
    reason[(cv_n <= 0) & np.isfinite(im_n)] = "coverage_zero_image_finite"
    reason[np.isnan(cv_n)] = "coverage_nan"
    reason[~np.isfinite(im_n)] = "image_nan"
    reason[outside] = "outside_source_array"
    vc = pd.Series(reason).value_counts().to_dict()
    for k in ("outside_source_array", "image_nan", "coverage_zero_image_finite", "coverage_nan",
              "bilinear_support"):
        out[f"src_reason_{k}"] = int(vc.get(k, 0))
    vals_cov0 = im_n[(cv_n <= 0) & np.isfinite(im_n) & ~outside]
    out["src_image_value_where_cov_zero_median"] = float(np.median(vals_cov0)) if vals_cov0.size else np.nan
    out["src_cov_at_invalid_median"] = float(np.nanmedian(cv_n[~outside])) if (~outside).any() else np.nan

    # Source-level topology: does the invalid region connect to the source array border?
    lab, _ = ndi.label(~valid_all_tile, structure=np.ones((3, 3), int))
    border = np.unique(np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]]))
    border = set(border.tolist()) - {0}
    labs = lab[iyc[~outside], ixc[~outside]]
    labs = labs[labs > 0]
    out["src_invalid_components_touched"] = int(len(set(labs.tolist())))
    out["src_touches_array_border"] = bool(any(l in border for l in set(labs.tolist())))
    out["src_any_outside_array"] = bool(outside.any())

    # Brightness of the surroundings in the source map (valid pixels within ring_px of the
    # invalid source pixels that fall inside the 150" footprint), MJy/sr.
    x0, x1 = int(max(0, ixc.min() - 40)), int(min(nx, ixc.max() + 41))
    y0, y1 = int(max(0, iyc.min() - 40)), int(min(ny, iyc.max() + 41))
    gx, gy = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
    ra, dec = tile.wcs.wcs_pix2world(gx.astype(float), gy.astype(float), 0)
    fr = wcs_to_celestial_frame(tile.wcs)
    c = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame=fr).galactic
    w = product["wcs"]
    xg, yg = w.wcs_world2pix(np.asarray(c.l.deg), np.asarray(c.b.deg), 0)
    dxs, dys = (xg - L.CENTRE_PIX) * L.PIXSCALE, (yg - L.CENTRE_PIX) * L.PIXSCALE
    in_fp = (np.abs(dxs) <= L.HALF) & (np.abs(dys) <= L.HALF)
    box_valid = valid_all_tile[y0:y1, x0:x1]
    box_img = img_raw[y0:y1, x0:x1]
    inv_fp = (~box_valid) & in_fp
    ring = ndi.binary_dilation(inv_fp, structure=np.ones((3, 3), bool), iterations=ring_px) & box_valid
    st = _stats(box_img[ring])
    out.update({"ring_n": st["n"], "ring_median": st["median"], "ring_p90": st["p90"], "ring_max": st["max"]})
    st = _stats(box_img[box_valid & in_fp])
    out.update({"fp_valid_n": st["n"], "fp_valid_median": st["median"], "fp_valid_p90": st["p90"],
                "fp_valid_max": st["max"]})
    out["src_invalid_pixels_in_footprint"] = int(inv_fp.sum())
    nearest = np.isfinite(res.img)
    vmax = float(np.nanmax(res.img)) if nearest.any() else np.nan
    out["cutout_valid_median"] = float(np.nanmedian(res.img)) if nearest.any() else np.nan
    out["cutout_valid_max"] = vmax
    return out


def manifest_row(product: dict, sel_row, status: str, reasons, section: str, section_pass: bool,
                 support, cutout_rel: str) -> dict:
    r = {
        "clump_id": product["clump_id"], "group": sel_row.group, "pilot_partition": sel_row.partition,
        "pmw_glon_deg": product["lon"], "pmw_glat_deg": product["lat"],
        "FWHMA": product["A"], "FWHMB": product["B"], "PA": product["PA"],
        "status": status, "status_reasons": ";".join(reasons) if reasons else "",
        "section": section, "section_support_pass": bool(section_pass),
        "in_main_sample": bool(status == "ok" and section_pass),
        "support_glon_min": support[0], "support_glon_max": support[1],
        "support_glat_min": support[2], "support_glat_max": support[3],
        "n_other_centres_in_field": product["n_centres_in_field"],
        "n_other_reaching_field": product["n_reaching_field"],
        "cutout_file": cutout_rel,
    }
    neg_any_sub = False
    peak_any = False
    for b in L.BANDS:
        res: L.BandResult = product["bands"][b]
        s = product["stats"][b]
        k = product["bkg"][b]
        r[f"band_status_{b}"] = res.status
        r[f"src_file_{b}"] = res.tile.image_path.name if res.tile is not None else "NONE"
        r[f"src_cov_{b}"] = res.tile.coverage_path.name if res.tile is not None else "NONE"
        r[f"src_field_lon_{b}"] = res.tile.longitude if res.tile is not None else np.nan
        r[f"n_candidate_maps_{b}"] = res.n_candidates
        r[f"n_complete_maps_{b}"] = res.n_complete_candidates
        r[f"union_complete_{b}"] = res.union_complete
        r[f"n_missing_everywhere_{b}"] = res.n_missing_everywhere
        r[f"valid_fraction_{b}"] = s["valid_fraction"]
        r[f"invalid_in_ellipse_{b}"] = s["invalid_inside_ellipse"]
        r[f"invalid_class_{b}"] = s["invalid_class"]["class"]
        r[f"bkg_{b}_1p5"] = k["1p5"]["value"]
        r[f"bkg_sig_{b}"] = k["1p5"]["scatter"]
        r[f"bkg_n_{b}_1p5"] = k["1p5"]["n_input"]
        r[f"bkg_kept_{b}"] = k["1p5"]["n_kept"]
        r[f"bkg_{b}_2p0"] = k["2p0"]["value"]
        r[f"bkg_n_{b}_2p0"] = k["2p0"]["n_input"]
        r[f"bkg_{b}_nonb"] = k["nonb"]["value"]
        r[f"bkg_n_{b}_nonb"] = k["nonb"]["n_input"]
        r[f"peak_off_arcsec_{b}"] = s["peak_offset_arcsec"]
        r[f"peak_value_{b}"] = s["peak_value"]
        r[f"neg_frac_before_{b}"] = s["neg_fraction_before"]
        r[f"neg_frac_after_{b}"] = s["neg_fraction_after"]
        r[f"n_negative_after_{b}"] = s["n_negative_after"]
        if b in L.SUBTRACT_BANDS and s["n_negative_after"] > 0:
            neg_any_sub = True
        if np.isfinite(s["peak_offset_arcsec"]) and s["peak_offset_arcsec"] > L.PEAK_FLAG_ARCSEC:
            peak_any = True
    r["flag_negative_after_subtraction_70_160"] = neg_any_sub
    r["flag_peak_gt15_350"] = bool(np.isfinite(product["stats"][350]["peak_offset_arcsec"]) and
                                   product["stats"][350]["peak_offset_arcsec"] > L.PEAK_FLAG_ARCSEC)
    r["flag_peak_gt15_any_band"] = peak_any
    r["flag_other_parents_in_field"] = bool(product["n_centres_in_field"] > 0)
    return r


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(L.RUN))
    except ValueError:
        return str(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selection", type=Path, default=L.RUN / "outputs/pilot_selection.csv")
    ap.add_argument("--out-dir", type=Path, default=L.RUN / "outputs")
    ap.add_argument("--cache-dir", type=Path, default=L.RUN / "cache",
                    help="per-tile validity-mask cache (outside version control)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="debug: first N clumps by longitude")
    args = ap.parse_args()

    t0 = time.time()
    out_dir: Path = args.out_dir
    cut_dir = out_dir / "cutouts"
    cut_dir.mkdir(parents=True, exist_ok=True)
    parents = L.load_parents()
    sel = pd.read_csv(args.selection)
    if (sel.pmw_glon_deg >= 47.0).any():
        raise SystemExit("selection contains a clump with pmw_glon >= 47; refusing to extract")
    index = make_index()
    if not L.tiles_share_frame(index):
        raise SystemExit("tile WCS frames differ; the shared-frame shortcut does not apply")
    L.precompute_valid_masks(index, args.cache_dir, workers=args.workers)
    store = L.TileStore(args.cache_dir, max_open=12)
    policy_sha = L.sha256_file(L.SPEC_PATH)
    pidx = parents.set_index("clump_id")

    sel = sel.sort_values(["pmw_glon_deg", "clump_id"]).reset_index(drop=True)
    if args.limit:
        sel = sel.head(args.limit)
    sb = L.support_bounds(sel.pmw_glon_deg.to_numpy(), sel.pmw_glat_deg.to_numpy())

    rows, diags = [], []
    for k, r in enumerate(sel.itertuples(index=False)):
        prow = pidx.loc[int(r.clump_id)]
        row = {"clump_id": int(r.clump_id), "pmw_glon_deg": float(prow.pmw_glon_deg),
               "pmw_glat_deg": float(prow.pmw_glat_deg), "FWHMA": float(prow.FWHMA),
               "FWHMB": float(prow.FWHMB), "PA": float(prow.PA)}
        prod = L.build_clump_product(row, parents, index, store)
        status, reasons = L.clump_status(prod)
        section = L.assign_section(row["pmw_glon_deg"])
        support = (float(sb[0][k]), float(sb[1][k]), float(sb[2][k]), float(sb[3][k]))
        sect_pass = L.support_within_section(section, support[0], support[1])
        if not sect_pass:
            reasons = list(reasons) + ["section_support_fail"]
        conv = {b: pacs_factor(prod["bands"][b].tile or index[b][0]) for b in L.SUBTRACT_BANDS}
        path = cut_dir / f"clump_{int(r.clump_id):05d}.fits"
        L.write_clump_fits(prod, path, policy_sha, status, reasons, section, sect_pass, ORIG_UNITS, conv)
        rows.append(manifest_row(prod, r, status, reasons, section, sect_pass, support,
                                 _rel(path)))
        for b in L.BANDS:
            if prod["bands"][b].status != "ok":
                valid_tile = store.valid(prod["bands"][b].tile) if prod["bands"][b].tile is not None else None
                if valid_tile is not None:
                    diags.append(diagnose_invalid(prod, b, valid_tile))
                else:
                    diags.append({"clump_id": prod["clump_id"], "band": b, "band_status": "partial",
                                  "source_file": "NONE"})
        print(f"[{k + 1:3d}/{len(sel)}] clump {int(r.clump_id)} l={row['pmw_glon_deg']:.3f} {status}"
              f"{' ' + ';'.join(reasons) if reasons else ''}  t={time.time() - t0:.0f}s", flush=True)

    man = pd.DataFrame(rows).sort_values("clump_id")
    man.to_csv(out_dir / "pilot_manifest.csv", index=False)
    pd.DataFrame(diags).to_csv(out_dir / "partial_band_diagnostics.csv", index=False)

    summary = {
        "n_clumps": int(len(man)),
        "status_counts": man.status.value_counts().to_dict(),
        "band_status_counts": {str(b): man[f"band_status_{b}"].value_counts().to_dict() for b in L.BANDS},
        "in_main_sample": int(man.in_main_sample.sum()),
        "section_support_fail": int((~man.section_support_pass).sum()),
        "status_by_group": man.groupby(["group", "status"]).size().rename("n").reset_index().to_dict("records"),
        "policy_sha256": policy_sha,
        "elapsed_seconds": round(time.time() - t0, 1),
        "tile_validity_meta": {k: {kk: v[kk] for kk in ("n_valid", "n_pixels", "n_image_nan", "n_cov_zero",
                                                         "n_cov_pos_image_nan", "n_cov_zero_image_finite",
                                                         "ds9_image_equals_gz_image")}
                               for k, v in sorted(store.meta.items())},
    }
    (out_dir / "build_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "tile_validity_meta"}, indent=2))


if __name__ == "__main__":
    main()

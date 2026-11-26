#!/usr/bin/env python3
"""Pilot diagnostics requested for the report (no new policy decisions):

1. ``outputs/background_stability.json``: how the 3-sigma-clipped-median background changes
   between the primary 1.5x mask (target + other parents), a 2.0x mask, and 1.5x without
   masking other parents, in units of the 1.5x robust scatter, per band.
2. ``outputs/stress_partial_blobs.csv`` + ``outputs/stress_partial_summary.json``: for every
   pilot band that is not complete, what is missing in the SOURCE map (image NaN or zero
   coverage? interior hole or connected to the map edge? inside the FWHM ellipse?) and how
   bright the surrounding valid pixels are.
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
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.wcs.utils import wcs_to_celestial_frame
from scipy import ndimage as ndi

import cutout_lib as L
from build_pilot import raw_source


def background_stability(man: pd.DataFrame) -> dict:
    out = {"definition": {
        "shift_2p0": "(bkg_2.0x - bkg_1.5x) / robust_scatter_1.5x ; 2.0x scales the target AND the other-parent ellipses",
        "shift_nonb": "(bkg_1.5x_without_neighbour_mask - bkg_1.5x) / robust_scatter_1.5x",
        "scatter": "1.4826*MAD of the kept pixels of the 1.5x estimate"}, "per_band": {}, "samples": {}}
    samples = {"all_100": man, "representative_72": man[man.group.isin(["train_rep", "val_rep"])]}
    for sname, df in samples.items():
        res = {}
        for b in L.BANDS:
            sig = df[f"bkg_sig_{b}"]
            v15, v20, vnb = df[f"bkg_{b}_1p5"], df[f"bkg_{b}_2p0"], df[f"bkg_{b}_nonb"]
            ok = sig.notna() & v15.notna() & v20.notna() & (sig > 0)
            s20 = ((v20 - v15) / sig)[ok]
            ok2 = sig.notna() & v15.notna() & vnb.notna() & (sig > 0)
            snb = ((vnb - v15) / sig)[ok2]

            def summ(s, ids):
                if len(s) == 0:
                    return {}
                a = np.abs(s)
                return {"n": int(len(s)), "median": float(s.median()), "median_abs": float(a.median()),
                        "p5": float(s.quantile(.05)), "p95": float(s.quantile(.95)),
                        "min": float(s.min()), "max": float(s.max()),
                        "n_abs_gt_0p25": int((a > 0.25).sum()), "n_abs_gt_0p5": int((a > 0.5).sum()),
                        "n_abs_gt_1": int((a > 1.0).sum()),
                        "most_extreme_clump_ids": [int(x) for x in ids[a.sort_values(ascending=False).head(5).index]]}
            res[str(b)] = {
                "n_lt_500_pixels_1p5": int((df[f"bkg_n_{b}_1p5"] < 500).sum()),
                "n_lt_500_pixels_2p0": int((df[f"bkg_n_{b}_2p0"] < 500).sum()),
                "n_lt_500_pixels_nonb": int((df[f"bkg_n_{b}_nonb"] < 500).sum()),
                "min_pixels_1p5": int(df[f"bkg_n_{b}_1p5"].min()), "min_pixels_2p0": int(df[f"bkg_n_{b}_2p0"].min()),
                "min_pixels_nonb": int(df[f"bkg_n_{b}_nonb"].min()),
                "shift_2p0_in_scatter": summ(s20, df.clump_id),
                "shift_nonb_in_scatter": summ(snb, df.clump_id),
                "scatter_median_MJy_sr": float(sig.median()),
            }
        out["samples"][sname] = res
    # clumps with other parents: the only ones for which the no-neighbour variant can differ
    crowded = man[man.n_other_reaching_field > 0]
    out["n_clumps_with_other_parent_reaching_field"] = int(len(crowded))
    sub = {}
    for b in L.BANDS:
        sig = crowded[f"bkg_sig_{b}"]
        s = ((crowded[f"bkg_{b}_nonb"] - crowded[f"bkg_{b}_1p5"]) / sig).dropna()
        a = s.abs()
        sub[str(b)] = {"n": int(len(s)), "median_abs": float(a.median()) if len(s) else None,
                       "max_abs": float(a.max()) if len(s) else None,
                       "max_abs_clump": int(crowded.clump_id[a.idxmax()]) if len(s) else None}
    out["nonb_shift_only_clumps_with_neighbours"] = sub
    return out


def source_blobs(man: pd.DataFrame, index, parents: pd.DataFrame) -> tuple:
    tiles = {t.image_path.name: t for b in L.BANDS for t in index[b]}
    rows = []
    label_cache = {}
    for m in man[man.status != "ok"].itertuples():
        for b in L.BANDS:
            if getattr(m, f"band_status_{b}") == "ok":
                continue
            fname = getattr(m, f"src_file_{b}")
            tile = tiles[fname]
            img, cov = raw_source(tile)
            valid_src = np.isfinite(img) & (cov > 0)
            key = fname
            if key not in label_cache:
                if len(label_cache) > 2:
                    label_cache.clear()
                lab, n = ndi.label(~valid_src, structure=np.ones((3, 3), int))
                border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])).tolist()) - {0}
                sizes = np.bincount(lab.ravel())
                label_cache[key] = (lab, border, sizes)
            lab, border, sizes = label_cache[key]
            ny, nx = tile.shape
            w = L.grid_wcs(m.pmw_glon_deg, m.pmw_glat_deg)
            cx, cy = tile.wcs.world_to_pixel(SkyCoord(l=m.pmw_glon_deg * u.deg, b=m.pmw_glat_deg * u.deg,
                                                      frame="galactic"))
            R = int(np.ceil(106.0 / tile.pixel_scale_arcsec)) + 8
            x0, x1 = int(max(0, np.floor(cx) - R)), int(min(nx, np.floor(cx) + R + 1))
            y0, y1 = int(max(0, np.floor(cy) - R)), int(min(ny, np.floor(cy) + R + 1))
            gx, gy = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
            ra, dec = tile.wcs.wcs_pix2world(gx.astype(float), gy.astype(float), 0)
            c = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame=wcs_to_celestial_frame(tile.wcs)).galactic
            xg, yg = w.wcs_world2pix(np.asarray(c.l.deg), np.asarray(c.b.deg), 0)
            dx, dy = (xg - L.CENTRE_PIX) * L.PIXSCALE, (yg - L.CENTRE_PIX) * L.PIXSCALE
            in_fp = (np.abs(dx) <= L.HALF) & (np.abs(dy) <= L.HALF)
            sub_lab = lab[y0:y1, x0:x1]
            box_img = img[y0:y1, x0:x1]
            box_cov = cov[y0:y1, x0:x1]
            box_valid = valid_src[y0:y1, x0:x1]
            fp_valid_med = float(np.median(box_img[box_valid & in_fp]))
            # footprint widened by the bilinear footprint (1 source pixel) to catch every blob that can invalidate a pixel
            pad = tile.pixel_scale_arcsec * 1.0
            near_fp = (np.abs(dx) <= L.HALF + pad) & (np.abs(dy) <= L.HALF + pad)
            labs_here = [int(l) for l in np.unique(sub_lab[(sub_lab > 0) & near_fp])]
            for l in labs_here:
                blob_box = sub_lab == l
                in_blob_fp = blob_box & in_fp
                px_idx = blob_box & near_fp
                dxc, dyc = float(dx[px_idx].mean()), float(dy[px_idx].mean())
                p = np.radians(m.PA % 180.0)
                ua = dxc * np.cos(p) + dyc * np.sin(p)
                vb = -dxc * np.sin(p) + dyc * np.cos(p)
                r_ell = float(np.hypot(ua / (m.FWHMA / 2), vb / (m.FWHMB / 2)))
                full = lab == l if sizes[l] < 50000 else None
                cv = cov[full] if full is not None else box_cov[blob_box]
                iv = img[full] if full is not None else box_img[blob_box]
                ring = ndi.binary_dilation(blob_box, structure=np.ones((3, 3), bool), iterations=3) & box_valid & ~blob_box
                rv = box_img[ring]
                rows.append({
                    "clump_id": int(m.clump_id), "group": m.group, "band": b, "source_file": fname, "blob_label": l,
                    "blob_size_src_pixels": int(sizes[l]),
                    "blob_pixels_in_150arcsec_footprint": int(in_blob_fp.sum()),
                    "blob_centroid_dx_west_arcsec": dxc, "blob_centroid_dy_north_arcsec": dyc,
                    "blob_centroid_dist_arcsec": float(np.hypot(dxc, dyc)),
                    "blob_centroid_r_in_FWHM_ellipse_units": r_ell,
                    "blob_centroid_inside_FWHM_ellipse": bool(r_ell <= 1.0),
                    "blob_touches_source_array_border": bool(l in border),
                    "blob_image_nan_fraction": float(np.mean(~np.isfinite(iv))) if iv.size else np.nan,
                    "blob_image_zero_fraction": float(np.mean(iv == 0)) if iv.size else np.nan,
                    "blob_image_finite_nonzero_fraction": float(np.mean(np.isfinite(iv) & (iv != 0))) if iv.size else np.nan,
                    "blob_coverage_min": float(np.nanmin(cv)) if cv.size and np.isfinite(cv).any() else np.nan,
                    "blob_coverage_median": float(np.nanmedian(cv)) if cv.size and np.isfinite(cv).any() else np.nan,
                    "blob_coverage_max": float(np.nanmax(cv)) if cv.size and np.isfinite(cv).any() else np.nan,
                    "blob_coverage_zero_fraction": float(np.mean(cv <= 0)) if cv.size else np.nan,
                    "blob_coverage_positive_fraction": float(np.mean(cv > 0)) if cv.size else np.nan,
                    "ring_n": int(rv.size), "ring_median": float(np.median(rv)) if rv.size else np.nan,
                    "ring_p90": float(np.percentile(rv, 90)) if rv.size else np.nan,
                    "ring_max": float(rv.max()) if rv.size else np.nan,
                    "footprint_valid_median": fp_valid_med,
                    "ring_to_footprint_median_ratio": float(np.median(rv) / fp_valid_med) if rv.size else np.nan,
                })
    return pd.DataFrame(rows)


def summarize_blobs(df: pd.DataFrame, man: pd.DataFrame) -> dict:
    out = {}
    for gname, sub in (("stress_incomplete_v1_250um", df[(df.group == "stress_incomplete_v1") & (df.band == 250)]),
                       ("all_nonok_250um", df[df.band == 250]),
                       ("non250_bands", df[df.band != 250])):
        if sub.empty:
            out[gname] = {}
            continue
        per_clump = sub.groupby("clump_id").agg(
            n_blobs=("blob_label", "count"), blob_size_max=("blob_size_src_pixels", "max"),
            any_inside_ellipse=("blob_centroid_inside_FWHM_ellipse", "any"),
            any_touches_border=("blob_touches_source_array_border", "any"),
            nan_frac_min=("blob_image_nan_fraction", "min"), cov_pos_frac_min=("blob_coverage_positive_fraction", "min"),
            ring_median_max=("ring_median", "max"), ring_max_max=("ring_max", "max"),
            ratio_min=("ring_to_footprint_median_ratio", "min"), ratio_max=("ring_to_footprint_median_ratio", "max"))
        out[gname] = {
            "n_clumps": int(len(per_clump)), "n_blobs": int(len(sub)),
            "blob_size_src_pixels_median": float(sub.blob_size_src_pixels.median()),
            "blob_size_src_pixels_max": int(sub.blob_size_src_pixels.max()),
            "n_blobs_touching_source_array_border": int(sub.blob_touches_source_array_border.sum()),
            "n_clumps_with_blob_centroid_inside_FWHM_ellipse": int(per_clump.any_inside_ellipse.sum()),
            "blob_image_nan_fraction_median": float(sub.blob_image_nan_fraction.median()),
            "blob_coverage_positive_fraction_median": float(sub.blob_coverage_positive_fraction.median()),
            "blob_coverage_median_of_medians": float(sub.blob_coverage_median.median()),
            "ring_median_MJy_sr_range": [float(sub.ring_median.min()), float(sub.ring_median.max())],
            "ring_to_footprint_median_ratio_range": [float(sub.ring_to_footprint_median_ratio.min()),
                                                     float(sub.ring_to_footprint_median_ratio.max())],
            "per_clump": per_clump.reset_index().to_dict("records"),
        }
    return out


def brightness_selection_effect() -> dict:
    """Is v1 250 um incompleteness related to brightness?  (clumps with pmw_glon < 47 only;
    v1 70 um maxima come from outputs/v1_cutout_stats.csv, which never covers l >= 47.)"""
    parents = L.load_parents()
    st = pd.read_csv(L.RUN / "outputs/v1_cutout_stats.csv")
    man = pd.read_csv(L.V1_MANIFEST, usecols=["clump_id", "status"])
    df = parents.merge(st, on="clump_id").merge(man, on="clump_id")
    df["incomplete"] = df.status != "complete"
    rank = df.v1_max70.rank(ascending=False, method="first")
    out = {"n_clumps_l_lt_47": int(len(df)), "n_v1_incomplete": int(df.incomplete.sum()),
           "median_v1_max70_complete": float(df.loc[~df.incomplete, "v1_max70"].median()),
           "median_v1_max70_incomplete": float(df.loc[df.incomplete, "v1_max70"].median()),
           "v1_max70_rank_of_incomplete_clumps_1_is_brightest": sorted(int(r) for r in rank[df.incomplete]),
           "fraction_of_top_50_brightest_70um_that_are_v1_incomplete": float(df.incomplete[rank <= 50].mean()),
           "fraction_of_top_100_brightest_70um_that_are_v1_incomplete": float(df.incomplete[rank <= 100].mean()),
           "fraction_incomplete_overall": float(df.incomplete.mean())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=L.RUN / "outputs")
    args = ap.parse_args()
    out = args.out_dir
    man = pd.read_csv(out / "pilot_manifest.csv")
    stab = background_stability(man)
    (out / "background_stability.json").write_text(json.dumps(stab, indent=2) + "\n")
    index = L.load_v1().make_tile_index()
    parents = L.load_parents()
    blobs = source_blobs(man, index, parents)
    blobs.to_csv(out / "stress_partial_blobs.csv", index=False)
    summ = summarize_blobs(blobs, man)
    summ["brightness_selection_effect_v1_l_lt_47"] = brightness_selection_effect()
    (out / "stress_partial_summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_clump"} for k, v in summ.items()
                       if k == "brightness_selection_effect_v1_l_lt_47"}, indent=2))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(blobs[blobs.band == 250][["clump_id", "group", "blob_size_src_pixels", "blob_pixels_in_150arcsec_footprint",
                                    "blob_centroid_dist_arcsec", "blob_centroid_r_in_FWHM_ellipse_units",
                                    "blob_touches_source_array_border", "blob_image_nan_fraction",
                                    "blob_coverage_positive_fraction", "blob_coverage_median", "ring_median", "ring_max",
                                    "ring_to_footprint_median_ratio"]].to_string())


if __name__ == "__main__":
    main()

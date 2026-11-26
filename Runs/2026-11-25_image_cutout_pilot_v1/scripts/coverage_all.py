#!/usr/bin/env python3
"""Whole-sample single-map coverage at 150" for ALL 17,596 accepted parents (spec s.4, s.9, s.11).

Counting only: no labels are read.  The only label-adjacent inputs are the *id lists*
(``ids_{train,validation,test}_buffer_0arcmin.csv``, ids only, no y_ files) that define
the 17,505-clump zero-buffer set.

For every parent and band the 2,500 pixel centres of the 150" grid are tested against
each nearby source map with the same rule as the builder (bilinear validity weight
>= 1 - 1e-6); no values are extracted.  Per parent and band the output records
 * single_complete: some ONE map covers all 2,500 pixels, and the nearest-longitude
   such field (the one the builder would use);
 * union_complete: every pixel is valid in at least one map (stitching would work);
and the section-support rule (150" + 29.7" guard, including the outer 10/60 deg edges).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates

import cutout_lib as L

N_GRID = L.NPIX * L.NPIX


def grid_points(parents: pd.DataFrame, tile0, chunk: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """FK5 (ra, dec) of the 2,500 pixel centres of every parent's grid; shape (N, 2500)."""
    n = len(parents)
    ra = np.empty((n, N_GRID), np.float64)
    dec = np.empty((n, N_GRID), np.float64)
    lon = parents.pmw_glon_deg.to_numpy()
    lat = parents.pmw_glat_deg.to_numpy()
    yy, xx = np.mgrid[0:L.NPIX, 0:L.NPIX]
    xx, yy = xx.ravel().astype(float), yy.ravel().astype(float)
    for i0 in range(0, n, chunk):
        i1 = min(n, i0 + chunk)
        ls, bs = [], []
        for i in range(i0, i1):
            w = L.grid_wcs(lon[i], lat[i])
            l, b = w.pixel_to_world_values(xx, yy)
            ls.append(np.asarray(l))
            bs.append(np.asarray(b))
        l = np.concatenate(ls)
        b = np.concatenate(bs)
        r, d = L.galactic_to_tile_frame(l, b, tile0)
        ra[i0:i1] = r.reshape(i1 - i0, N_GRID)
        dec[i0:i1] = d.reshape(i1 - i0, N_GRID)
    return ra, dec


def band_coverage(band: int, tiles, store, parents: pd.DataFrame, ra: np.ndarray, dec: np.ndarray) -> dict:
    n = len(parents)
    lon = parents.pmw_glon_deg.to_numpy()
    union = np.zeros((n, N_GRID), bool)
    best_dl = np.full(n, np.inf)
    best_field = np.full(n, np.nan)
    n_complete = np.zeros(n, int)
    best_nvalid = np.zeros(n, int)
    for tile in tiles:
        ny, nx = tile.shape
        scale = tile.pixel_scale_arcsec
        margin = (L.FIELD / scale) + 4.0
        cx, cy = tile.wcs.wcs_world2pix(ra[:, N_GRID // 2 + L.NPIX // 2], dec[:, N_GRID // 2 + L.NPIX // 2], 0)
        near = (np.abs(tile.longitude - lon) <= 4.0) & (cx >= -margin) & (cx <= nx - 1 + margin) \
            & (cy >= -margin) & (cy <= ny - 1 + margin)
        cand = np.flatnonzero(near)
        if cand.size == 0:
            continue
        valid32 = store.valid(tile).astype(np.float32)
        for c0 in range(0, cand.size, 800):
            ids = cand[c0:c0 + 800]
            px, py = L.tile_pixels(tile, ra[ids].ravel(), dec[ids].ravel())
            wts = map_coordinates(valid32, np.vstack([py, px]), order=1, mode="constant", cval=0.0,
                                  prefilter=False, output=np.float64)
            good = (wts >= L.WEIGHT_MIN).reshape(len(ids), N_GRID)
            union[ids] |= good
            nv = good.sum(1)
            best_nvalid[ids] = np.maximum(best_nvalid[ids], nv)
            comp = nv == N_GRID
            n_complete[ids] += comp
            dl = np.abs(tile.longitude - lon[ids])
            better = comp & ((dl < best_dl[ids]) |
                             ((dl == best_dl[ids]) & (tile.longitude < best_field[ids])))
            sel = ids[better]
            best_dl[sel] = dl[better]
            best_field[sel] = tile.longitude
    return {
        "single_complete": n_complete > 0, "single_field_lon": best_field, "n_complete_maps": n_complete,
        "union_complete": union.all(1), "n_missing_union": (~union).sum(1), "best_single_nvalid": best_nvalid,
    }


def zero_buffer_membership() -> pd.DataFrame:
    """IDs of the 17,505 zero-buffer set and their partition (ids files only; no labels)."""
    frames = []
    for split in ("train", "validation", "test"):
        ids = pd.read_csv(L.V2_OUT / f"ids_{split}_buffer_0arcmin.csv", usecols=["clump_id"])
        ids["zero_buffer_partition"] = split
        frames.append(ids)
    out = pd.concat(frames, ignore_index=True)
    if len(out) != 17505 or out.clump_id.duplicated().any():
        raise ValueError(f"expected 17,505 unique zero-buffer ids, got {len(out)}")
    return out


def summarize(df: pd.DataFrame) -> dict:
    out: dict = {}
    parts = ("validation", "train", "test")
    out["all_parents_by_section"] = {p: int((df.section == p).sum()) for p in parts + ("outside",)}
    summ = {}
    for p in parts:
        z = df[(df.zero_buffer_partition == p)]
        n0 = len(z)
        union = z.union_all5
        single = z.single_all5
        supp = z.section_support_pass
        cascade = {
            "N0_zero_buffer": n0,
            "union_all5_complete": int(union.sum()),
            "loss_ordinary_coverage_union_incomplete": int((~union).sum()),
            "single_map_all5_complete": int(single.sum()),
            "loss_extra_union_complete_but_no_single_map": int((union & ~single).sum()),
            "section_support_pass_among_single": int((single & supp).sum()),
            "loss_section_support_among_single": int((single & ~supp).sum()),
            "final_main_sample": int((single & supp).sum()),
            "total_loss_vs_N0": int(n0 - (single & supp).sum()),
            "extra_single_map_loss_pct_of_partition": 100.0 * (union & ~single).sum() / n0,
            "criterion_extra_gt_1pct": bool(100.0 * (union & ~single).sum() / n0 > 1.0),
            "independent_flags": {
                "section_support_fail": int((~supp).sum()),
                "union_incomplete": int((~union).sum()),
                "single_incomplete": int((~single).sum()),
            },
            "per_band_single_incomplete": {str(b): int((~z[f"single_complete_{b}"]).sum()) for b in L.BANDS},
            "per_band_union_incomplete": {str(b): int((~z[f"union_complete_{b}"]).sum()) for b in L.BANDS},
            "per_band_extra_union_ok_single_not": {
                str(b): int((z[f"union_complete_{b}"] & ~z[f"single_complete_{b}"]).sum()) for b in L.BANDS},
            "v1_all5valid": int(z.v1_all5valid.sum()),
        }
        lo, hi, incl = L.SECTION_BOUNDS[p]
        fail = ~supp
        hi_fail = (z.support_glon_max > hi) if incl else (z.support_glon_max >= hi)
        cascade["section_support_fail_by_edge"] = {
            f"lower_edge_l={lo:g}": int((fail & (z.support_glon_min < lo)).sum()),
            f"upper_edge_l={hi:g}": int((fail & hi_fail).sum()),
            "both_edges": int((fail & (z.support_glon_min < lo) & hi_fail).sum())}
        summ[p] = cascade
    tot = {k: sum(summ[p][k] for p in parts) for k in
           ("N0_zero_buffer", "union_all5_complete", "loss_ordinary_coverage_union_incomplete",
            "single_map_all5_complete", "loss_extra_union_complete_but_no_single_map",
            "loss_section_support_among_single", "final_main_sample", "total_loss_vs_N0")}
    summ["total"] = tot
    out["zero_buffer_cascade"] = summ
    # whole-sample (all 17,596) by section, counting only
    whole = {}
    for p in parts + ("outside",):
        s = df[df.section == p]
        whole[p] = {"n": len(s), "union_all5": int(s.union_all5.sum()), "single_all5": int(s.single_all5.sum()),
                    "section_support_pass": int(s.section_support_pass.sum()),
                    "main_sample_eligible": int((s.single_all5 & s.section_support_pass).sum()),
                    "union_ok_single_not": int((s.union_all5 & ~s.single_all5).sum())}
    out["all_parents"] = whole
    out["all_parents_total"] = {"n": len(df), "union_all5": int(df.union_all5.sum()),
                                "single_all5": int(df.single_all5.sum()),
                                "main_sample_eligible": int((df.single_all5 & df.section_support_pass).sum()),
                                "union_ok_single_not": int((df.union_all5 & ~df.single_all5).sum())}
    out["per_band_all_parents"] = {
        str(b): {"single_complete": int(df[f"single_complete_{b}"].sum()),
                 "union_complete": int(df[f"union_complete_{b}"].sum()),
                 "union_ok_single_not": int((df[f"union_complete_{b}"] & ~df[f"single_complete_{b}"]).sum())}
        for b in L.BANDS}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=L.RUN / "outputs")
    ap.add_argument("--cache-dir", type=Path, default=L.RUN / "cache")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    t0 = time.time()
    parents = L.load_parents()
    index = L.load_v1().make_tile_index()
    if not L.tiles_share_frame(index):
        raise SystemExit("tile WCS frames differ")
    L.precompute_valid_masks(index, args.cache_dir, workers=args.workers)
    store = L.TileStore(args.cache_dir, max_open=4)
    print(f"[{time.time() - t0:.0f}s] computing grid points for {len(parents)} parents", flush=True)
    ra, dec = grid_points(parents, index[70][0])
    print(f"[{time.time() - t0:.0f}s] grid points done", flush=True)

    df = parents[["clump_id", "pmw_glon_deg", "pmw_glat_deg"]].copy()
    df["section"] = df.pmw_glon_deg.map(L.assign_section)
    zb = zero_buffer_membership()
    df = df.merge(zb, on="clump_id", how="left")
    df["in_zero_buffer_set"] = df.zero_buffer_partition.notna()
    v1 = pd.read_csv(L.V1_MANIFEST, usecols=["clump_id", "all5valid"]).rename(columns={"all5valid": "v1_all5valid"})
    df = df.merge(v1, on="clump_id", how="left")
    df["v1_all5valid"] = df.v1_all5valid.astype(str).str.lower().eq("true")
    sb = L.support_bounds(df.pmw_glon_deg.to_numpy(), df.pmw_glat_deg.to_numpy())
    df["support_glon_min"], df["support_glon_max"], df["support_glat_min"], df["support_glat_max"] = sb
    df["section_support_pass"] = [L.support_within_section(s, a, b) for s, a, b in
                                  zip(df.section, df.support_glon_min, df.support_glon_max)]
    for b in L.BANDS:
        r = band_coverage(b, index[b], store, parents, ra, dec)
        df[f"single_complete_{b}"] = r["single_complete"]
        df[f"single_field_lon_{b}"] = r["single_field_lon"]
        df[f"n_complete_maps_{b}"] = r["n_complete_maps"]
        df[f"union_complete_{b}"] = r["union_complete"]
        df[f"n_missing_union_{b}"] = r["n_missing_union"]
        df[f"best_single_nvalid_{b}"] = r["best_single_nvalid"]
        print(f"[{time.time() - t0:.0f}s] band {b}: single {int(r['single_complete'].sum())} "
              f"union {int(r['union_complete'].sum())}", flush=True)
    df["single_all5"] = df[[f"single_complete_{b}" for b in L.BANDS]].all(axis=1)
    df["union_all5"] = df[[f"union_complete_{b}" for b in L.BANDS]].all(axis=1)
    df["main_sample_eligible"] = df.single_all5 & df.section_support_pass
    df.to_csv(args.out_dir / "single_map_coverage_all.csv", index=False)
    summary = summarize(df)
    summary["elapsed_seconds"] = round(time.time() - t0, 1)
    summary["definitions"] = {
        "single_complete": "one source map with every one of the 2,500 grid pixels having bilinear validity weight >= 1-1e-6",
        "union_complete": "every pixel valid in at least one nearby map (maps within 4 deg of nominal field longitude)",
        "section_support_pass": "150 arcsec square + 29.7 arcsec guard lies inside the centre section; includes outer 10 and 60 deg edges",
        "zero_buffer_set": "17,505 clumps in ids_{train,validation,test}_buffer_0arcmin.csv",
        "extra_single_map_loss": "union-complete but no single map complete in some band (spec s.4 criterion: >1% of any partition)",
    }
    (args.out_dir / "coverage_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["zero_buffer_cascade"], indent=2))


if __name__ == "__main__":
    main()

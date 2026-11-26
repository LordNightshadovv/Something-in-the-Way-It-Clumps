#!/usr/bin/env python3
"""Contact sheets for the by-eye check of the pilot (spec s.10, 'By eye').

* ``outputs/sheets/rep_page_XX.png``: the 72 representative clumps, blinded order (fixed seed),
  9 per page, one row per clump: 70 um and 160 um background-subtracted (header BKGVAL), 250/350/500 um
  unsubtracted, and a sixth panel with the background-eligible pixels, ellipses and invalid pixels.
  Only the sheet row number and the clump id are printed; no label, group, longitude or status.
* ``outputs/sheets/stress_page_XX.png``: the 28 stress clumps, separate sheets, same layout, blinded.
* ``outputs/sheets/KEY_unblinded.csv``: row -> clump -> group/label/partition (separate file).
* ``outputs/sheets/stitched160_comparison.png`` and ``outputs/stitched160_comparison.json``: the six
  clumps that v1 stitched at 160 um: v1 cutout, the v1 per-pixel source map, the new single-map 160 um image
  with the v1 footprint, and v1 minus the new single map evaluated on the v1 grid.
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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

import cutout_lib as L

BAND_TITLES = {70: "70 um (bkg-sub)", 160: "160 um (bkg-sub)", 250: "250 um", 350: "350 um", 500: "500 um"}
ROWS_PER_PAGE = 9


def asinh_stretch(a: np.ndarray, lo_pct=1.0, hi_pct=99.7, soft_frac=0.1):
    v = a[np.isfinite(a)]
    if v.size == 0:
        return np.full(a.shape, np.nan), (np.nan, np.nan)
    lo, hi = np.percentile(v, [lo_pct, hi_pct])
    if not hi > lo:
        hi = lo + 1.0
    soft = soft_frac * (hi - lo)
    y = np.arcsinh((np.clip(a, lo, hi) - lo) / soft) / np.arcsinh((hi - lo) / soft)
    return y, (lo, hi)


def ellipse_xy(a_fwhm, b_fwhm, pa_deg, scale=1.0, cx=0.0, cy=0.0, n=181):
    """Pixel coordinates (x right=west, y up=north) of an ellipse outline."""
    t = np.linspace(0, 2 * np.pi, n)
    a, b = scale * a_fwhm / 2.0, scale * b_fwhm / 2.0
    p = np.radians(pa_deg % 180.0)
    ex, ey = a * np.cos(t), b * np.sin(t)
    dx = cx + ex * np.cos(p) - ey * np.sin(p)
    dy = cy + ex * np.sin(p) + ey * np.cos(p)
    return L.CENTRE_PIX + dx / L.PIXSCALE, L.CENTRE_PIX + dy / L.PIXSCALE


def load_clump(cid: int, cut_dir: Path) -> dict:
    with fits.open(cut_dir / f"clump_{cid:05d}.fits", memmap=False) as hd:
        d = {"hdr": hd[0].header.copy(), "wcs": WCS(hd["B350"].header)}
        d["B"] = {b: np.array(hd[f"B{b}"].data, float) for b in L.BANDS}
        d["M"] = {b: np.array(hd[f"M{b}"].data, bool) for b in L.BANDS}
        d["bkg"] = {b: hd[f"B{b}"].header.get("BKGVAL") for b in L.BANDS}
        d["ellipse"] = np.array(hd["ELLIPSE"].data, bool)
        d["bkgmask"] = np.array(hd["BKGMASK"].data, bool)
    return d


def draw_row(axes, cid, row_no, d, parents, show_titles):
    hdr = d["hdr"]
    A, B, PA = hdr["FWHMA"], hdr["FWHMB"], hdr["PA"]
    nb = L.neighbour_table(parents, cid, d["wcs"])
    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad("cyan")
    for ax, b in zip(axes[:5], L.BANDS):
        img = d["B"][b].copy()
        bk = d["bkg"][b]
        if b in L.SUBTRACT_BANDS and bk is not None:
            img = img - bk
        y, _ = asinh_stretch(img)
        ax.imshow(np.ma.masked_invalid(y), origin="lower", cmap=cmap, vmin=0, vmax=1,
                  extent=(-0.5, 49.5, -0.5, 49.5), interpolation="nearest")
        ex, ey = ellipse_xy(A, B, PA)
        ax.plot(ex, ey, color="white", lw=0.8)
        ex, ey = ellipse_xy(A, B, PA, 1.5)
        ax.plot(ex, ey, color="white", lw=0.6, ls="--", alpha=0.7)
        if len(nb):
            ax.plot(L.CENTRE_PIX + nb.dx / L.PIXSCALE, L.CENTRE_PIX + nb.dy / L.PIXSCALE, "x", color="cyan",
                    ms=4, mew=1.0)
        ax.plot([L.CENTRE_PIX], [L.CENTRE_PIX], "+", color="lime", ms=4, mew=0.8)
        ax.plot([4, 4 + 60 / L.PIXSCALE], [3, 3], color="white", lw=1.5)      # 60" scale bar
        ax.text(4, 5, "60\"", color="white", fontsize=5.5, va="bottom")
        ax.set_xlim(-0.5, 49.5)
        ax.set_ylim(-0.5, 49.5)
        ax.set_xticks([])
        ax.set_yticks([])
        if show_titles:
            ax.set_title(BAND_TITLES[b], fontsize=7)
    ax = axes[5]
    rgb = np.zeros((50, 50, 3))
    rgb[:] = 0.12
    rgb[d["bkgmask"]] = 0.62
    anyinvalid = ~np.all([d["M"][b] for b in L.BANDS], axis=0)
    rgb[anyinvalid] = (1.0, 0.1, 0.1)
    ax.imshow(rgb, origin="lower", extent=(-0.5, 49.5, -0.5, 49.5), interpolation="nearest")
    ex, ey = ellipse_xy(A, B, PA)
    ax.plot(ex, ey, color="white", lw=1.0)
    ex, ey = ellipse_xy(A, B, PA, 1.5)
    ax.plot(ex, ey, color="yellow", lw=0.8, ls="--")
    for r in nb.itertuples():
        ex, ey = ellipse_xy(r.A, r.B, r.PA, 1.5, cx=r.dx, cy=r.dy)
        ax.plot(ex, ey, color="cyan", lw=0.7, ls="--")
        ax.plot([L.CENTRE_PIX + r.dx / L.PIXSCALE], [L.CENTRE_PIX + r.dy / L.PIXSCALE], "x", color="cyan", ms=4)
    ax.plot([L.CENTRE_PIX], [L.CENTRE_PIX], "+", color="lime", ms=4, mew=0.8)
    ax.set_xlim(-0.5, 49.5)
    ax.set_ylim(-0.5, 49.5)
    ax.set_xticks([])
    ax.set_yticks([])
    if show_titles:
        ax.set_title("bkg-eligible / ellipses", fontsize=7)
    axes[0].set_ylabel(f"row {row_no}\nclump {cid}", fontsize=8, rotation=0, ha="right", va="center", labelpad=6)


def make_page(path: Path, ids, first_row: int, title: str, cut_dir: Path, parents: pd.DataFrame):
    n = len(ids)
    fig, axes = plt.subplots(n, 6, figsize=(6 * 1.75 + 1.1, n * 1.78 + 1.0))
    axes = np.atleast_2d(axes)
    for k, cid in enumerate(ids):
        d = load_clump(int(cid), cut_dir)
        draw_row(axes[k], int(cid), first_row + k, d, parents, show_titles=(k == 0))
    fig.suptitle(title, fontsize=9, y=0.995)
    fig.text(0.5, 0.004,
             "Each panel 150\"x150\", north up, west right. 70/160 um: background subtracted (1.5x-mask estimate); SPIRE unsubtracted; "
             "per-panel asinh stretch (1st-99.7th pct). White ellipse = target FWHM, dashed = 1.5x; cyan x = other parent centres; "
             "lime + = catalogue centre; cyan pixels = NaN. Last panel: grey = background-eligible, red = invalid in >=1 band, "
             "yellow dashed = 1.5x target, cyan dashed = 1.5x other parents.",
             ha="center", va="bottom", fontsize=5.5, wrap=True)
    fig.subplots_adjust(left=0.115, right=0.995, top=1 - 0.62 / (n * 1.78 + 1.0),
                        bottom=0.6 / (n * 1.78 + 1.0), wspace=0.04, hspace=0.06)
    fig.savefig(path, dpi=85)
    plt.close(fig)


# ---------------------------------------------------------------------------
# v1 stitched-at-160 comparison
# ---------------------------------------------------------------------------
def v1_grid_and_assignment(row, index, store):
    """Re-run the v1 160 um fill on the v1 grid, recording which map filled each pixel."""
    v1 = L.load_v1()
    lon, lat = float(row.pmw_glon_deg), float(row.pmw_glat_deg)
    a, b, pa = float(row.FWHMA), float(row.FWHMB), float(row.PA)
    half = v1.ellipse_halfwidth_arcsec(a, b, pa)
    native = 3.2
    w, shape, scale = v1.galactic_wcs(lon, lat, half, native)
    ny, nx = shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    lg, bg = w.pixel_to_world_values(xx, yy)
    out = np.full(shape, np.nan, np.float32)
    mask = np.zeros(shape, np.uint8)
    ident = np.full(shape, -1, int)
    guard = 1.5 * np.sqrt(2.0) * max(t.pixel_scale_arcsec for t in index[160])
    used = []
    for tile in v1.candidate_tiles(index[160], lon, lat, half, guard):
        sampled, good = v1.sample_tile(tile, store, lg, bg)
        take = good & (mask == 0)
        out[take] = sampled[take]
        mask[take] = 1
        if np.any(good):
            used.append(tile)
        ident[take] = len(used) - 1
        if np.all(mask):
            break
    return {"wcs": w, "shape": shape, "img": out, "mask": mask.astype(bool), "id": ident, "used": used,
            "lg": lg, "bg": bg, "half": half, "scale": scale}


def stitched_sheet(man, sel, index, store, parents, cut_dir, out_png: Path, out_json: Path, v1_cut_dir: Path):
    ids = sel[sel.group == "stress_stitched160_v1"].sort_values("clump_id").clump_id.tolist()
    fig, axes = plt.subplots(len(ids), 4, figsize=(4 * 2.55 + 1.2, len(ids) * 2.35 + 0.9))
    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad("cyan")
    results = []
    for k, cid in enumerate(ids):
        r = man[man.clump_id == cid].iloc[0]
        d = load_clump(cid, cut_dir)
        v1 = v1_grid_and_assignment(r, index, store)
        with fits.open(v1_cut_dir / f"clump_{cid:05d}.fits", memmap=False) as hd:
            v1_file = np.array(hd["B160"].data, float)
        repro = bool(np.array_equal(np.isfinite(v1_file), v1["mask"]) and
                     float(np.nanmax(np.abs(v1_file - v1["img"]))) < 1e-3 * max(1.0, float(np.nanmax(np.abs(v1_file)))))
        # new single map, evaluated on the v1 grid
        tile_new = None
        for t in index[160]:
            if t.image_path.name == r.src_file_160:
                tile_new = t
        ra, dec = L.galactic_to_tile_frame(v1["lg"], v1["bg"], tile_new)
        px, py = L.tile_pixels(tile_new, ra, dec)
        new_on_v1, good_new, _ = L.bilinear_sample(*store.get(tile_new), px, py)
        diff = v1_file - new_on_v1
        ids_img = v1["id"]
        used_names = [t.image_path.name for t in v1["used"]]
        new_idx = used_names.index(r.src_file_160) if r.src_file_160 in used_names else -1
        other = (ids_img >= 0) & (ids_img != new_idx)
        scat = float(1.4826 * np.nanmedian(np.abs(v1_file - np.nanmedian(v1_file))))
        res = {"clump_id": int(cid), "v1_maps_used_160": used_names,
               "v1_maps_nominal_longitude": [t.longitude for t in v1["used"]],
               "v1_pixels_per_map": {n: int((ids_img == i).sum()) for i, n in enumerate(used_names)},
               "new_single_map_160": r.src_file_160, "new_field_lon": float(r.src_field_lon_160),
               "v1_reproduced_from_my_replication": repro,
               "v1_pixels_not_from_new_map": int(other.sum()),
               "median_v1_minus_new_where_v1_used_other_map_MJy_sr": float(np.nanmedian(diff[other])) if other.any() else None,
               "max_abs_v1_minus_new_where_v1_used_other_map_MJy_sr": float(np.nanmax(np.abs(diff[other]))) if other.any() else None,
               "max_abs_v1_minus_new_where_v1_used_new_map": float(np.nanmax(np.abs(diff[(ids_img == new_idx)]))) if (ids_img == new_idx).any() else None,
               "v1_cutout_robust_scatter_MJy_sr": scat,
               "new_cutout_band_status_160": r.band_status_160}
        results.append(res)
        # panel 1: v1 cutout
        ax = axes[k, 0]
        y, _ = asinh_stretch(v1_file)
        ax.imshow(np.ma.masked_invalid(y), origin="lower", cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        if (ids_img >= 0).any() and len(set(ids_img.ravel()) - {-1}) > 1:
            ax.contour(ids_img.astype(float), levels=[i + 0.5 for i in range(int(ids_img.max()))],
                       colors="red", linewidths=1.0)
        ax.set_title(f"clump {cid}: v1 160 um ({v1['shape'][1]}x{v1['shape'][0]} px)", fontsize=6.5)
        # panel 2: map id
        ax = axes[k, 1]
        im = np.ma.masked_less(ids_img, 0)
        ax.imshow(im, origin="lower", cmap="Set1", vmin=0, vmax=8, interpolation="nearest")
        txt = "; ".join(f"{i}: l={t.longitude:g} ({int((ids_img == i).sum())} px)" for i, t in enumerate(v1["used"]))
        ax.set_title("v1 source map per pixel", fontsize=6.5)
        ax.set_xlabel(txt, fontsize=5.5)
        # panel 3: new 160 with v1 footprint
        ax = axes[k, 2]
        img = d["B"][160]
        y, _ = asinh_stretch(img)
        ax.imshow(np.ma.masked_invalid(y), origin="lower", cmap=cmap, vmin=0, vmax=1,
                  extent=(-0.5, 49.5, -0.5, 49.5), interpolation="nearest")
        w_new = d["wcs"]
        ny, nx = v1["shape"]
        ex = np.array([-0.5, nx - 0.5, nx - 0.5, -0.5, -0.5])
        ey = np.array([-0.5, -0.5, ny - 0.5, ny - 0.5, -0.5])
        lc, bc = v1["wcs"].pixel_to_world_values(ex, ey)
        xn, yn = w_new.wcs_world2pix(lc, bc, 0)
        ax.plot(xn, yn, color="white", lw=0.9)
        lgc, bgc = v1["lg"], v1["bg"]
        Xn, Yn = w_new.wcs_world2pix(lgc, bgc, 0)
        if len(set(ids_img.ravel()) - {-1}) > 1:
            ax.contour(Xn, Yn, ids_img.astype(float), levels=[i + 0.5 for i in range(int(ids_img.max()))],
                       colors="red", linewidths=1.0, linestyles="--")
        ax.set_xlim(-0.5, 49.5)
        ax.set_ylim(-0.5, 49.5)
        ax.set_title(f"new 160 um, ONE map (l={r.src_field_lon_160:g})", fontsize=6.5)
        ax.set_xlabel("white = v1 square; red dashed = v1 seam", fontsize=5.5)
        # panel 4: v1 - new
        ax = axes[k, 3]
        lim = max(1.0, float(np.nanpercentile(np.abs(diff), 99.5)))
        imd = ax.imshow(np.ma.masked_invalid(diff), origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim,
                        interpolation="nearest")
        med = res["median_v1_minus_new_where_v1_used_other_map_MJy_sr"]
        ax.set_title("v1 minus new, v1 grid (MJy/sr)", fontsize=6.5)
        ax.set_xlabel((f"v1 other-map pixels: median {med:+.0f} = {med / scat:+.1f} x local scatter" if med is not None
                       else "v1 used the same map everywhere"), fontsize=5.5)
        plt.colorbar(imd, ax=ax, fraction=0.046, pad=0.02).ax.tick_params(labelsize=5)
        res["step_over_local_scatter"] = (med / scat) if (med is not None and scat > 0) else None
        for a in axes[k]:
            a.set_xticks([])
            a.set_yticks([])
    fig.suptitle("Six clumps stitched from two maps at 160 um in v1: v1 cutout vs new single-map product "
                 "(clump ids shown; unblinded by construction)", fontsize=8)
    fig.subplots_adjust(left=0.02, right=0.94, top=0.945, bottom=0.03, wspace=0.12, hspace=0.3)
    fig.savefig(out_png, dpi=85)
    plt.close(fig)
    out_json.write_text(json.dumps(results, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=L.RUN / "outputs")
    ap.add_argument("--cache-dir", type=Path, default=L.RUN / "cache")
    args = ap.parse_args()
    out = args.out_dir
    sheets = out / "sheets"
    sheets.mkdir(exist_ok=True)
    cut_dir = out / "cutouts"
    parents = L.load_parents()
    man = pd.read_csv(out / "pilot_manifest.csv")
    sel = pd.read_csv(out / "pilot_selection.csv")
    rng = np.random.default_rng(L.SEED)
    keyrows = []
    rep = sorted(sel[sel.group.isin(["train_rep", "val_rep"])].clump_id.tolist())
    strs = sorted(sel[sel.group.str.startswith("stress")].clump_id.tolist())
    for tag, ids, per in (("rep", rep, ROWS_PER_PAGE), ("stress", strs, 10)):
        order = list(rng.permutation(ids))
        n_pages = int(np.ceil(len(order) / per))
        # balanced pages
        pages = np.array_split(np.arange(len(order)), n_pages)
        row_no = 1
        for pi, idx in enumerate(pages, 1):
            page_ids = [int(order[i]) for i in idx]
            fname = f"{tag}_page_{pi:02d}.png"
            make_page(sheets / fname, page_ids, row_no,
                      f"{'Representative' if tag == 'rep' else 'Stress'} clumps, blinded order, page {pi}/{n_pages} "
                      f"(rows {row_no}-{row_no + len(page_ids) - 1})", cut_dir, parents)
            for k, cid in enumerate(page_ids):
                s = sel[sel.clump_id == cid].iloc[0]
                mrow = man[man.clump_id == cid].iloc[0]
                keyrows.append({"sheet_file": fname, "row": row_no + k, "clump_id": cid, "group": s.group,
                                "label_group_cellD": s.label_group, "partition": s.partition, "lon_bin": s.lon_bin,
                                "pmw_glon_deg": s.pmw_glon_deg, "status": mrow.status,
                                "status_reasons": mrow.status_reasons, "why_selected": s.why})
            row_no += len(page_ids)
        print(f"wrote {n_pages} {tag} pages", flush=True)
    pd.DataFrame(keyrows).to_csv(sheets / "KEY_unblinded.csv", index=False)
    index = L.load_v1().make_tile_index()
    store = L.TileStore(args.cache_dir, max_open=8)
    res = stitched_sheet(man, sel, index, store, parents, cut_dir, sheets / "stitched160_comparison.png",
                         out / "stitched160_comparison.json", L.V1_CUTOUTS)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

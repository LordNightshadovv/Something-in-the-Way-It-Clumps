#!/usr/bin/env python3
"""Contact sheets for the by-eye check of option B (training / validation clumps only, l < 47).

Sets (all from ``outputs/cutouts``; every clump of every sheet has pmw_glon < 47):
 * ``recovered_page_XX.png``  every clump included under option B and excluded under strict A (status
   ``included_B_recovered``).  Per row: the five bands with the invalid pixels in cyan and outlined in lime,
   then, packed to the right, one panel for each band that has holes: the same band after the nearest-valid
   fill of ``model_input.py`` (same stretch; the old holes are outlined with a dashed lime line).
 * ``excluded_page_XX.png``  the clumps excluded under option B (a hole inside the target ellipse or a
   missing-pixel region connected to the map edge), one row each: five bands and a sixth panel that overlays
   the invalid pixels of the five bands.
 * ``bright_page_XX.png``  the 10 brightest complete clumps at 70 um and the 10 brightest at 250 um
   (pilot v1-maximum ranking), five bands and the ellipse.

Display: 70 and 160 um after subtracting the stored background (BKGVAL), SPIRE unsubtracted; asinh stretch
between the 1st and 99.7th percentile of each band's valid pixels (the filled panel reuses the band's limits).
White ellipse = target FWHM, white dashed = 1.5x; cyan x = other parent centres.  Rows are in random order
(seed 20261125) and are identified only by row number and clump id: no label, no group, no longitude.
Labels are in ``KEY_unblinded.csv`` (separate file).
"""
from __future__ import annotations

import argparse
import sys
import time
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

import model_input as M
import option_b_lib as O

L = O.L
BANDS = O.BANDS
TITLES = {70: "70 um (bkg-sub)", 160: "160 um (bkg-sub)", 250: "250 um", 350: "350 um", 500: "500 um"}
SEED = 20261125


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def stretch_limits(a: np.ndarray, lo_pct=1.0, hi_pct=99.7):
    v = a[np.isfinite(a)]
    if v.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(v, [lo_pct, hi_pct])
    if not hi > lo:
        hi = lo + 1.0
    return float(lo), float(hi)


def apply_stretch(a: np.ndarray, lo: float, hi: float, soft_frac: float = 0.1) -> np.ndarray:
    soft = soft_frac * (hi - lo)
    return np.arcsinh((np.clip(a, lo, hi) - lo) / soft) / np.arcsinh((hi - lo) / soft)


def ellipse_xy(a_fwhm, b_fwhm, pa_deg, scale=1.0, cx=0.0, cy=0.0, n=181):
    t = np.linspace(0, 2 * np.pi, n)
    a, b = scale * a_fwhm / 2.0, scale * b_fwhm / 2.0
    p = np.radians(pa_deg % 180.0)
    ex, ey = a * np.cos(t), b * np.sin(t)
    dx = cx + ex * np.cos(p) - ey * np.sin(p)
    dy = cy + ex * np.sin(p) + ey * np.cos(p)
    return L.CENTRE_PIX + dx / L.PIXSCALE, L.CENTRE_PIX + dy / L.PIXSCALE


def load(cid: int, cut_dir: Path) -> dict:
    s = M.read_stored_clump(cut_dir / f"clump_{cid:05d}.fits")
    hdr = s["header"]
    from astropy.io import fits
    from astropy.wcs import WCS
    with fits.open(cut_dir / f"clump_{cid:05d}.fits", memmap=False) as hd:
        s["wcs"] = WCS(hd["B350"].header)
    s["A"], s["B"], s["PA"] = hdr["FWHMA"], hdr["FWHMB"], hdr["PA"]
    return s


def disp_band(s: dict, b: int):
    """(stored display array with NaN, filled display array) after the display subtraction."""
    img = s["img"][b].astype(np.float64)
    bk = s["background"][b]
    sub = float(bk) if (b in L.SUBTRACT_BANDS and bk is not None and s["background_ok"][b]) else 0.0
    stored = img - sub
    if (~s["valid"][b]).any() and s["valid"][b].any():
        f, _ = M.nearest_valid_fill(img, s["valid"][b])
        filled = f - sub
    else:
        filled = stored.copy()
    return stored, filled


def outline_invalid(ax, invalid, ls="-", lw=0.7):
    if invalid.any():
        ax.contour(invalid.astype(float), levels=[0.5], colors="lime", linewidths=lw, linestyles=ls)


def draw_row(axes, cid, row_no, s, nb, kind, note):
    A, B, PA = s["A"], s["B"], s["PA"]
    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad("cyan")
    ex, ey = ellipse_xy(A, B, PA)
    ex15, ey15 = ellipse_xy(A, B, PA, 1.5)

    def decorate(ax, titles=None):
        ax.plot(ex, ey, color="white", lw=0.8)
        ax.plot(ex15, ey15, color="white", lw=0.5, ls="--", alpha=0.7)
        if len(nb):
            ax.plot(L.CENTRE_PIX + nb.dx / L.PIXSCALE, L.CENTRE_PIX + nb.dy / L.PIXSCALE, "x", color="cyan", ms=3.5, mew=0.9)
        ax.set_xlim(-0.5, 49.5)
        ax.set_ylim(-0.5, 49.5)
        ax.set_xticks([])
        ax.set_yticks([])
        if titles:
            ax.set_title(titles, fontsize=6.5, pad=2)

    holes_bands = [b for b in BANDS if (~s["valid"][b]).any()]
    for i, b in enumerate(BANDS):
        ax = axes[i]
        stored, filled = disp_band(s, b)
        lo, hi = stretch_limits(np.where(s["valid"][b], stored, np.nan))
        ax.imshow(np.ma.masked_invalid(apply_stretch(stored, lo, hi)), origin="lower", cmap=cmap, vmin=0, vmax=1,
                  extent=(-0.5, 49.5, -0.5, 49.5), interpolation="nearest")
        outline_invalid(ax, ~s["valid"][b])
        decorate(ax, TITLES[b] if row_no_first(axes) else None)
    if kind == "recovered":
        k = 0
        for b in holes_bands:
            if not s["valid"][b].any():
                continue
            stored, filled = disp_band(s, b)
            lo, hi = stretch_limits(np.where(s["valid"][b], stored, np.nan))
            axf = axes[5 + k]
            axf.imshow(apply_stretch(filled, lo, hi), origin="lower", cmap=cmap, vmin=0, vmax=1,
                       extent=(-0.5, 49.5, -0.5, 49.5), interpolation="nearest")
            outline_invalid(axf, ~s["valid"][b], ls="--", lw=0.6)
            decorate(axf, None)
            axf.text(0.04, 0.95, f"{b} um filled", transform=axf.transAxes, fontsize=6, color="white", va="top",
                     bbox=dict(facecolor="black", alpha=0.55, pad=1.2, lw=0))
            k += 1
    if kind == "excluded":
        ax = axes[5]
        rgb = np.full((50, 50, 3), 0.1)
        cols = {70: (0.2, 0.4, 1.0), 160: (0.2, 0.9, 0.4), 250: (1.0, 0.2, 0.2), 350: (1.0, 0.8, 0.1), 500: (0.9, 0.3, 0.9)}
        cnt = np.zeros((50, 50), int)
        for b in BANDS:
            inv = ~s["valid"][b]
            cnt += inv
            rgb[inv] = cols[b]
        rgb[cnt > 1] = (1.0, 1.0, 1.0)
        ax.imshow(rgb, origin="lower", extent=(-0.5, 49.5, -0.5, 49.5), interpolation="nearest")
        decorate(ax, "invalid px, all bands" if row_no_first(axes) else None)
    axes[0].set_ylabel(f"row {row_no}\nclump {cid}\n{note}", fontsize=6.5, rotation=0, ha="right", va="center", labelpad=4)


def row_no_first(axes):
    return getattr(axes[0], "_is_first_row", False)


def make_page(path: Path, ids, first_row: int, title: str, kind: str, cut_dir: Path, parents: pd.DataFrame,
              notes: dict, ncol: int):
    n = len(ids)
    cell = 1.32
    fig, axes = plt.subplots(n, ncol, figsize=(ncol * cell + 1.5, n * (cell + 0.04) + 0.85), squeeze=False)
    for k, cid in enumerate(ids):
        s = load(int(cid), cut_dir)
        nb = L.neighbour_table(parents, int(cid), s["wcs"])
        axes[k][0]._is_first_row = (k == 0)
        draw_row(axes[k], int(cid), first_row + k, s, nb, kind, notes.get(int(cid), ""))
        for j in range(ncol):
            if not axes[k][j].has_data():
                axes[k][j].axis("off")
    fig.suptitle(title, fontsize=9, y=0.995)
    legend = ("Each panel 150\"x150\", north up, west right. 70/160 um background-subtracted, SPIRE unsubtracted; asinh stretch per band "
              "(1st-99.7th pct of valid pixels). White ellipse = target FWHM, dashed = 1.5x; cyan x = other parent centres; cyan "
              "pixels = invalid (NaN), outlined in lime. ")
    legend += {"recovered": "Right panels: the bands that have holes after the nearest-valid fill, same stretch, old holes dashed.",
               "excluded": "Last panel: invalid pixels per band (blue 70, green 160, red 250, yellow 350, magenta 500, white = more than one band).",
               "bright": ""}[kind]
    fig.text(0.5, 0.004, legend, ha="center", va="bottom", fontsize=5.6, wrap=True)
    top = 1 - 0.55 / (n * (cell + 0.04) + 0.85)
    fig.subplots_adjust(left=1.35 / (ncol * cell + 1.5), right=0.995, top=top, bottom=0.45 / (n * (cell + 0.04) + 0.85),
                        wspace=0.04, hspace=0.07)
    fig.savefig(path, dpi=80)
    plt.close(fig)


def page_split(ids, per_page):
    n_pages = int(np.ceil(len(ids) / per_page))
    return np.array_split(np.arange(len(ids)), n_pages)


def labels_for(ids) -> pd.DataFrame:
    import loss_by_brightness as LB
    yl = LB.read_y_labels()
    ml = LB.read_master_labels_lt47()
    d = pd.DataFrame({"clump_id": ids}).merge(yl, on="clump_id", how="left").merge(ml, on="clump_id", how="left")
    use_y = d.y_split.notna()
    d["label_source"] = np.where(use_y, "y_v2_v3.1", "master_v1_v3")
    d["cellD_presence_eligible"] = np.where(use_y, d.y_presence_eligible, d.m_presence_eligible)
    d["cellD_presence"] = np.where(use_y, d.y_presence, d.m_presence)
    d["cellD_binary_eligible"] = np.where(use_y, d.y_binary_eligible, d.m_binary_eligible)
    d["cellD_binary_class"] = np.where(use_y, d.y_binary, d.m_binary)
    d.loc[~d.cellD_presence_eligible.astype(bool), "cellD_presence"] = np.nan
    d.loc[~d.cellD_binary_eligible.astype(bool), "cellD_binary_class"] = np.nan
    return d[["clump_id", "label_source", "cellD_presence_eligible", "cellD_presence", "cellD_binary_eligible",
              "cellD_binary_class", "m_presence", "m_binary"]].rename(columns={"m_presence": "master_v3_presence",
                                                                              "m_binary": "master_v3_binary_class"})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=O.RUN / "outputs")
    ap.add_argument("--rows-per-page", type=int, default=9)
    args = ap.parse_args()
    out = args.out_dir
    sheets = out / "sheets"
    sheets.mkdir(parents=True, exist_ok=True)
    cut = out / "cutouts"
    man = pd.read_csv(out / "affected_manifest.csv")
    assert (man.pmw_glon_deg < 47.0).all(), "a clump with l >= 47 is in the manifest"
    parents = L.load_parents()
    rng = np.random.default_rng(SEED)
    sets = {
        "recovered": man[man.status == "included_B_recovered"],
        "excluded": man[man.status == "excluded_B"],
        "bright": man[man.group.isin(["bright70", "bright250"])],
    }
    titles = {"recovered": "Recovered by option B (included under B, excluded under strict A)",
              "excluded": "Excluded under option B (hole in the target ellipse or missing pixels at the map edge)",
              "bright": "Brightest complete clumps (10 by v1 max at 70 um, 10 by v1 max at 250 um)"}
    keyrows = []
    max_holes = int(max((sum(getattr(r, f"n_invalid_{b}") > 0 for b in BANDS) for r in sets["recovered"].itertuples()), default=1))
    ncol_for = {"recovered": 5 + max_holes, "excluded": 6, "bright": 5}
    for kind, sub in sets.items():
        ids = sorted(sub.clump_id.tolist())
        order = [int(i) for i in rng.permutation(ids)]
        notes = {}
        for r in sub.itertuples():
            parts = [f"{b}:{getattr(r, f'n_invalid_{b}')}" for b in BANDS if getattr(r, f"n_invalid_{b}") > 0]
            txt = "invalid px " + ("\n".join(" ".join(parts[i:i + 2]) for i in range(0, len(parts), 2)) if parts else "none")
            if kind == "excluded":
                ell, edge = [], []
                for tok in str(r.reason_B).split(";"):
                    if tok.startswith("hole_in_ellipse"):
                        ell.append(tok.split(":")[1])
                    elif tok.startswith("map_edge"):
                        edge.append(tok.split(":")[1])
                txt += "\nB fails:"
                if ell:
                    txt += "\n hole in ellipse " + ",".join(ell)
                if edge:
                    txt += "\n map edge " + ",".join(edge)
            notes[int(r.clump_id)] = txt
        pages = page_split(order, args.rows_per_page if kind != "bright" else 10)
        row_no = 1
        for pi, idx in enumerate(pages, 1):
            page_ids = [order[i] for i in idx]
            fname = f"{kind}_page_{pi:02d}.png"
            make_page(sheets / fname, page_ids, row_no,
                      f"{titles[kind]} - blinded order, page {pi}/{len(pages)} (rows {row_no}-{row_no + len(page_ids) - 1})",
                      kind, cut, parents, notes, ncol_for[kind])
            for k, cid in enumerate(page_ids):
                keyrows.append({"sheet_file": fname, "row": row_no + k, "clump_id": cid, "sheet_set": kind})
            row_no += len(page_ids)
        log(f"{kind}: {len(ids)} clumps, {len(pages)} pages")
    key = pd.DataFrame(keyrows).merge(man[["clump_id", "group", "status", "in_pilot", "pmw_glon_deg", "section",
                                          "in_zero_buffer_set", "reason_B", "reason_strict", "v1_nov_incomplete",
                                          "v1_max70", "v1_max250"] + [f"n_invalid_{b}" for b in BANDS] +
                                         [f"n_invalid_ellipse_{b}" for b in BANDS] + [f"n_edge_{b}" for b in BANDS]],
                                      on="clump_id", how="left")
    key = key.merge(labels_for(key.clump_id.tolist()), on="clump_id", how="left")
    O.atomic_to_csv(key, sheets / "KEY_unblinded.csv")
    O.atomic_write_text(sheets / "KEY_README.txt",
                        "KEY_unblinded.csv maps sheet row -> clump id and carries the cell-D labels, group, status and reasons.\n"
                        "Do not open it before the first by-eye pass.  label_source: y_v2_v3.1 = model_ready_assembly_v2 y_ files "
                        "(v3.1 presence labels, zero-buffer clumps), master_v1_v3 = Nov 15 master catalogue (historical v3 labels) "
                        "for clumps outside the zero-buffer set.  Train/validation clumps only (pmw_glon < 47).\n")
    log("sheets written")


if __name__ == "__main__":
    main()

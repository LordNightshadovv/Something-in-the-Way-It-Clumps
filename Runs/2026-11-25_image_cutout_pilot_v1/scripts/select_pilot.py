#!/usr/bin/env python3
"""Select the 100-clump pilot (spec s.11): deterministic, seed 20261125.

Inputs (all read-only): the accepted parent table, the v1 coverage manifest and v1
cutouts (only for clumps with pmw_glon < 47), and the zero-buffer train/validation
id lists plus the *train and validation* label files of
``Runs/2026-11-21_model_ready_assembly_v2`` (cell D columns only).  The test y_ files
are never opened and no clump with pmw_glon >= 47 is selected or read.

Groups in table order (a clump counts once, in the first group that takes it):
  train_rep 48 | val_rep 24 | stress_incomplete_v1 8 | stress_stitched160_v1 6 |
  stress_largest 5 | stress_brightest70 4 | stress_crowded 5.
Random draws use one ``numpy.random.default_rng(20261125)`` in a fixed order, on
candidate lists sorted by clump_id; ordered groups (largest/brightest/crowded) take
extremes with ties broken by ascending clump_id.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.spatial import cKDTree

import cutout_lib as L

TRAIN_BINS = [17.0, 24.5, 32.0, 39.5, 47.0]
VAL_BINS = [10.0, 13.5, 17.0]
LABEL_GROUPS = ("presence0", "binary0", "binary1")
LON_LIMIT = 47.0           # no clump with pmw_glon >= 47 may be touched
GROUP_COUNTS = {"train_rep": 48, "val_rep": 24, "stress_incomplete_v1": 8,
                "stress_stitched160_v1": 6, "stress_largest": 5,
                "stress_brightest70": 4, "stress_crowded": 5}


def load_labels() -> pd.DataFrame:
    """Cell D label group for the zero-buffer train and validation clumps only."""
    cols = ["clump_id", "cell_D__has_detected_yso", "cell_D__binary_class",
            "cell_D__eligible_presence", "cell_D__eligible_binary_class"]
    frames = []
    for split in ("train", "validation"):
        ids = pd.read_csv(L.V2_OUT / f"ids_{split}_buffer_0arcmin.csv", usecols=["clump_id"])
        y = pd.read_csv(L.V2_OUT / f"y_{split}_buffer_0arcmin.csv", usecols=cols)
        if not np.array_equal(ids.clump_id.to_numpy(), y.clump_id.to_numpy()):
            raise ValueError(f"id/y order mismatch for {split}")
        y["split"] = split
        frames.append(y)
    y = pd.concat(frames, ignore_index=True)
    grp = np.full(len(y), "unlabelled", dtype=object)
    pres = (y.cell_D__eligible_presence == True) & (y.cell_D__has_detected_yso == 0)   # noqa: E712
    b0 = (y.cell_D__eligible_binary_class == True) & (y.cell_D__binary_class == 0)     # noqa: E712
    b1 = (y.cell_D__eligible_binary_class == True) & (y.cell_D__binary_class == 1)     # noqa: E712
    grp[pres.to_numpy()] = "presence0"
    grp[b0.to_numpy()] = "binary0"
    grp[b1.to_numpy()] = "binary1"
    if (pres & b0).any() or (pres & b1).any() or (b0 & b1).any():
        raise ValueError("label groups overlap")
    y["label_group"] = grp
    return y[["clump_id", "split", "label_group"]]


def v1_statistics(parents: pd.DataFrame, cache_csv: Path, refresh: bool = False) -> pd.DataFrame:
    """v1 side, status, 160 um map count and the v1 70 um maximum (clumps with l<47 only)."""
    man = pd.read_csv(L.V1_MANIFEST, usecols=["clump_id", "status", "source_160um", "source_70um"])
    man["v1_n160_maps"] = man.source_160um.fillna("").map(lambda s: s.count("image="))
    man = man.rename(columns={"status": "v1_status"})[["clump_id", "v1_status", "v1_n160_maps"]]
    df = parents.merge(man, on="clump_id", how="left", validate="one_to_one")
    df["v1_side_arcsec"] = 2.0 * L.ellipse_halfwidth_array(df.FWHMA, df.FWHMB, df.PA)
    if cache_csv.exists() and not refresh:
        cached = pd.read_csv(cache_csv)
        max70 = dict(zip(cached.clump_id, cached.v1_max70))
    else:
        max70 = {}
        for cid in df.loc[df.pmw_glon_deg < LON_LIMIT, "clump_id"]:
            with fits.open(L.V1_CUTOUTS / f"clump_{int(cid):05d}.fits", memmap=False) as hd:
                a = np.asarray(hd["B70"].data, float)
            max70[int(cid)] = float(np.nanmax(a)) if np.isfinite(a).any() else float("nan")
        pd.DataFrame({"clump_id": list(max70), "v1_max70": list(max70.values())}).to_csv(cache_csv, index=False)
    df["v1_max70"] = df.clump_id.map(max70)       # NaN for pmw_glon >= 47: never read
    return df


def crowding(parents: pd.DataFrame, field: float = 150.0) -> np.ndarray:
    """Number of OTHER parent centres inside the field square (|dx|,|dy| <= field/2),
    from the full 17,596-row table (gnomonic offsets about each clump)."""
    lon = parents.pmw_glon_deg.to_numpy()
    lat = parents.pmw_glat_deg.to_numpy()
    half = field / 2.0
    tree = cKDTree(np.c_[lon * np.cos(np.radians(lat)), lat])
    radius = (half * np.sqrt(2.0) + 30.0) / 3600.0
    pairs = tree.query_ball_point(np.c_[lon * np.cos(np.radians(lat)), lat], radius)
    l0, b0 = np.radians(lon), np.radians(lat)
    out = np.zeros(len(parents), int)
    for i, js in enumerate(pairs):
        js = np.array([j for j in js if j != i], int)
        if js.size == 0:
            continue
        dl = np.radians(lon[js]) - l0[i]
        bb = np.radians(lat[js])
        d = np.sin(b0[i]) * np.sin(bb) + np.cos(b0[i]) * np.cos(bb) * np.cos(dl)
        xi = np.cos(bb) * np.sin(dl) / d
        eta = (np.cos(b0[i]) * np.sin(bb) - np.sin(b0[i]) * np.cos(bb) * np.cos(dl)) / d
        dx = -np.degrees(xi) * 3600.0       # west positive
        dy = np.degrees(eta) * 3600.0
        out[i] = int(np.sum((np.abs(dx) <= half) & (np.abs(dy) <= half)))
    return out


def lon_bin_label(lon: float, edges) -> str:
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo <= lon < hi:
            return f"{lo:g}-{hi:g}"
    return "outside"


def select(parents: pd.DataFrame, labels: pd.DataFrame, v1: pd.DataFrame, n150: np.ndarray,
           seed: int = L.SEED) -> pd.DataFrame:
    """Pure selection function (testable): returns the pilot table."""
    rng = np.random.default_rng(seed)
    df = v1.copy()
    df["n_centres_150"] = n150
    df["section"] = df.pmw_glon_deg.map(L.assign_section)
    df = df.merge(labels, on="clump_id", how="left")
    df["in_zero_buffer_set"] = df.split.notna()
    df["label_group"] = df.label_group.fillna("not_in_zero_buffer_set")
    df = df.sort_values("clump_id").reset_index(drop=True)
    taken: set = set()
    rows = []

    def add(sub: pd.DataFrame, group: str, why_fn, lon_edges=None):
        for rank, r in enumerate(sub.itertuples(index=False), 1):
            rows.append({
                "clump_id": int(r.clump_id), "group": group, "partition": r.section,
                "lon_bin": lon_bin_label(r.pmw_glon_deg, lon_edges) if lon_edges else "",
                "label_group": r.label_group, "pmw_glon_deg": r.pmw_glon_deg,
                "pmw_glat_deg": r.pmw_glat_deg, "FWHMA": r.FWHMA, "FWHMB": r.FWHMB, "PA": r.PA,
                "v1_side_arcsec": r.v1_side_arcsec, "v1_max70": r.v1_max70, "v1_status": r.v1_status,
                "v1_n160_maps": r.v1_n160_maps, "n_centres_150": r.n_centres_150,
                "in_zero_buffer_set": bool(r.in_zero_buffer_set), "rank_in_group": rank,
                "why": why_fn(r, rank),
            })
            taken.add(int(r.clump_id))

    # Representative: train, then validation (table order); bins ascending, label groups in order.
    for group, split, edges in (("train_rep", "train", TRAIN_BINS), ("val_rep", "validation", VAL_BINS)):
        for lo, hi in zip(edges[:-1], edges[1:]):
            for lg in LABEL_GROUPS:
                cand = df[(df.split == split) & (df.label_group == lg) & (df.pmw_glon_deg >= lo)
                          & (df.pmw_glon_deg < hi) & (df.pmw_glon_deg < LON_LIMIT)
                          & ~df.clump_id.isin(taken)].sort_values("clump_id")
                pick = np.sort(rng.choice(len(cand), size=4, replace=False))
                sub = cand.iloc[pick]
                add(sub, group,
                    lambda r, k, lo=lo, hi=hi, lg=lg, n=len(cand):
                    f"random draw of 4 from {n} zero-buffer clumps, l in [{lo:g},{hi:g}), cell D {lg}",
                    lon_edges=edges)

    pool = df[(df.pmw_glon_deg < LON_LIMIT)]

    # Stress, random draws
    cand = pool[(pool.v1_status != "complete") & ~pool.clump_id.isin(taken)].sort_values("clump_id")
    sub = cand.iloc[np.sort(rng.choice(len(cand), size=8, replace=False))]
    add(sub, "stress_incomplete_v1",
        lambda r, k, n=len(cand): f"random draw of 8 from {n} v1 partial-coverage clumps with l<47")
    cand = pool[(pool.v1_n160_maps > 1) & ~pool.clump_id.isin(taken)].sort_values("clump_id")
    sub = cand.iloc[np.sort(rng.choice(len(cand), size=6, replace=False))]
    add(sub, "stress_stitched160_v1",
        lambda r, k, n=len(cand): f"random draw of 6 from {n} clumps with >1 map at 160um in v1 and l<47")

    # Stress, extremes (ties: ascending clump_id)
    def top(metric: str, k: int) -> pd.DataFrame:
        c = pool[~pool.clump_id.isin(taken) & pool[metric].notna()]
        c = c.sort_values([metric, "clump_id"], ascending=[False, True])
        return c.head(k)

    add(top("v1_side_arcsec", 5), "stress_largest",
        lambda r, k: f"rank {k} largest v1 square: side {r.v1_side_arcsec:.1f} arcsec")
    add(top("v1_max70", 4), "stress_brightest70",
        lambda r, k: f"rank {k} highest v1 70um maximum: {r.v1_max70:.4g} MJy/sr")
    add(top("n_centres_150", 5), "stress_crowded",
        lambda r, k: f"rank {k} most crowded: {r.n_centres_150} other parent centres in 150 arcsec")

    out = pd.DataFrame(rows)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=L.RUN / "outputs/pilot_selection.csv")
    ap.add_argument("--v1-stats", type=Path, default=L.RUN / "outputs/v1_cutout_stats.csv")
    ap.add_argument("--refresh-v1", action="store_true")
    args = ap.parse_args()
    parents = L.load_parents()
    labels = load_labels()
    v1 = v1_statistics(parents, args.v1_stats, args.refresh_v1)
    n150 = crowding(parents, 150.0)
    sel = select(parents, labels, v1, n150)

    # --- sanity ---
    counts = sel.group.value_counts().to_dict()
    assert all(counts[g] == n for g, n in GROUP_COUNTS.items()), counts
    assert len(sel) == 100 and sel.clump_id.is_unique
    assert (sel.pmw_glon_deg < LON_LIMIT).all()
    sel.to_csv(args.out, index=False)

    side = v1.v1_side_arcsec
    summary = {
        "seed": L.SEED, "n_selected": int(len(sel)), "group_counts": counts,
        "max_pmw_glon_selected": float(sel.pmw_glon_deg.max()),
        "label_group_counts": sel.groupby(["group", "label_group"]).size().rename("n").reset_index()
                                 .to_dict("records"),
        "overlap_with_earlier_groups_note": "clump counts once in the first group (table order) that takes it",
        "v1_side_check": {"median": float(side.median()), "p5": float(side.quantile(.05)),
                          "p95": float(side.quantile(.95)), "max": float(side.max())},
        "crowding_check_fraction_with_other_centre_in_150": float((n150 > 0).mean()),
        "stress_candidate_pools_l_lt_47": {
            "v1_incomplete": int(((v1.v1_status != "complete") & (v1.pmw_glon_deg < 47)).sum()),
            "v1_stitched160": int(((v1.v1_n160_maps > 1) & (v1.pmw_glon_deg < 47)).sum())},
    }
    (args.out.parent / "pilot_selection_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(sel.groupby("group").size())


if __name__ == "__main__":
    main()

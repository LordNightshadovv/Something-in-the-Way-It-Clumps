#!/usr/bin/env python3
"""PATCHED COPY (remediation S1, 2026-11-28) of Runs/2026-11-25_image_cutout_option_b_v1/scripts/rule_b_all.py.

Differences from the original (the original is hash-recorded by that run and is NOT edited):
  * The per-band checkpoints in ``--work-dir`` are ``cand_b{band}.npz`` read with ``allow_pickle=False``
    (``safe_cache.py``) instead of ``cand_b{band}.pkl`` read with ``pickle.load`` before the tag was compared.  The tag is
    compared first; on a mismatch the data members are not read.  Legacy ``.pkl`` files are never opened.
  * ``--out-dir`` is required (the original defaulted to the frozen run's outputs/), and writing inside the original run
    directory is refused.  ``option_b_lib`` and the pilot library are imported unmodified from the original scripts directory.
  * The checkpoint ``tag`` includes the sha of this (patched) file, so the legacy caches would not match anyway.
  Decision logic, validity evaluation and outputs are unchanged.

Original docstring:
Evaluate strict (A), option B and option C for ALL 17,596 accepted parents (policy v1.1 s.A, s.B).

Source-map validity only: for every parent, band and candidate source map the 50 x 50 x 3" grid is
tested against the map's validity (bilinear weight >= 1 - 1e-6).  No pixel value is read or
interpolated here, no label is read, no image is made.  The test section (l >= 47) is therefore
counted from validity alone, as the brief allows.

Per band the chosen map follows v1 section 4 (nearest complete map) and, when no map is complete,
v1.1 section B (fewest invalid pixels inside the target ellipse; most valid pixels in the field;
nearest field longitude; lowest field longitude).  The v1/pilot rule's map is recorded as well.

Per clump:
 strict (A)   every band has a complete single map (pilot rule) and the section support passes;
 option B     in every band no invalid pixel centre inside the FWHM ellipse (A.1) and no invalid
              pixel connected to the unobserved exterior of the source map (A.2), section support
              passes;
 option C     section support passes (every clump kept; fill + validity channel).  The strictly
              fillable variant also requires at least one valid pixel in every band.

Outputs (``--out-dir``): ``rule_b_all.csv``, ``rule_b_candidates.csv.gz``, ``rule_b_summary.json``,
``nov_incomplete_47.csv``.  Restartable: per-band results are checkpointed in ``--work-dir`` (``.npz``, no pickle).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
ORIGINAL_SCRIPTS = Path(__file__).resolve().parents[4] / "Runs" / "2026-11-25_image_cutout_option_b_v1" / "scripts"
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(ORIGINAL_SCRIPTS))       # option_b_lib (and, through it, the pilot library), unmodified

import numpy as np
import pandas as pd

import option_b_lib as O
from safe_cache import load_band_checkpoint, save_band_checkpoint

L = O.L
BANDS = O.BANDS
NTOT = O.NTOT
PARTS = ("validation", "train", "test")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------
# Decision logic (importable, tested on synthetic candidate tables)
# ----------------------------------------------------------------------------
def band_columns(parents: pd.DataFrame, band: int, cand: pd.DataFrame, n_missing_union: np.ndarray,
                 ell_count: np.ndarray) -> pd.DataFrame:
    """Per-parent columns of one band from its candidate table."""
    n = len(parents)
    b = band
    c = cand.copy()
    c["pass_B"] = (c.n_valid > 0) & (c.n_invalid_ellipse == 0) & (c.n_edge == 0)
    g = c.groupby("pid")
    n_cand = g.size().reindex(range(n), fill_value=0)
    n_complete = (c.n_valid == NTOT).groupby(c.pid).sum().reindex(range(n), fill_value=0).astype(int)
    n_pass = g.pass_B.sum().reindex(range(n), fill_value=0).astype(int)
    chB = O.pick_maps(c, "B").set_index("pid")
    chV = O.pick_maps(c, "v1").set_index("pid")
    out = pd.DataFrame(index=np.arange(n))
    out[f"n_cand_{b}"] = n_cand.to_numpy()
    out[f"n_complete_cand_{b}"] = n_complete.to_numpy()
    out[f"n_cand_B_pass_{b}"] = n_pass.to_numpy()
    has = out.index.isin(chB.index)
    nv = chB.n_valid.reindex(out.index)
    out[f"map_{b}"] = chB.tile.reindex(out.index).fillna("NONE")
    out[f"field_lon_{b}"] = chB.tile_lon.reindex(out.index)
    out[f"map_rule_{b}"] = np.where(~has, "none", np.where(nv == NTOT, "complete_nearest", "B_order"))
    out[f"n_valid_{b}"] = nv.fillna(0).astype(int)
    out[f"n_invalid_{b}"] = NTOT - out[f"n_valid_{b}"]
    out[f"n_invalid_ellipse_{b}"] = np.where(has, chB.n_invalid_ellipse.reindex(out.index).fillna(0), ell_count).astype(int)
    out[f"n_edge_{b}"] = chB.n_edge.reindex(out.index).fillna(0).astype(int)
    out[f"n_interior_{b}"] = chB.n_interior.reindex(out.index).fillna(0).astype(int)
    out[f"n_edge4_{b}"] = chB.n_edge4.reindex(out.index).fillna(0).astype(int)
    out[f"n_edge_in_ellipse_{b}"] = chB.n_edge_in_ellipse.reindex(out.index).fillna(0).astype(int)
    out[f"filled_frac_{b}"] = out[f"n_invalid_{b}"] / NTOT
    out[f"fill_gt5pct_{b}"] = out[f"filled_frac_{b}"] > O.FILL_FLAG_FRACTION
    out[f"v1_map_{b}"] = chV.tile.reindex(out.index).fillna("NONE")
    out[f"map_differs_v1_{b}"] = out[f"map_{b}"] != out[f"v1_map_{b}"]
    vpass = (chV.n_invalid_ellipse == 0) & (chV.n_edge == 0)
    out[f"B_pass_if_v1_map_{b}"] = vpass.reindex(out.index).fillna(False).astype(bool)
    # band-level verdicts (A.1, A.2)
    out[f"complete_{b}"] = out[f"n_complete_cand_{b}"] > 0
    out[f"no_valid_{b}"] = ~has
    out[f"hole_in_ellipse_{b}"] = has & (out[f"n_invalid_ellipse_{b}"] > 0)
    out[f"map_edge_{b}"] = has & (out[f"n_edge_{b}"] > 0)
    out[f"map_edge4_{b}"] = has & (out[f"n_edge4_{b}"] > 0)
    out[f"band_B_ok_{b}"] = has & ~out[f"hole_in_ellipse_{b}"] & ~out[f"map_edge_{b}"]
    out[f"band_class_{b}"] = np.select(
        [~has, out[f"n_invalid_{b}"] == 0, out[f"n_edge_{b}"] > 0],
        ["no_valid_pixels", "complete", "edge"], default="interior_holes_only")
    out[f"n_missing_union_{b}"] = n_missing_union
    return out


def clump_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Clump-level verdicts from the per-band columns plus section_support_pass."""
    d = df
    cols = lambda stem: [f"{stem}_{b}" for b in BANDS]  # noqa: E731
    d["strict_coverage"] = d[cols("complete")].all(axis=1)
    d["B_rule1_pass"] = ~d[cols("hole_in_ellipse")].any(axis=1) & ~d[cols("no_valid")].any(axis=1)
    d["B_rule2_pass"] = ~d[cols("map_edge")].any(axis=1)
    d["B_coverage"] = d[cols("band_B_ok")].all(axis=1)
    d["B_coverage_edge4"] = d["B_rule1_pass"] & ~d[cols("map_edge4")].any(axis=1)
    d["C_fillable"] = ~d[cols("no_valid")].any(axis=1)
    d["strict_A"] = d.strict_coverage & d.section_support_pass
    d["B_pass"] = d.B_coverage & d.section_support_pass
    d["C_pass"] = d.section_support_pass.astype(bool)
    d["C_pass_fillable"] = d.section_support_pass & d.C_fillable
    d["recovered_B"] = d.B_pass & ~d.strict_A
    d["B_but_not_strict_coverage"] = d.B_coverage & ~d.strict_coverage
    d["any_map_differs_v1"] = d[cols("map_differs_v1")].any(axis=1)
    d["B_coverage_if_v1_maps"] = d[cols("B_pass_if_v1_map")].all(axis=1)
    d["max_filled_frac"] = d[cols("filled_frac")].max(axis=1)
    d["fill_gt5pct_any"] = d[cols("fill_gt5pct")].any(axis=1)
    d["n_bands_with_holes"] = (d[cols("n_invalid")] > 0).sum(axis=1)
    # would a different candidate map pass in every band that currently fails B?
    d["B_rescued_by_other_map"] = (~d.B_coverage & d.C_fillable
                                   & np.all([(d[f"band_B_ok_{b}"] | (d[f"n_cand_B_pass_{b}"] > 0)) for b in BANDS], axis=0))

    def tokens_strict(r):
        t = [f"incomplete:{b}" for b in BANDS if not r[f"complete_{b}"]]
        if not r["section_support_pass"]:
            t.append("section_support_fail")
        return ";".join(t) if t else "included"

    def tokens_b(r):
        t = []
        for b in BANDS:
            if r[f"no_valid_{b}"]:
                t.append(f"no_valid_pixels:{b}")
                continue
            if r[f"hole_in_ellipse_{b}"]:
                t.append(f"hole_in_ellipse:{b}")
            if r[f"map_edge_{b}"]:
                t.append(f"map_edge:{b}")
        if not r["section_support_pass"]:
            t.append("section_support_fail")
        return ";".join(t) if t else "included"

    d["reason_strict"] = d.apply(tokens_strict, axis=1)
    d["reason_B"] = d.apply(tokens_b, axis=1)
    d["reason_C"] = np.where(d.C_pass_fillable, "included", np.where(d.section_support_pass, "no_valid_pixels", "section_support_fail"))
    return d


# ----------------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------------
def cascade(df: pd.DataFrame) -> dict:
    n = len(df)
    sp = df.section_support_pass
    out = {
        "n": int(n),
        "section_support_pass": int(sp.sum()), "section_support_fail": int((~sp).sum()),
        "coverage_strict_all_bands_complete": int(df.strict_coverage.sum()),
        "coverage_B": int(df.B_coverage.sum()),
        "strict_A": int(df.strict_A.sum()),
        "option_B": int(df.B_pass.sum()),
        "option_C": int(df.C_pass.sum()),
        "option_C_fillable": int(df.C_pass_fillable.sum()),
        "recovered_B_over_strict": int(df.recovered_B.sum()),
        "B_excluded": int((~df.B_pass).sum()),
        "B_excluded_for_coverage": int((~df.B_coverage).sum()),
        "B_excluded_for_coverage_among_support_pass": int((~df.B_coverage & sp).sum()),
        "B_coverage_but_section_support_fail": int((df.B_coverage & ~sp).sum()),
        "strict_coverage_but_section_support_fail": int((df.strict_coverage & ~sp).sum()),
        "B_excl_hole_in_ellipse_only": int((~df.B_rule1_pass & df.B_rule2_pass & df.C_fillable).sum()),
        "B_excl_map_edge_only": int((df.B_rule1_pass & ~df.B_rule2_pass).sum()),
        "B_excl_both_hole_in_ellipse_and_map_edge": int((~df.B_rule1_pass & ~df.B_rule2_pass & df.C_fillable).sum()),
        "B_excl_no_valid_pixels_in_a_band": int((~df.C_fillable).sum()),
    }
    return out


def per_band_losses(df: pd.DataFrame) -> dict:
    out = {}
    for b in BANDS:
        out[str(b)] = {
            "strict_incomplete": int((~df[f"complete_{b}"]).sum()),
            "hole_in_ellipse": int(df[f"hole_in_ellipse_{b}"].sum()),
            "map_edge": int(df[f"map_edge_{b}"].sum()),
            "no_valid_pixels": int(df[f"no_valid_{b}"].sum()),
            "B_fail_band": int((~df[f"band_B_ok_{b}"]).sum()),
            "has_holes_but_B_ok": int((df[f"band_B_ok_{b}"] & (df[f"n_invalid_{b}"] > 0)).sum()),
            "map_differs_from_v1_rule": int(df[f"map_differs_v1_{b}"].sum()),
            "rule_B_order_used": int((df[f"map_rule_{b}"] == "B_order").sum()),
        }
    return out


def fill_counts(df: pd.DataFrame, included: pd.Series) -> dict:
    d = df[included]
    out = {"n_included": int(len(d)),
           "n_any_band_filled": int((d.n_bands_with_holes > 0).sum()),
           "any_band_gt5pct": int(d.fill_gt5pct_any.sum()),
           "per_band_gt5pct": {str(b): int(d[f"fill_gt5pct_{b}"].sum()) for b in BANDS},
           "per_band_any_filled": {str(b): int((d[f"n_invalid_{b}"] > 0).sum()) for b in BANDS}}
    mf = d.max_filled_frac
    out["max_filled_fraction_bins"] = {
        "0": int((mf == 0).sum()), "(0,1%]": int(((mf > 0) & (mf <= 0.01)).sum()),
        "(1%,5%]": int(((mf > 0.01) & (mf <= 0.05)).sum()), "(5%,25%]": int(((mf > 0.05) & (mf <= 0.25)).sum()),
        "(25%,50%]": int(((mf > 0.25) & (mf <= 0.5)).sum()), ">50%": int((mf > 0.5).sum())}
    out["max_filled_fraction_max"] = float(mf.max()) if len(d) else None
    return out


def summarise(df: pd.DataFrame) -> dict:
    s: dict = {}
    s["definitions"] = {
        "strict_A": "every band has one complete single source map (pilot rule) and section support passes",
        "option_B": "chosen map per band (v1 s.4, v1.1 s.B): no invalid pixel centre inside the FWHM ellipse in any band; no invalid pixel connected to the exterior of the source map in any band; section support passes",
        "option_C": "section support passes (fill + validity channel for everything)",
        "option_C_fillable": "option C and at least one valid pixel in every band",
        "edge": "invalid grid pixel whose 2x2 bilinear stencil (weight > 2.5e-7) contains a source pixel outside the array or in an invalid component of the source map connected (8-neighbourhood) to the array border",
        "section_support": "150 arcsec square + 29.7 arcsec guard inside the section of the centre (pilot rule, unchanged by v1.1)",
        "sections_over_all_parents": "validation 10<=l<17, train 17<=l<47, test 47<=l<=60 (centre rule) over all 17,596 parents",
        "zero_buffer_set": "the 17,505 clumps of ids_{train,validation,test}_buffer_0arcmin.csv",
    }
    allp = {p: cascade(df[df.section == p]) for p in PARTS}
    allp["total"] = cascade(df)
    s["all_parents_by_section"] = allp
    zb = df[df.in_zero_buffer_set]
    zbp = {p: cascade(zb[zb.zero_buffer_partition == p]) for p in PARTS}
    zbp["total"] = cascade(zb)
    s["zero_buffer_set_by_partition"] = zbp
    # per-band losses, by partition (counts of clumps; all parents, support-independent)
    s["per_band_losses_all_parents_by_section"] = {p: per_band_losses(df[df.section == p]) for p in PARTS}
    s["per_band_losses_all_parents_by_section"]["total"] = per_band_losses(df)
    # B-exclusion reason counts by partition (tokens)
    reasons = {}
    for p in PARTS + ("total",):
        sub = df if p == "total" else df[df.section == p]
        tok = sub.reason_B[~sub.B_coverage].str.split(";").explode()
        tok = tok.str.replace(r":\d+$", "", regex=True)
        reasons[p] = tok.value_counts().to_dict()
    s["B_exclusion_tokens_all_parents_by_section"] = reasons
    # fill fractions
    s["fill_fraction"] = {
        "option_B_included_all_parents": {p: fill_counts(df[df.section == p], df.B_pass[df.section == p]) for p in PARTS},
        "option_C_included_all_parents": {p: fill_counts(df[df.section == p], df.C_pass_fillable[df.section == p]) for p in PARTS},
    }
    s["fill_fraction"]["option_B_included_zero_buffer"] = {
        p: fill_counts(zb[zb.zero_buffer_partition == p], zb.B_pass[zb.zero_buffer_partition == p]) for p in PARTS}
    s["fill_fraction"]["option_C_included_zero_buffer"] = {
        p: fill_counts(zb[zb.zero_buffer_partition == p], zb.C_pass_fillable[zb.zero_buffer_partition == p]) for p in PARTS}
    # map choice changes
    mc = {"parent_bands_where_map_differs_from_v1_rule": int(sum(df[f"map_differs_v1_{b}"].sum() for b in BANDS)),
          "clumps_with_any_difference": int(df.any_map_differs_v1.sum()),
          "per_band": {str(b): int(df[f"map_differs_v1_{b}"].sum()) for b in BANDS},
          "by_section": {p: int(df.any_map_differs_v1[df.section == p].sum()) for p in PARTS},
          "clumps_where_inclusion_under_B_changes_because_of_map_choice": int(
              ((df.B_coverage != df.B_coverage_if_v1_maps)).sum()),
          "clumps_B_coverage_pass_only_with_B_maps": int((df.B_coverage & ~df.B_coverage_if_v1_maps).sum()),
          "clumps_B_coverage_pass_only_with_v1_maps": int((~df.B_coverage & df.B_coverage_if_v1_maps).sum()),
          "B_excluded_but_another_candidate_map_would_pass_in_failing_bands": int(df.B_rescued_by_other_map.sum()),
          "B_rescued_by_other_map_by_section": {p: int(df.B_rescued_by_other_map[df.section == p].sum()) for p in PARTS}}
    s["map_choice"] = mc
    s["connectivity_sensitivity_4_vs_8"] = {
        "clumps_B_coverage_pass_8": int(df.B_coverage.sum()), "clumps_B_coverage_pass_4": int(df.B_coverage_edge4.sum()),
        "clumps_differing": int((df.B_coverage != df.B_coverage_edge4).sum())}
    return s


def nov_incomplete_table(df: pd.DataFrame, comp: pd.DataFrame) -> pd.DataFrame:
    ids = O.v1_incomplete_ids()
    t = df[df.clump_id.isin(ids)].copy()
    keep = ["clump_id", "pmw_glon_deg", "section", "in_zero_buffer_set", "strict_coverage", "B_coverage",
            "section_support_pass", "strict_A", "B_pass", "recovered_B", "reason_strict", "reason_B",
            "shared_entity_component_id", "shared_entity_component_size", "shared_identity_crosses_sections"]
    keep += [f"n_invalid_{b}" for b in BANDS] + [f"n_invalid_ellipse_{b}" for b in BANDS]
    keep += [f"n_edge_{b}" for b in BANDS]
    return t[keep].sort_values("clump_id").reset_index(drop=True)


def nov_summary(t: pd.DataFrame) -> dict:
    out = {"n_total": int(len(t))}
    for p in PARTS + ("total",):
        s = t if p == "total" else t[t.section == p]
        out[p] = {"n": int(len(s)), "strict_coverage_pass": int(s.strict_coverage.sum()),
                  "B_coverage_pass_return": int(s.B_coverage.sum()),
                  "of_returning_section_support_pass": int((s.B_coverage & s.section_support_pass).sum()),
                  "of_returning_section_support_fail": int((s.B_coverage & ~s.section_support_pass).sum()),
                  "final_B_pass": int(s.B_pass.sum()),
                  "returning_in_shared_identity_component_crossing_sections": int(
                      (s.B_coverage & s.shared_identity_crosses_sections.astype(bool)).sum()),
                  "returning_clump_ids": (s.clump_id[s.B_coverage].tolist() if p in ("validation", "train")
                                          else "counted only (test and total)"),
                  "not_returning_reasons": s.reason_B[~s.B_coverage].str.replace(r":\d+", "", regex=True)
                  .str.split(";").explode().value_counts().to_dict()}
    return out


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, required=True, help="must be outside the original run directory")
    ap.add_argument("--cache-dir", type=Path, required=True, help="tile validity (+ exterior) cache, outside the run")
    ap.add_argument("--work-dir", type=Path, required=True, help="per-band checkpoints, outside the run")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true", help="ignore checkpoints")
    ap.add_argument("--bands", type=int, nargs="*", default=list(BANDS), help="debug: subset of bands")
    args = ap.parse_args()
    t0 = time.time()
    if args.out_dir.resolve().is_relative_to(O.RUN.resolve()):
        raise SystemExit(f"refusing to write inside the original run directory {O.RUN}")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    parents = L.load_parents()
    n = len(parents)
    index = L.load_v1().make_tile_index()
    if not L.tiles_share_frame(index):
        raise SystemExit("tile WCS frames differ; the shared-frame shortcut does not apply")
    log("validating / filling tile-validity cache (signature check against source files)")
    L.precompute_valid_masks(index, args.cache_dir, workers=args.workers)
    ext_store = O.ExteriorStore(args.cache_dir, max_open=6)
    tag = {"parents_sha": O.sha256_file(L.PARENT_CSV)[:16], "lib_sha": O.sha256_file(Path(O.__file__))[:16],
           "script_sha": O.sha256_file(Path(__file__))[:16]}
    ellipses = O.ellipse_masks(parents)
    ell_count = ellipses.sum(1)
    log(f"ellipses done, grid points for {n} parents")
    import coverage_all as CA   # pilot script: grid_points only (module-level code is definitions)
    ra_f, dec_f = args.work_dir / "grid_ra.npy", args.work_dir / "grid_dec.npy"
    if ra_f.exists() and dec_f.exists() and not args.force:
        ra, dec = np.load(ra_f), np.load(dec_f)
        if ra.shape != (n, NTOT):
            raise SystemExit("stale grid-point cache")
    else:
        ra, dec = CA.grid_points(parents, index[70][0])
        np.save(ra_f.with_name("grid_ra.tmp.npy"), ra)
        np.save(dec_f.with_name("grid_dec.tmp.npy"), dec)
        ra_f.with_name("grid_ra.tmp.npy").replace(ra_f)
        dec_f.with_name("grid_dec.tmp.npy").replace(dec_f)
    log("grid points ready")

    cand_by_band, union_by_band = {}, {}
    for band in args.bands:
        ck = args.work_dir / f"cand_b{band}.npz"
        if not args.force:
            loaded = load_band_checkpoint(ck, tag)          # tag compared before any data member is read; no pickle
            if loaded is not None:
                cand_by_band[band], union_by_band[band] = loaded
                log(f"band {band}: checkpoint loaded ({len(loaded[0])} candidate rows)")
                continue
        log(f"band {band}: evaluating {len(index[band])} maps")
        cand, un = O.eval_band_candidates(
            band, index[band],
            valid_provider=lambda t: L.load_valid_mask(t, args.cache_dir)[0],
            ext_provider=lambda t, c: ext_store.get(t, c),
            parents=parents, ra=ra, dec=dec, ellipses=ellipses, log=lambda m: None)
        save_band_checkpoint(ck, tag, cand, un)
        cand_by_band[band], union_by_band[band] = cand, un
        log(f"band {band}: {len(cand)} candidate rows, {int((cand.n_valid == NTOT).sum())} complete (parent,map) pairs")
    if list(args.bands) != list(BANDS):
        log("debug subset of bands: stopping before assembly")
        return

    # --- assemble ---------------------------------------------------------------------------
    base = parents[["clump_id", "pmw_glon_deg", "pmw_glat_deg", "FWHMA", "FWHMB", "PA"]].copy()
    base["section"] = base.pmw_glon_deg.map(L.assign_section)
    zb = O.zero_buffer_membership()
    base = base.merge(zb, on="clump_id", how="left")
    base["in_zero_buffer_set"] = base.zero_buffer_partition.notna()
    comp = O.load_components()
    base = base.merge(comp[["clump_id", "shared_entity_component_id", "shared_entity_component_size",
                            "shared_identity_crosses_sections"]], on="clump_id", how="left")
    base["v1_nov_incomplete"] = base.clump_id.isin(O.v1_incomplete_ids())
    sb = L.support_bounds(base.pmw_glon_deg.to_numpy(), base.pmw_glat_deg.to_numpy())
    base["support_glon_min"], base["support_glon_max"], base["support_glat_min"], base["support_glat_max"] = sb
    base["section_support_pass"] = [L.support_within_section(s, a, b) for s, a, b in
                                    zip(base.section, base.support_glon_min, base.support_glon_max)]
    base["n_ellipse_pixels"] = ell_count
    frames = [base]
    for band in BANDS:
        frames.append(band_columns(parents, band, cand_by_band[band], union_by_band[band], ell_count))
    df = pd.concat(frames, axis=1)
    df = clump_columns(df)
    O.atomic_to_csv(df, args.out_dir / "rule_b_all.csv")
    allc = pd.concat([cand_by_band[b].assign(clump_id=parents.clump_id.to_numpy()[cand_by_band[b].pid.to_numpy()])
                      for b in BANDS], ignore_index=True)
    allc = allc.drop(columns=["pid"])
    cols = ["clump_id", "band", "tile", "tile_lon", "parent_lon", "n_valid", "n_invalid_ellipse", "n_edge",
            "n_interior", "n_edge4", "n_edge_in_ellipse"]
    O.atomic_to_csv(allc[cols], args.out_dir / "rule_b_candidates.csv.gz", compression="gzip")
    log(f"wrote rule_b_all.csv ({len(df)} rows) and rule_b_candidates.csv.gz ({len(allc)} rows)")

    # --- pilot reconciliation ----------------------------------------------------------------
    pil = pd.read_csv(O.PILOT_COVERAGE_CSV)
    assert (pil.clump_id.to_numpy() == df.clump_id.to_numpy()).all()
    recon = {"pilot_file": str(O.PILOT_COVERAGE_CSV.relative_to(O.ROOT)), "mismatches": {}}
    for b in BANDS:
        mism_complete = df[f"complete_{b}"].to_numpy() != pil[f"single_complete_{b}"].to_numpy()
        both = df[f"complete_{b}"].to_numpy() & pil[f"single_complete_{b}"].to_numpy()
        fld = np.where(both, ~np.isclose(df[f"field_lon_{b}"].to_numpy(float), pil[f"single_field_lon_{b}"].to_numpy(float)), False)
        mu = df[f"n_missing_union_{b}"].to_numpy() != pil[f"n_missing_union_{b}"].to_numpy()
        recon["mismatches"][str(b)] = {"single_complete": int(mism_complete.sum()),
                                       "single_field_lon_when_complete": int(fld.sum()),
                                       "n_missing_union": int(mu.sum()),
                                       "clump_ids_single_complete": df.clump_id[mism_complete].tolist()[:20]}
    recon["strict_coverage_mismatch"] = int((df.strict_coverage.to_numpy() != pil.single_all5.to_numpy()).sum())
    recon["strict_A_vs_pilot_main_sample_eligible_mismatch"] = int((df.strict_A.to_numpy() != pil.main_sample_eligible.to_numpy()).sum())
    recon["section_support_mismatch"] = int((df.section_support_pass.to_numpy() != pil.section_support_pass.to_numpy()).sum())
    recon["section_mismatch"] = int((df.section.to_numpy() != pil.section.to_numpy()).sum())
    zbs = df[df.in_zero_buffer_set]
    recon["zero_buffer_strict_final"] = {p: int(zbs.strict_A[zbs.zero_buffer_partition == p].sum()) for p in PARTS}
    recon["zero_buffer_strict_final_total"] = int(zbs.strict_A.sum())
    recon["pilot_reported"] = {"validation": 2802, "train": 11152, "test": 3425, "total": 17379}
    recon["equal_to_pilot_17379"] = bool(recon["zero_buffer_strict_final_total"] == 17379 and
                                         recon["zero_buffer_strict_final"] == {"validation": 2802, "train": 11152, "test": 3425})
    recon["all_parents_strict_A_total"] = int(df.strict_A.sum())

    summ = summarise(df)
    nt = nov_incomplete_table(df, comp)
    O.atomic_to_csv(nt, args.out_dir / "nov_incomplete_47.csv")
    summ["nov_incomplete_47"] = nov_summary(nt)
    summ["pilot_reconciliation"] = recon
    summ["n_parents"] = int(n)
    summ["elapsed_seconds"] = round(time.time() - t0, 1)
    O.atomic_write_text(args.out_dir / "rule_b_summary.json", json.dumps(summ, indent=2, default=O.json_default) + "\n")
    log("summary written")
    for p in PARTS + ("total",):
        c = summ["all_parents_by_section"][p]
        print(p, {k: c[k] for k in ("n", "strict_A", "option_B", "option_C", "option_C_fillable", "recovered_B_over_strict")})
    print("zero-buffer:", {p: {k: summ["zero_buffer_set_by_partition"][p][k] for k in ("n", "strict_A", "option_B", "option_C")}
                          for p in PARTS + ("total",)})
    print("pilot reconciliation:", {k: v for k, v in recon.items() if k not in ("mismatches",)})
    print("nov 47:", summ["nov_incomplete_47"])


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Extract the clumps that option B concerns (training/validation sections only, l < 47).

Groups (each clump counted once, in this order):
 * ``affected``: every parent with pmw_glon < 47 that has no single complete map in at least one band
   at 150" (the strict rule fails), including the 44 clumps whose November v1 cutouts were incomplete;
 * ``bright70`` / ``bright250``: the 10 brightest complete clumps by the v1 cutout maximum at 70 / 250 um
   (pilot statistics, l < 47 only), restricted to zero-buffer clumps that are strict-complete, pass section
   support and are not pilot clumps.  A clump already taken at 70 um is skipped at 250 um.

Format: the pilot FITS layout (``B70..B500`` float32 MJy/sr unsubtracted, NaN where invalid, ``M70..M500``,
``ELLIPSE``, ``BKGMASK``, CHECKSUM/DATASUM) with extra option-B header cards.  Pixels are never filled in
the files (see ``model_input.py``).  Maps are chosen with spec v1 section 4 and v1.1 section B.  Nothing
with pmw_glon >= 47 is read or extracted; the script refuses to run if the selection contains one.

Restartable by re-running: every FITS is written atomically and the whole build takes about a minute with a
filled tile cache, so an interrupted run is simply repeated; the manifest is written last.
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

import option_b_lib as O

L = O.L
BANDS = O.BANDS


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def select(out: Path) -> pd.DataFrame:
    rb = pd.read_csv(out / "rule_b_all.csv")
    rb = rb[rb.pmw_glon_deg < 47.0]
    pilot = set(pd.read_csv(O.PILOT_MANIFEST, usecols=["clump_id"]).clump_id)
    st70 = pd.read_csv(O.PILOT_OUT / "v1_cutout_stats.csv")
    st250 = pd.read_csv(O.PILOT_OUT / "v1_cutout_stats_250um.csv")
    rb = rb.merge(st70, on="clump_id", how="left").merge(st250, on="clump_id", how="left")
    rb["in_pilot"] = rb.clump_id.isin(pilot)
    rows = []
    aff = rb[~rb.strict_coverage].sort_values("clump_id")
    for r in aff.itertuples():
        rows.append((int(r.clump_id), "affected_incomplete", f"incomplete in a band at 150 arcsec: {r.reason_strict}", 0))
    taken = set(aff.clump_id)
    pool = rb[rb.in_zero_buffer_set & rb.strict_A & ~rb.in_pilot & ~rb.clump_id.isin(taken)]
    for name, col in (("bright70", "v1_max70"), ("bright250", "v1_max250")):
        top = pool[~pool.clump_id.isin(taken)].sort_values(col, ascending=False).head(10)
        for k, r in enumerate(top.itertuples(), 1):
            rows.append((int(r.clump_id), name, f"rank {k} by v1 max at {name[6:]} um = {getattr(r, col):.6g} MJy/sr", k))
            taken.add(int(r.clump_id))
    sel = pd.DataFrame(rows, columns=["clump_id", "group", "why", "rank"])
    assert not sel.clump_id.duplicated().any()
    assert (rb.set_index("clump_id").loc[sel.clump_id, "pmw_glon_deg"] < 47.0).all()
    return sel.merge(rb[["clump_id", "in_pilot", "v1_max70", "v1_max250"]], on="clump_id")


def manifest_row(prod: dict, sel_row, rb_row, verdict: dict, status: str, rel: str) -> dict:
    r = {"clump_id": prod["clump_id"], "group": sel_row.group, "why_selected": sel_row.why, "in_pilot": bool(sel_row.in_pilot),
         "pmw_glon_deg": prod["lon"], "pmw_glat_deg": prod["lat"], "FWHMA": prod["A"], "FWHMB": prod["B"], "PA": prod["PA"],
         "section": rb_row.section, "in_zero_buffer_set": bool(rb_row.in_zero_buffer_set),
         "section_support_pass": bool(rb_row.section_support_pass),
         "strict_coverage": bool(verdict["strict_coverage"]), "B_coverage": bool(verdict["B_coverage"]),
         "strict_A": bool(verdict["strict_coverage"] and rb_row.section_support_pass),
         "B_pass": bool(verdict["B_coverage"] and rb_row.section_support_pass),
         "status": status, "reason_B": rb_row.reason_B, "reason_strict": rb_row.reason_strict,
         "v1_nov_incomplete": bool(rb_row.v1_nov_incomplete),
         "v1_max70": sel_row.v1_max70, "v1_max250": sel_row.v1_max250,
         "n_other_centres_in_field": prod["n_centres_in_field"], "cutout_file": rel}
    for b in BANDS:
        res, bi = prod["bands"][b], prod["binfo"][b]
        k = prod["bkg"][b]["1p5"]
        r[f"band_status_{b}"] = res.status
        r[f"map_{b}"] = res.tile.image_path.name if res.tile is not None else "NONE"
        r[f"field_lon_{b}"] = res.tile.longitude if res.tile is not None else np.nan
        r[f"map_rule_{b}"] = bi["map_rule"]
        r[f"v1_rule_map_{b}"] = bi["v1_rule_tile"] or "NONE"
        r[f"n_invalid_{b}"] = bi["n_invalid"]
        r[f"n_invalid_ellipse_{b}"] = bi["n_invalid_ellipse"]
        r[f"n_edge_{b}"] = bi["n_edge"]
        r[f"n_interior_{b}"] = bi["n_interior"]
        r[f"filled_frac_{b}"] = bi["n_invalid"] / O.NTOT
        r[f"bkg_{b}_1p5"] = k["value"]
        r[f"bkg_sig_{b}"] = k["scatter"]
        r[f"bkg_n_{b}_1p5"] = k["n_input"]
        r[f"peak_value_{b}"] = prod["stats"][b]["peak_value"]      # valid pixels only (NaN elsewhere)
    return r


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=O.RUN / "outputs")
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    out = args.out_dir
    t0 = time.time()
    sel = select(out)
    sel.to_csv(out / "affected_selection.csv", index=False)
    if args.limit:
        sel = sel.head(args.limit)
    log(f"selected {len(sel)} clumps: {sel.group.value_counts().to_dict()}")
    rb = pd.read_csv(out / "rule_b_all.csv").set_index("clump_id", drop=False)
    parents = L.load_parents()
    pidx = parents.set_index("clump_id")
    index = L.load_v1().make_tile_index()
    if not L.tiles_share_frame(index):
        raise SystemExit("tile WCS frames differ")
    L.precompute_valid_masks(index, args.cache_dir, workers=args.workers)
    store = L.TileStore(args.cache_dir, max_open=12)
    ext_store = O.ExteriorStore(args.cache_dir)
    p1, p11 = O.sha256_file(O.POLICY_V1), O.sha256_file(O.POLICY_V1_1)
    import build_pilot as BP
    cut = out / "cutouts"
    rows = []
    for k, s in enumerate(sel.itertuples(index=False)):
        cid = int(s.clump_id)
        prow = pidx.loc[cid]
        row = {"clump_id": cid, "pmw_glon_deg": float(prow.pmw_glon_deg), "pmw_glat_deg": float(prow.pmw_glat_deg),
               "FWHMA": float(prow.FWHMA), "FWHMB": float(prow.FWHMB), "PA": float(prow.PA)}
        if row["pmw_glon_deg"] >= 47.0:
            raise SystemExit("refusing to extract a clump with pmw_glon >= 47")
        prod = O.build_clump_product_b(row, parents, index, store, ext_store)
        verdict = O.option_b_decision(prod)
        r = rb.loc[cid]
        # consistency with the whole-sample evaluation
        for b in BANDS:
            bi, res = prod["binfo"][b], prod["bands"][b]
            nm = res.tile.image_path.name if res.tile is not None else "NONE"
            if (nm != r[f"map_{b}"] or bi["n_invalid"] != r[f"n_invalid_{b}"]
                    or bi["n_invalid_ellipse"] != r[f"n_invalid_ellipse_{b}"] or bi["n_edge"] != r[f"n_edge_{b}"]):
                raise SystemExit(f"clump {cid} band {b}: builder disagrees with rule_b_all.csv "
                                 f"({nm} {bi['n_invalid']} {bi['n_invalid_ellipse']} {bi['n_edge']} vs "
                                 f"{r[f'map_{b}']} {r[f'n_invalid_{b}']} {r[f'n_invalid_ellipse_{b}']} {r[f'n_edge_{b}']})")
        if bool(verdict["strict_coverage"]) != bool(r.strict_coverage) or bool(verdict["B_coverage"]) != bool(r.B_coverage):
            raise SystemExit(f"clump {cid}: verdict disagrees with rule_b_all.csv")
        status = ("included_strict" if verdict["strict_coverage"] and r.section_support_pass else
                  "included_B_recovered" if verdict["B_coverage"] and r.section_support_pass else
                  "excluded_B")
        reasons = [] if r.reason_B == "included" else str(r.reason_B).split(";")
        conv = {b: BP.pacs_factor(prod["bands"][b].tile or index[b][0]) for b in L.SUBTRACT_BANDS}
        path = cut / f"clump_{cid:05d}.fits"
        O.write_option_b_fits(prod, path, p1, p11, status, reasons, r.section, bool(r.section_support_pass),
                              BP.ORIG_UNITS, conv, verdict)
        try:
            relpath = str(path.relative_to(O.RUN))
        except ValueError:                      # a scratch --out-dir (used to verify a rebuild)
            relpath = str(path.relative_to(out.parent))
        rows.append(manifest_row(prod, s, r, verdict, status, relpath))
        if (k + 1) % 20 == 0 or k + 1 == len(sel):
            log(f"{k + 1}/{len(sel)} clumps built")
    man = pd.DataFrame(rows).sort_values("clump_id")
    O.atomic_to_csv(man, out / "affected_manifest.csv")
    summ = {"n": int(len(man)), "groups": man.group.value_counts().to_dict(), "status": man.status.value_counts().to_dict(),
            "status_by_group": man.groupby(["group", "status"]).size().rename("n").reset_index().to_dict("records"),
            "n_in_pilot": int(man.in_pilot.sum()), "policy_v1_sha256": p1, "policy_v1_1_sha256": p11,
            "elapsed_seconds": round(time.time() - t0, 1)}
    O.atomic_write_text(out / "affected_build_summary.json", json.dumps(summ, indent=2, default=O.json_default) + "\n")
    print(json.dumps(summ, indent=2, default=O.json_default))


if __name__ == "__main__":
    main()

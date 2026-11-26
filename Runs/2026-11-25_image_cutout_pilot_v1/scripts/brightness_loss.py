#!/usr/bin/env python3
"""Are the clumps lost at 150" the bright ones?  (counting only, clumps with pmw_glon < 47)

Brightness = maximum of the v1 cutout (unsubtracted MJy/sr) at 70 um (``v1_cutout_stats.csv``) and at
250 um (read here, ``B250`` extension).  Only v1 cutouts of parents with pmw_glon < 47 are opened, so the
test section (l >= 47) is NOT covered by this analysis by design.  No labels are read.

"Lost" = not main-sample-eligible at 150": some band without a complete single source map, or the
support (150" + 29.7" guard) leaves the clump's section (``single_map_coverage_all.csv``).
Populations: all 14,146 parents with l < 47, and the 14,072 of them in the zero-buffer train+validation set
(ids files).  Outputs: ``outputs/v1_cutout_stats_250um.csv`` and ``outputs/brightness_vs_loss.json``.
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
from astropy.io import fits

import cutout_lib as L

TOPS = (10, 20, 50, 100, 200, 500)


def max250(ids, cache_csv: Path) -> dict:
    if cache_csv.exists():
        c = pd.read_csv(cache_csv)
        return dict(zip(c.clump_id, c.v1_max250))
    out = {}
    for cid in ids:
        with fits.open(L.V1_CUTOUTS / f"clump_{int(cid):05d}.fits", memmap=False) as hd:
            a = np.asarray(hd["B250"].data, float)
        out[int(cid)] = float(np.nanmax(a)) if np.isfinite(a).any() else float("nan")
    pd.DataFrame({"clump_id": list(out), "v1_max250": list(out.values())}).to_csv(cache_csv, index=False)
    return out


def reason(r) -> str:
    if r.main_sample_eligible:
        return "kept"
    if not r.union_all5:
        return "missing_in_every_map"
    if not r.single_all5:
        return "union_ok_no_single_map"
    return "section_support_fail_only"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=L.RUN / "outputs")
    args = ap.parse_args()
    out = args.out_dir
    cov = pd.read_csv(out / "single_map_coverage_all.csv")
    st = pd.read_csv(out / "v1_cutout_stats.csv")
    df = cov[cov.pmw_glon_deg < 47.0].merge(st, on="clump_id", how="left")
    assert len(df) == 14146 and df.v1_max70.notna().all()
    m250 = max250(df.clump_id.tolist(), out / "v1_cutout_stats_250um.csv")
    df["v1_max250"] = df.clump_id.map(m250)
    v1m = pd.read_csv(L.V1_MANIFEST, usecols=["clump_id", "status"]).rename(columns={"status": "v1_status"})
    df = df.merge(v1m, on="clump_id")
    df["lost"] = ~df.main_sample_eligible
    df["reason"] = [reason(r) for r in df.itertuples()]
    band_cols = {b: ~df[f"single_complete_{b}"] for b in L.BANDS}
    for b in L.BANDS:
        df[f"fail_{b}"] = band_cols[b]
    res = {"scope": "pmw_glon < 47 only (v1 cutouts of l >= 47 are not opened)",
           "populations": {}}
    for pname, pop in (("all_l_lt_47", df), ("zero_buffer_train_validation", df[df.in_zero_buffer_set])):
        pop = pop.copy()
        entry = {"n": int(len(pop)), "n_lost": int(pop.lost.sum()), "fraction_lost": float(pop.lost.mean()),
                 "lost_by_reason": pop.reason[pop.lost].value_counts().to_dict(),
                 "median_v1_max70_lost": float(pop.v1_max70[pop.lost].median()),
                 "median_v1_max70_kept": float(pop.v1_max70[~pop.lost].median()),
                 "median_v1_max250_lost": float(pop.v1_max250[pop.lost].median()),
                 "median_v1_max250_kept": float(pop.v1_max250[~pop.lost].median())}
        for metric in ("v1_max70", "v1_max250"):
            rank = pop[metric].rank(ascending=False, method="first")
            tops = {}
            for n in TOPS:
                top = pop[rank <= n]
                tops[str(n)] = {"n_lost": int(top.lost.sum()), "fraction_lost": float(top.lost.mean()),
                                "by_reason": top.reason[top.lost].value_counts().to_dict(),
                                "bands_failing_single_map_among_lost": {
                                    str(b): int(top[f"fail_{b}"][top.lost].sum()) for b in L.BANDS}}
            entry[f"top_n_by_{metric}"] = tops
            lost_top100 = pop[(rank <= 100) & pop.lost].assign(rank=rank).sort_values("rank")
            entry[f"lost_among_top100_by_{metric}"] = [
                {"rank": int(r.rank), "clump_id": int(r.clump_id), "pmw_glon_deg": float(r.pmw_glon_deg),
                 "v1_status": r.v1_status, "reason": r.reason,
                 "bands_without_single_map": [b for b in L.BANDS if getattr(r, f"fail_{b}")],
                 "value": float(getattr(r, metric))} for r in lost_top100.itertuples()]
        res["populations"][pname] = entry
    (out / "brightness_vs_loss.json").write_text(json.dumps(res, indent=2) + "\n")
    for pname, e in res["populations"].items():
        print(pname, "n", e["n"], "lost", e["n_lost"], f"({100 * e['fraction_lost']:.2f}%)", e["lost_by_reason"])
        print("  median max70 lost/kept", round(e["median_v1_max70_lost"]), round(e["median_v1_max70_kept"]),
              " max250 lost/kept", round(e["median_v1_max250_lost"]), round(e["median_v1_max250_kept"]))
        for metric in ("v1_max70", "v1_max250"):
            print("  top-N by", metric, {n: (v["n_lost"], v["by_reason"]) for n, v in e[f"top_n_by_{metric}"].items()})


if __name__ == "__main__":
    main()

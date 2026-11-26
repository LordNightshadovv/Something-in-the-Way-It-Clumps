"""Step 4b: extra selection facts: bright end of complete (all-five-band v1) clumps vs the 'brightest at 70 um' stress group;
location clustering of the tie-broken crowded clumps.  Writes checkE_extra.json"""
import json, os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xlib as X
from s04_selection_checks import read_v1

if __name__ == "__main__":
    par = pd.read_csv(X.PARENTS)
    cov = pd.read_csv(X.V1OUT + "/footprint_coverage_manifest.csv").merge(par[["clump_id", "pmw_glon_deg"]], on="clump_id")
    cand = cov[(cov.pmw_glon_deg >= 10) & (cov.pmw_glon_deg < 47)]
    with Pool(8) as p:
        rows = p.map(read_v1, [int(c) for c in cand.clump_id], chunksize=64)
    v1 = pd.DataFrame(rows, columns=["clump_id", "m70", "m70m", "nf", "n", "hw", "all5"])
    c = cand.merge(v1, on="clump_id")
    sel = pd.read_csv(X.PILOT_OUT + "/pilot_selection.csv")
    bright = sel[sel.group == "stress_brightest70"].clump_id
    comp = c[c.status == "complete"].sort_values("m70", ascending=False)
    out = {}
    out["brightest70_group_all_v1_partial"] = bool(c[c.clump_id.isin(bright)].status.ne("complete").all())
    out["brightest70_group_values"] = c[c.clump_id.isin(bright)].m70.round(1).tolist()
    out["top5_complete_v1_clumps_by_max70"] = comp.head(5)[["clump_id", "m70"]].round(1).to_dict("records")
    out["rank_of_best_complete_clump_in_all_candidates"] = int((c.m70 > comp.m70.iloc[0]).sum()) + 1
    out["n_v1_partial_in_top50_of_max70"] = int(c.sort_values("m70", ascending=False).head(50).status.ne("complete").sum())
    crowd = sel[sel.group == "stress_crowded"][["clump_id", "pmw_glon_deg", "pmw_glat_deg", "n_centres_150"]]
    out["crowded_group_lon_range_deg"] = [float(crowd.pmw_glon_deg.min()), float(crowd.pmw_glon_deg.max())]
    out["crowded_tied_picks"] = crowd.sort_values("clump_id").to_dict("records")
    json.dump(out, open(X.EVID + "/checkE_extra.json", "w"), indent=1)
    print(json.dumps(out, indent=1))

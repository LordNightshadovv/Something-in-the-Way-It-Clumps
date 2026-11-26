"""Step 4 (check E): the 100-clump pilot selection.

Uses only: policy section 11, pilot_selection.csv, the parent table, train/validation y_ files and
ids (zero-buffer partitions) of the model-ready assembly v2, and the v1 cutout FITS + v1 coverage
manifest (outputs only).  No test-partition y_ file is opened.  Test ids are not used.

Outputs: checkE_selection.json, checkE_selection_rows.csv, checkE_rank_tables.csv
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xlib as X  # noqa: E402

V1 = X.V1OUT
EXPECT = {"train_rep": 48, "val_rep": 24, "stress_incomplete_v1": 8, "stress_stitched160_v1": 6,
          "stress_largest": 5, "stress_brightest70": 4, "stress_crowded": 5}
ORDER = list(EXPECT)


def read_v1(cid):
    p = "%s/cutouts/clump_%05d.fits" % (V1, cid)
    with fits.open(p, memmap=False) as f:
        b = np.array(f["B70"].data, float)
        m = np.array(f["M70"].data).astype(bool)
        halfw = f[0].header["HALFW"]
        all5 = f[0].header["ALL5VAL"]
    fin = np.isfinite(b)
    return (cid, float(np.nanmax(b)) if fin.any() else np.nan,
            float(np.nanmax(np.where(m, b, np.nan))) if (fin & m).any() else np.nan,
            int(fin.sum()), int(b.size), float(halfw), bool(all5))


if __name__ == "__main__":
    sel = pd.read_csv(X.PILOT_OUT + "/pilot_selection.csv")
    par = pd.read_csv(X.PARENTS)
    par["section"] = np.where(par.pmw_glon_deg < 17, "validation",
                              np.where(par.pmw_glon_deg < 47, "train", "test"))
    R = {}
    # ------------------------------------------------------------------ counts, strata, l>=47
    R["n_rows"] = int(len(sel))
    R["group_counts_mine"] = {g: int((sel.group == g).sum()) for g in ORDER}
    R["group_counts_expected"] = EXPECT
    R["group_counts_ok"] = R["group_counts_mine"] == EXPECT
    R["unique_clump_ids"] = int(sel.clump_id.nunique())
    R["duplicate_ids"] = sel.clump_id[sel.clump_id.duplicated(keep=False)].tolist()
    m = sel.merge(par[["clump_id", "pmw_glon_deg", "section"]].rename(
        columns={"pmw_glon_deg": "glon_parent", "section": "section_parent"}), on="clump_id", how="left")
    R["max_glon_selected"] = float(m.glon_parent.max())
    R["n_selected_l_ge_47"] = int((m.glon_parent >= 47).sum())
    R["n_selected_l_lt_10"] = int((m.glon_parent < 10).sum())
    R["glon_matches_parent_table"] = bool(np.allclose(m.glon_parent, m.pmw_glon_deg, atol=1e-6))
    R["partition_matches_my_section"] = bool((m.partition == m.section_parent).all())
    # strata
    bins_t = [(17, 24.5), (24.5, 32), (32, 39.5), (39.5, 47)]
    bins_v = [(10, 13.5), (13.5, 17)]
    # labels from train/validation y_ files only
    ylab = {}
    zero_ids = {}
    for sp in ("train", "validation"):
        y = pd.read_csv("%s/y_%s_buffer_0arcmin.csv" % (X.ASSEMBLY, sp))
        ids = pd.read_csv("%s/ids_%s_buffer_0arcmin.csv" % (X.ASSEMBLY, sp))
        assert (y.clump_id.values == ids.clump_id.values).all()
        p0 = (y.cell_D__has_detected_yso == 0) & (y.cell_D__eligible_presence == True)  # noqa: E712
        b0 = (y.cell_D__binary_class == 0) & (y.cell_D__eligible_binary_class == True)  # noqa: E712
        b1 = (y.cell_D__binary_class == 1) & (y.cell_D__eligible_binary_class == True)  # noqa: E712
        lab = np.where(p0, "presence0", np.where(b0, "binary0", np.where(b1, "binary1", "other")))
        for c, l in zip(y.clump_id.values, lab):
            ylab[int(c)] = l
        zero_ids[sp] = set(y.clump_id.astype(int))
    zero_all = zero_ids["train"] | zero_ids["validation"]
    sel["label_mine"] = [ylab.get(int(c), "not_in_zero_buffer_set") for c in sel.clump_id]
    sel["in_zero_mine"] = [int(c) in zero_all for c in sel.clump_id]
    R["label_group_agrees_with_y_files"] = int((sel.label_mine == sel.label_group).sum())
    R["label_group_disagree_rows"] = sel[sel.label_mine != sel.label_group][["clump_id", "group", "label_group", "label_mine"]].to_dict("records")
    R["in_zero_buffer_set_agrees"] = int((sel.in_zero_mine == sel.in_zero_buffer_set).sum())
    R["not_in_zero_buffer_by_group"] = sel[~sel.in_zero_mine].group.value_counts().to_dict()
    R["not_in_zero_buffer_ids"] = sel[~sel.in_zero_mine].clump_id.tolist()
    R["other_label_rows"] = sel[sel.label_mine == "other"].clump_id.tolist()

    def lonbin(l, bins):
        for lo, hi in bins:
            if lo <= l < hi:
                return "%g-%g" % (lo, hi)
        return None

    strata = {}
    ok = True
    for g, bins, part in (("train_rep", bins_t, "train"), ("val_rep", bins_v, "validation")):
        s = sel[sel.group == g].merge(par[["clump_id", "pmw_glon_deg"]], on="clump_id", suffixes=("", "_p"))
        s["bin_mine"] = s.pmw_glon_deg_p.map(lambda l: lonbin(l, bins))
        tab = s.groupby(["bin_mine", "label_mine"]).size()
        strata[g] = {"%s|%s" % k: int(v) for k, v in tab.items()}
        ok &= (tab.shape[0] == len(bins) * 3) and (tab == 4).all()
        ok &= bool((s.bin_mine.str.replace("-", "-") == s.lon_bin.str.replace(" ", "")).all()) if False else True
        strata[g + "_lon_bin_label_agrees"] = bool((s.bin_mine.map(lambda x: x.replace(".0", "")) ==
                                                    s.lon_bin.map(lambda x: x.replace(".0", ""))).all())
        strata[g + "_all_in_zero_buffer"] = bool(s.in_zero_buffer_set.all())
        strata[g + "_partition_correct"] = bool((s.partition == part).all())
    R["strata"] = strata
    R["strata_all_cells_equal_4"] = bool(ok)
    # pool sizes for representative cells
    pool_rows = []
    for g, bins, sps in (("train_rep", bins_t, ["train"]), ("val_rep", bins_v, ["validation"])):
        for lo, hi in bins:
            for lg in ("presence0", "binary0", "binary1"):
                ids = [c for c in par.clump_id[(par.pmw_glon_deg >= lo) & (par.pmw_glon_deg < hi)]
                       if int(c) in zero_all and ylab.get(int(c)) == lg]
                w = sel[(sel.group == g) & (sel.lon_bin.str.replace(".0", "", regex=False) == ("%g-%g" % (lo, hi))) &
                        (sel.label_group == lg)].why
                import re
                npool = int(re.search(r"from (\d+) ", w.iloc[0]).group(1)) if len(w) else None
                pool_rows.append(dict(group=g, lo=lo, hi=hi, label_group=lg, pool_mine=len(ids), pool_stated=npool,
                                      agree=len(ids) == npool))
    R["rep_pool_sizes"] = pool_rows
    R["rep_pool_sizes_all_agree"] = all(r["agree"] for r in pool_rows)

    # ------------------------------------------------------------------ v1-derived quantities
    cov = pd.read_csv(V1 + "/footprint_coverage_manifest.csv")
    cov["n160"] = cov.source_160um.map(lambda s: len(str(s).split(";")))
    cov = cov.merge(par[["clump_id", "pmw_glon_deg", "pmw_glat_deg", "FWHMA", "FWHMB", "PA"]], on="clump_id")
    cand = cov[(cov.pmw_glon_deg >= 10) & (cov.pmw_glon_deg < 47)].copy()
    R["n_candidates_10_le_l_lt_47"] = int(len(cand))
    with Pool(8) as p:
        rows = p.map(read_v1, [int(c) for c in cand.clump_id], chunksize=64)
    v1 = pd.DataFrame(rows, columns=["clump_id", "v1max70_finite", "v1max70_masked", "n_finite70", "n70", "halfw_hdr", "all5_hdr"])
    cand = cand.merge(v1, on="clump_id")
    # own bounding-square half-width of the FWHM ellipse (semi-axes FWHM/2; A axis at PA from west toward north)
    th = np.radians(cand.PA.values)
    a = 0.5 * cand.FWHMA.values
    b = 0.5 * cand.FWHMB.values
    hw_u = np.sqrt((a * np.cos(th)) ** 2 + (b * np.sin(th)) ** 2)
    hw_v = np.sqrt((a * np.sin(th)) ** 2 + (b * np.cos(th)) ** 2)
    cand["side_mine"] = 2 * np.maximum(hw_u, hw_v)
    R["bounding_square_vs_v1_header_max_abs_diff_arcsec"] = float(np.abs(cand.side_mine - 2 * cand.halfw_hdr).max())
    R["bounding_square_vs_v1_header_n_diff_gt_1e-3"] = int((np.abs(cand.side_mine - 2 * cand.halfw_hdr) > 1e-3).sum())
    # crowding: other parent centres within the 150" field
    ll = par.pmw_glon_deg.values
    bb = par.pmw_glat_deg.values
    Vall = X.lb2vec(ll, bb)
    tree = cKDTree(Vall)
    chord = 2 * np.sin(np.radians(110.0 / 3600) / 2)
    cid2row = {int(c): i for i, c in enumerate(par.clump_id.values)}
    crowd_sq = []
    crowd_circ = []
    for c in cand.clump_id.values:
        i = cid2row[int(c)]
        nb = [j for j in tree.query_ball_point(Vall[i], chord) if j != i]
        if not nb:
            crowd_sq.append(0)
            crowd_circ.append(0)
            continue
        u, v, d = X.uv_of_points(ll[nb], bb[nb], ll[i], bb[i])
        crowd_sq.append(int(((np.abs(u) <= 75) & (np.abs(v) <= 75)).sum()))
        crowd_circ.append(int((np.hypot(u, v) <= 75).sum()))
    cand["crowd_square"] = crowd_sq
    cand["crowd_circle75"] = crowd_circ
    cand["partial_v1"] = cand.status != "complete"
    cand["stitched160_v1"] = cand.n160 > 1
    # compare with selection columns
    s2 = sel.merge(cand[["clump_id", "side_mine", "halfw_hdr", "v1max70_finite", "v1max70_masked", "crowd_square", "crowd_circle75",
                         "partial_v1", "stitched160_v1", "n160", "status"]], on="clump_id", how="left")
    R["sel_v1_side_max_abs_diff"] = float(np.abs(s2.v1_side_arcsec - s2.side_mine).max())
    R["sel_v1_max70_vs_nanmax_finite_max_rel_diff"] = float((np.abs(s2.v1_max70 - s2.v1max70_finite) / np.abs(s2.v1max70_finite).clip(lower=1e-30)).max())
    R["sel_v1_max70_vs_nanmax_masked_max_rel_diff"] = float((np.abs(s2.v1_max70 - s2.v1max70_masked) / np.abs(s2.v1max70_masked).clip(lower=1e-30)).max())
    R["sel_n_centres_150_agrees_square"] = int((s2.n_centres_150 == s2.crowd_square).sum())
    R["sel_n_centres_150_agrees_circle75"] = int((s2.n_centres_150 == s2.crowd_circle75).sum())
    R["sel_v1_status_agrees"] = int((s2.v1_status == s2.status).sum())
    R["sel_v1_n160_agrees"] = int((s2.v1_n160_maps == s2.n160).sum())

    # ------------------------------------------------------------------ pools for random stress groups
    prior_ids = {}
    taken = set()
    for g in ORDER:
        prior_ids[g] = set(taken)
        taken |= set(sel[sel.group == g].clump_id.astype(int))
    # incomplete / stitched pools
    pool_inc = cand[cand.partial_v1]
    pool_st = cand[cand.stitched160_v1]
    R["pool_incomplete_v1_l_lt_47"] = int(len(pool_inc))
    R["pool_stitched160_v1_l_lt_47"] = int(len(pool_st))
    R["pool_stitched160_after_removing_earlier_groups"] = int((~pool_st.clump_id.isin(prior_ids["stress_stitched160_v1"])).sum())
    R["pool_incomplete_after_removing_earlier_groups"] = int((~pool_inc.clump_id.isin(prior_ids["stress_incomplete_v1"])).sum())
    import re
    R["stated_pool_incomplete"] = int(re.search(r"from (\d+) ", sel[sel.group == "stress_incomplete_v1"].why.iloc[0]).group(1))
    R["stated_pool_stitched"] = int(re.search(r"from (\d+) ", sel[sel.group == "stress_stitched160_v1"].why.iloc[0]).group(1))
    R["incomplete_members_all_in_pool"] = bool(sel[sel.group == "stress_incomplete_v1"].clump_id.isin(pool_inc.clump_id).all())
    R["stitched_members_all_in_pool"] = bool(sel[sel.group == "stress_stitched160_v1"].clump_id.isin(pool_st.clump_id).all())
    R["n_v1_partial_all_l"] = int((cov.status != "complete").sum())
    R["n_v1_partial_l_ge_47"] = int(((cov.status != "complete") & (cov.merge(par[["clump_id", "pmw_glon_deg"]], on="clump_id", suffixes=("", "_p")).pmw_glon_deg_p >= 47)).sum())

    # ------------------------------------------------------------------ rank-based groups
    rank_tables = []
    for g, metric, k in (("stress_largest", "side_mine", 5), ("stress_brightest70", "v1max70_finite", 4),
                         ("stress_crowded", "crowd_square", 5)):
        pool = cand[~cand.clump_id.isin(prior_ids[g])].sort_values(metric, ascending=False)
        top = pool.head(k + 5)[["clump_id", metric, "partial_v1", "pmw_glon_deg"]].copy()
        top["group"] = g
        top["rank_mine"] = np.arange(1, len(top) + 1)
        top["selected"] = top.clump_id.isin(sel[sel.group == g].clump_id)
        rank_tables.append(top.rename(columns={metric: "metric_value"}).assign(metric=metric))
        chosen = sel[sel.group == g].sort_values("rank_in_group").clump_id.tolist()
        topk = pool.head(k).clump_id.tolist()
        vals = pool[metric].values
        kth = vals[k - 1]
        n_ge = int((vals >= kth).sum())
        n_gt = int((vals > kth).sum())
        R[g] = dict(
            chosen_in_rank_order=chosen, top_k_mine=[int(c) for c in topk],
            set_equal=set(chosen) == set(topk), order_equal=chosen == [int(c) for c in topk],
            kth_value=float(kth), n_clumps_with_value_gt_kth=n_gt, n_clumps_with_value_ge_kth=n_ge,
            boundary_tie=bool(n_ge > k),
            every_chosen_value_ge_kth_and_no_unchosen_gt=bool(
                set(pool[pool[metric] > kth].clump_id.astype(int)) <= set(chosen)),
            next_best_unchosen=[(int(c), float(v)) for c, v in zip(pool.clump_id.values[k:k + 3], vals[k:k + 3])],
            chosen_ranks_in_my_ordering=[int(np.where(pool.clump_id.values == c)[0][0]) + 1 if c in set(pool.clump_id) else None for c in chosen],
            chosen_values=[float(pool.loc[pool.clump_id == c, metric].iloc[0]) if c in set(pool.clump_id) else None for c in chosen])
        # sensitivity: ignoring removal of earlier groups
        pool_all = cand.sort_values(metric, ascending=False)
        R[g]["top_k_without_removing_earlier_groups"] = [int(c) for c in pool_all.head(k).clump_id]
        R[g]["earlier_group_clumps_that_would_rank_in_top_k"] = [int(c) for c in pool_all.head(k).clump_id
                                                                if int(c) in prior_ids[g]]
    pd.concat(rank_tables).to_csv(X.EVID + "/checkE_rank_tables.csv", index=False)
    # is the crowded tie-break explainable? list all clumps tied at k-th value
    pool = cand[~cand.clump_id.isin(prior_ids["stress_crowded"])]
    tied = pool[pool.crowd_square == R["stress_crowded"]["kth_value"]]
    R["stress_crowded"]["n_tied_at_kth_value"] = int(len(tied))
    R["stress_crowded"]["tied_ids_head"] = tied.clump_id.head(20).astype(int).tolist()
    # circle definition sensitivity
    pool_c = pool.sort_values("crowd_circle75", ascending=False)
    R["stress_crowded"]["top5_if_circle75_definition"] = pool_c.head(5).clump_id.astype(int).tolist()
    sel.to_csv(X.EVID + "/checkE_selection_rows.csv", index=False)
    with open(X.EVID + "/checkE_selection.json", "w") as f:
        json.dump(R, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps(R, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))[:12000])

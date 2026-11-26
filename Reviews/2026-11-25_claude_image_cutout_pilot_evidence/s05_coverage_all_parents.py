"""Step 5 (check F): recompute single-map and union completeness plus section support for ALL
17,596 accepted parents from the raw maps with my own bilinear/validity code, then compare with
single_map_coverage_all.csv, and recompute the headline counts of coverage_summary.json from the CSV.

Outputs: checkF_parent_recompute.csv, checkF_coverage.json
Run: PYTHONDONTWRITEBYTECODE=1 python -I s05_coverage_all_parents.py
"""
import json
import os
import sys
import time
import multiprocessing as mp

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xlib as X  # noqa: E402

W_THR = 1.0 - 1e-6
VECS = None
VCEN = None
IDX = None


def worker(task):
    band, ei = task
    e = IDX[band][ei]
    sm = X.SrcMap(e, band, need_img=False)
    px, py = sm.vec_to_pix0(VCEN)
    mar = 80
    cand = np.where(np.isfinite(px) & (px > -mar) & (px < sm.W + mar) & (py > -mar) & (py < sm.H + mar))[0]
    nvalid = np.zeros(cand.size, np.int32)
    valid = np.zeros((cand.size, 2500), bool)
    for s in range(0, cand.size, 400):
        ci = cand[s:s + 400]
        v = VECS[ci].reshape(-1, 3)
        _, wv, _, _ = sm.interp(v, with_value=False)
        ok = (wv >= W_THR).reshape(ci.size, 2500)
        valid[s:s + 400] = ok
        nvalid[s:s + 400] = ok.sum(axis=1)
    keep = nvalid > 0
    return band, e["name"], e["lon"], cand[keep], nvalid[keep], np.packbits(valid[keep], axis=1)


if __name__ == "__main__":
    t0 = time.time()
    X.set_frame("fk5")
    par = pd.read_csv(X.PARENTS)
    N = len(par)
    csv = pd.read_csv(X.PILOT_OUT + "/single_map_coverage_all.csv")
    assert (csv.clump_id.values == par.clump_id.values).all()
    l = par.pmw_glon_deg.values
    b = par.pmw_glat_deg.values
    VCEN = X.gal2eq_vec(X.lb2vec(l, b))
    VECS = np.empty((N, 2500, 3))
    XI, ETA = X.target_grid_tangent()
    for i in range(N):
        vg = X.tangent_to_vec(XI, ETA, l[i], b[i])
        VECS[i] = X.gal2eq_vec(vg).reshape(-1, 3)
    print("grid vectors done", round(time.time() - t0), "s", flush=True)
    IDX = X.build_map_index()
    tasks = [(bd, i) for bd in X.BANDS for i in range(len(IDX[bd]))]
    nv = {bd: {} for bd in X.BANDS}  # band -> map name -> dict(parent idx -> nvalid)
    union = {bd: np.zeros((N, 2500), bool) for bd in X.BANDS}
    union4 = {bd: np.zeros((N, 2500), bool) for bd in X.BANDS}
    info = {bd: [] for bd in X.BANDS}  # per band list of (map name, lon, idx array, nvalid array)
    with mp.get_context("fork").Pool(8) as p:
        for k, (bd, nm, lon, cidx, nvalid, packed) in enumerate(p.imap_unordered(worker, tasks)):
            valid = np.unpackbits(packed, axis=1)[:, :2500].astype(bool)
            union[bd][cidx] |= valid
            near4 = np.abs(l[cidx] - lon) <= 4.0
            union4[bd][cidx[near4]] |= valid[near4]
            info[bd].append((nm, lon, cidx, nvalid))
            if (k + 1) % 20 == 0:
                print("maps done", k + 1, "/", len(tasks), round(time.time() - t0), "s", flush=True)
    out = pd.DataFrame(dict(clump_id=par.clump_id.values, glon=l, glat=b))
    for bd in X.BANDS:
        ncomp = np.zeros(N, int)
        best_nv = np.zeros(N, int)
        near_lon = np.full(N, np.nan)
        near_d = np.full(N, np.inf)
        ntouch = np.zeros(N, int)
        for nm, lon, cidx, nvalid in info[bd]:
            ntouch[cidx] += 1
            best_nv[cidx] = np.maximum(best_nv[cidx], nvalid)
            full = nvalid == 2500
            ci = cidx[full]
            ncomp[ci] += 1
            d = np.abs(l[ci] - lon)
            upd = d < near_d[ci]
            near_d[ci[upd]] = d[upd]
            near_lon[ci[upd]] = lon
        out["single_complete_%d" % bd] = ncomp > 0
        out["single_field_lon_%d" % bd] = near_lon
        out["n_complete_maps_%d" % bd] = ncomp
        out["union_complete_%d" % bd] = union[bd].all(axis=1)
        out["n_missing_union_%d" % bd] = (~union[bd]).sum(axis=1)
        out["union4_complete_%d" % bd] = union4[bd].all(axis=1)
        out["n_missing_union4_%d" % bd] = (~union4[bd]).sum(axis=1)
        out["best_single_nvalid_%d" % bd] = best_nv
    out["single_all5"] = out[["single_complete_%d" % bd for bd in X.BANDS]].all(axis=1)
    out["union_all5"] = out[["union_complete_%d" % bd for bd in X.BANDS]].all(axis=1)
    # section support from the policy: 150" square + 29.7" guard fully inside the longitude section
    sect = np.where(l < 17, "validation", np.where(l < 47, "train", "test"))
    lo = np.where(sect == "validation", 10.0, np.where(sect == "train", 17.0, 47.0))
    hi = np.where(sect == "validation", 17.0, np.where(sect == "train", 47.0, 60.0))
    half = (75.0 + X.GUARD_AS) / 3600.0
    out["section"] = sect
    out["support_glon_min"] = l - half
    out["support_glon_max"] = l + half
    out["section_support_pass"] = (out.support_glon_min >= lo) & (out.support_glon_max <= hi)
    cosb = np.cos(np.radians(b))
    out["section_support_pass_cos_b"] = ((l - half / cosb) >= lo) & ((l + half / cosb) <= hi)
    out["main_sample_eligible"] = out.single_all5 & out.section_support_pass
    out.to_csv(X.EVID + "/checkF_parent_recompute.csv", index=False)

    # ------------------------------------------------------------------ compare with pilot CSV
    R = {"elapsed_s": round(time.time() - t0)}
    R["n_parents"] = N

    def cmp_col(name_mine, name_csv, tol=None):
        a = out[name_mine].values
        c = csv[name_csv].values
        if tol is None:
            bad = a != c
        else:
            bad = ~np.isclose(a.astype(float), c.astype(float), atol=tol, rtol=0)
            bad |= np.isnan(a.astype(float)) != np.isnan(c.astype(float))
            bad &= ~(np.isnan(a.astype(float)) & np.isnan(c.astype(float)))
        return int(bad.sum()), csv.clump_id.values[bad][:15].tolist()

    comp = {}
    for bd in X.BANDS:
        comp[bd] = {}
        for nm_m, nm_c, tol in ((f"single_complete_{bd}", f"single_complete_{bd}", None),
                                (f"n_complete_maps_{bd}", f"n_complete_maps_{bd}", None),
                                (f"single_field_lon_{bd}", f"single_field_lon_{bd}", 1e-9),
                                (f"union_complete_{bd}", f"union_complete_{bd}", None),
                                (f"n_missing_union_{bd}", f"n_missing_union_{bd}", None),
                                (f"best_single_nvalid_{bd}", f"best_single_nvalid_{bd}", None)):
            comp[bd][nm_m] = cmp_col(nm_m, nm_c, tol)
        comp[bd]["n_missing_union4_vs_csv"] = cmp_col(f"n_missing_union4_{bd}", f"n_missing_union_{bd}")
    R["column_mismatches_full_17596"] = comp
    R["single_all5_mismatch"] = cmp_col("single_all5", "single_all5")
    R["union_all5_mismatch"] = cmp_col("union_all5", "union_all5")
    R["section_support_mismatch"] = cmp_col("section_support_pass", "section_support_pass")
    R["section_support_cos_b_mismatch"] = cmp_col("section_support_pass_cos_b", "section_support_pass")
    R["main_sample_eligible_mismatch"] = cmp_col("main_sample_eligible", "main_sample_eligible")
    R["section_label_mismatch"] = cmp_col("section", "section")
    R["support_glon_min_max_abs_diff_deg"] = float(np.abs(out.support_glon_min - csv.support_glon_min).max())
    R["support_glon_max_max_abs_diff_deg"] = float(np.abs(out.support_glon_max - csv.support_glon_max).max())
    # seeded 300 subset + all flagged
    rng = np.random.default_rng(20261126)
    sub = np.sort(rng.choice(N, 300, replace=False))
    flagged = np.where(~csv.single_all5.values)[0]
    R["subset300_seed"] = 20261126

    def agree_on(ix):
        res = {}
        for nm in ["single_all5", "union_all5", "section_support_pass", "main_sample_eligible"]:
            res[nm] = int((out[nm].values[ix] != csv[nm].values[ix]).sum())
        for bd in X.BANDS:
            for k in ("single_complete", "n_complete_maps", "union_complete", "n_missing_union", "best_single_nvalid"):
                res[f"{k}_{bd}"] = int((out[f"{k}_{bd}"].values[ix] != csv[f"{k}_{bd}"].values[ix]).sum())
        return dict(n=int(len(ix)), n_mismatching_values_total=int(sum(res.values())), detail={k: v for k, v in res.items() if v})

    R["subset300"] = agree_on(sub)
    R["subset300_n_single_incomplete_included"] = int((~csv.single_all5.values[sub]).sum())
    R["flagged_single_incomplete"] = agree_on(flagged)
    R["all_17596"] = agree_on(np.arange(N))

    # ------------------------------------------------------------------ headline counts from the CSV
    S = json.load(open(X.PILOT_OUT + "/coverage_summary.json"))
    H = {}
    allp = csv
    H["all_parents_by_section"] = allp.section.value_counts().to_dict()
    ap = {}
    for sc in ("validation", "train", "test"):
        s = allp[allp.section == sc]
        ap[sc] = dict(n=len(s), union_all5=int(s.union_all5.sum()), single_all5=int(s.single_all5.sum()),
                      section_support_pass=int(s.section_support_pass.sum()),
                      main_sample_eligible=int(s.main_sample_eligible.sum()),
                      union_ok_single_not=int((s.union_all5 & ~s.single_all5).sum()))
    H["all_parents"] = ap
    tot = dict(n=N, union_all5=int(allp.union_all5.sum()), single_all5=int(allp.single_all5.sum()),
               main_sample_eligible=int(allp.main_sample_eligible.sum()),
               union_ok_single_not=int((allp.union_all5 & ~allp.single_all5).sum()))
    H["all_parents_total"] = tot
    H["per_band_all_parents"] = {str(bd): dict(single_complete=int(allp[f"single_complete_{bd}"].sum()),
                                               union_complete=int(allp[f"union_complete_{bd}"].sum()),
                                               union_ok_single_not=int((allp[f"union_complete_{bd}"] & ~allp[f"single_complete_{bd}"]).sum()))
                                 for bd in X.BANDS}
    casc = {}
    for sc in ("validation", "train", "test"):
        s = allp[(allp.zero_buffer_partition == sc) & allp.in_zero_buffer_set]
        casc[sc] = dict(N0_zero_buffer=len(s), union_all5_complete=int(s.union_all5.sum()),
                        single_map_all5_complete=int(s.single_all5.sum()),
                        loss_ordinary_coverage_union_incomplete=int((~s.union_all5).sum()),
                        loss_extra_union_complete_but_no_single_map=int((s.union_all5 & ~s.single_all5).sum()),
                        section_support_pass_among_single=int((s.single_all5 & s.section_support_pass).sum()),
                        loss_section_support_among_single=int((s.single_all5 & ~s.section_support_pass).sum()),
                        final_main_sample=int(s.main_sample_eligible.sum()),
                        total_loss_vs_N0=int((~s.main_sample_eligible).sum()),
                        extra_single_map_loss_pct_of_partition=float(100.0 * (s.union_all5 & ~s.single_all5).sum() / len(s)),
                        per_band_single_incomplete={str(bd): int((~s[f"single_complete_{bd}"]).sum()) for bd in X.BANDS},
                        per_band_union_incomplete={str(bd): int((~s[f"union_complete_{bd}"]).sum()) for bd in X.BANDS},
                        per_band_extra_union_ok_single_not={str(bd): int((s[f"union_complete_{bd}"] & ~s[f"single_complete_{bd}"]).sum()) for bd in X.BANDS})
    H["zero_buffer_cascade"] = casc
    # compare with coverage_summary.json
    diffs = []

    def walk(a, b_, path=""):
        if isinstance(a, dict) and isinstance(b_, dict):
            for k in a:
                if k in b_:
                    walk(a[k], b_[k], path + "/" + str(k))
                else:
                    diffs.append(("missing_in_json", path + "/" + str(k)))
        else:
            if isinstance(a, float) or isinstance(b_, float):
                if not np.isclose(a, b_, rtol=1e-9, atol=1e-12):
                    diffs.append((path, a, b_))
            elif a != b_:
                diffs.append((path, a, b_))

    walk(H["all_parents"], S["all_parents"], "all_parents")
    walk(H["all_parents_total"], S["all_parents_total"], "all_parents_total")
    walk(H["per_band_all_parents"], S["per_band_all_parents"], "per_band_all_parents")
    for sc in ("validation", "train", "test"):
        c = casc[sc]
        j = S["zero_buffer_cascade"][sc]
        for k, v in c.items():
            walk(v, j[k], "cascade/%s/%s" % (sc, k))
    R["headline_recomputed_from_csv"] = H
    R["headline_diffs_vs_coverage_summary_json"] = diffs
    # totals in cascade json
    tj = S["zero_buffer_cascade"]["total"]
    sums = {k: sum(casc[s][k] for s in casc) for k in ("N0_zero_buffer", "union_all5_complete", "single_map_all5_complete",
                                                        "final_main_sample", "total_loss_vs_N0",
                                                        "loss_ordinary_coverage_union_incomplete",
                                                        "loss_extra_union_complete_but_no_single_map",
                                                        "loss_section_support_among_single")}
    R["cascade_totals_mine_vs_json"] = {k: [sums[k], tj.get(k)] for k in sums}
    R["cascade_totals_match"] = all(sums[k] == tj.get(k) for k in sums)
    # independent flags in json (section_support_fail / union_incomplete / single_incomplete)
    flags = {}
    for sc in ("validation", "train", "test"):
        s = allp[(allp.zero_buffer_partition == sc) & allp.in_zero_buffer_set]
        flags[sc] = dict(section_support_fail=int((~s.section_support_pass).sum()), union_incomplete=int((~s.union_all5).sum()),
                         single_incomplete=int((~s.single_all5).sum()))
        j = S["zero_buffer_cascade"][sc]["independent_flags"]
        for k, v in flags[sc].items():
            if v != j[k]:
                diffs.append(("independent_flags/%s/%s" % (sc, k), v, j[k]))
    R["independent_flags_mine"] = flags
    # zero-buffer membership vs assembly ids (train / validation; test ids only counted)
    mem = {}
    for sc in ("train", "validation", "test"):
        ids = set(pd.read_csv("%s/ids_%s_buffer_0arcmin.csv" % (X.ASSEMBLY, sc)).clump_id.astype(int))
        s = csv[csv.in_zero_buffer_set & (csv.zero_buffer_partition == sc)]
        mem[sc] = dict(n_ids_file=len(ids), n_csv_flag=len(s), sets_equal=set(s.clump_id.astype(int)) == ids)
    R["zero_buffer_membership_vs_assembly_ids"] = mem
    R["in_zero_buffer_set_total"] = int(csv.in_zero_buffer_set.sum())
    # also the section label of the CSV vs my l-based sections and zero_buffer_partition
    R["n_in_zero_buffer_partition_label_differs_from_section"] = int(((csv.zero_buffer_partition != csv.section) & csv.in_zero_buffer_set).sum())
    R["parents_not_in_zero_buffer_set"] = int((~csv.in_zero_buffer_set).sum())
    with open(X.EVID + "/checkF_coverage.json", "w") as f:
        json.dump(R, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps(R, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))[:14000])

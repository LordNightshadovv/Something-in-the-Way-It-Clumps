"""v2 check, step 9 (item 4): normalization constants recomputed from outputs/arrays on TRAINING clumps only (membership from MY split expectation), filled
pixels excluded, per the spec (v1 section 7) and the build's stated definition:
  s_band  = median over the training clumps of the band's robust background scatter (header BKGSIG, float64);
  x       = stored pixel - BKGVAL at 70 and 160 um (unchanged at 250/350/500), valid real pixels only;
  mu, sigma = mean and population standard deviation (ddof=0) of asinh(x / s_band) pooled over the training pixels (two-pass float64).
Three arithmetic variants are evaluated because the stored background has two precisions (header float64, arrays float32):
  P (primary: s from the float64 header BKGSIG, BKGVAL from the float32 array), H (float64 header for both), F (float32 arrays for both).
Compared with outputs/normalization_constants.json for samples A, B, C at buffers 0, 1, 5.   Run: python -B -I v09_normalization.py
Only training clumps are read.   Writes v09_normalization.json
"""
import json, os, sys, time
import numpy as np
import pandas as pd
from astropy.io import fits
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xlib as X

t0 = time.time()
A = X.V2OUT + "/arrays/"
BANDS = X.BANDS
raw = np.load(A + "raw_bands.npy", mmap_mode="r"); valid = np.load(A + "valid.npy", mmap_mode="r")
bg32 = np.load(A + "background.npy").astype(np.float64); sc32 = np.load(A + "background_scatter.npy").astype(np.float64)
man = pd.read_csv(X.V2OUT + "/cutout_manifest.csv", float_precision="round_trip")
bgH = np.column_stack([man["bkg_%d_1p5" % b].values for b in BANDS]); scH = np.column_stack([man["bkg_sig_%d" % b].values for b in BANDS])
rng = np.random.default_rng(20261129); chk = sorted(rng.choice(len(man), 600, replace=False).tolist()); bad = 0
for r in chk:
    with fits.open("%s/cutouts/clump_%05d.fits" % (X.V2OUT, int(man.clump_id.values[r])), memmap=False) as f:
        for i, b in enumerate(BANDS):
            h = f["B%d" % b].header
            bad += int(h["BKGVAL"] != bgH[r, i]) + int(h["BKGSIG"] != scH[r, i])
M = pd.read_csv(X.EVID + "/v03_my_rule_table.csv"); SP = pd.read_csv(X.EVID + "/v07_my_split_table.csv"); par = pd.read_csv(X.PARENTS)
idx = pd.read_csv(A + "index.csv", usecols=["clump_id", "row"], float_precision="round_trip")
assert (idx.clump_id.values == par.clump_id.values).all() and (M.clump_id.values == par.clump_id.values).all()
sect = M.section.values
comp = pd.read_csv(X.V1OUT + "/component_members.csv")
crossing = pd.Series(sect).groupby(comp.shared_entity_component_id.values).transform("nunique").values > 1
dist = SP.dist_to_17_47_arcmin.values
rule = dict(A=M.strict_A.values, B=M.B_pass.values, C=M.C_pass_fillable.values)
J = json.load(open(X.V2OUT + "/normalization_constants.json"))
SUB = {70: True, 160: True, 250: False, 350: False, 500: False}
VAR = dict(P=(scH, bg32), H=(scH, bgH), F=(sc32, bg32))


def const(rows, i, b, sc_arr, bg_arr):
    chunks = [rows[j:j + 400] for j in range(0, len(rows), 400)]
    s = float(np.median(sc_arr[rows, i]))
    n = 0; tot = 0.0
    for ch in chunks:
        v = np.asarray(raw[ch, i], dtype=np.float64); m = np.asarray(valid[ch, i]).astype(bool)
        x = v - bg_arr[ch, i][:, None, None] if SUB[b] else v
        y = np.arcsinh(x[m] / s); n += y.size; tot += y.sum()
    mu = tot / n; ss = 0.0
    for ch in chunks:
        v = np.asarray(raw[ch, i], dtype=np.float64); m = np.asarray(valid[ch, i]).astype(bool)
        x = v - bg_arr[ch, i][:, None, None] if SUB[b] else v
        ss += ((np.arcsinh(x[m] / s) - mu) ** 2).sum()
    return s, float(mu), float(np.sqrt(ss / n)), int(n)


R = {"bands": BANDS, "samples": {}, "header_vs_manifest_exact_mismatches_in_600_fits": bad}
worst = {v: dict(s=0.0, mu=0.0, sigma=0.0) for v in VAR}
mism = {v: [] for v in VAR}
nmis = []
for smp in "ABC":
    R["samples"][smp] = {}
    for k in (0, 1, 5):
        tr = rule[smp] & (sect == "train") & ~crossing
        if k > 0:
            tr = tr & (dist > k)
        rows = np.where(tr)[0]
        jj = J["samples"][smp][str(k)]
        out = dict(n_train_clumps=int(len(rows)), n_clumps_json=jj["n_clumps_in_training_set"], n_clumps_equal=bool(len(rows) == jj["n_clumps_in_training_set"]))
        for i, b in enumerate(BANDS):
            js, jm, jg, jn = jj["s_band"][str(b)], jj["mu_band"][str(b)], jj["sigma_band"][str(b)], jj["n_pixels"][str(b)]
            o = dict(json=dict(s=js, mu=jm, sigma=jg, n=jn))
            for v, (sc_arr, bg_arr) in VAR.items():
                s, mu, sg, n = const(rows, i, b, sc_arr, bg_arr)
                e = dict(s=abs(s - js) / abs(js), mu=abs(mu - jm) / abs(jm), sigma=abs(sg - jg) / abs(jg))
                for q in e:
                    worst[v][q] = max(worst[v][q], e[q])
                o[v] = dict(s=s, mu=mu, sigma=sg, n=n, rel_err=e)
                if max(e.values()) > 1e-11:
                    mism[v].append((smp, k, b))
                if n != jn:
                    nmis.append((smp, k, b))
            o["n_filled_pixels_excluded"] = int(len(rows) * 2500 - o["P"]["n"])
            out[str(b)] = o
        R["samples"][smp][str(k)] = out
        print(smp, k, round(time.time() - t0), "s", flush=True)
R["worst_rel_err_by_variant"] = worst
R["constants_exceeding_1e-11_by_variant"] = {v: len(m) for v, m in mism.items()}
R["pixel_count_mismatches"] = nmis
R["n_band_constant_sets_compared"] = 45
R["filled_pixels_excluded_B_buffer0_by_band"] = {str(b): R["samples"]["B"]["0"][str(b)]["n_filled_pixels_excluded"] for b in BANDS}
R["filled_pixels_excluded_A_all_buffers"] = int(sum(R["samples"]["A"][str(k)][str(b)]["n_filled_pixels_excluded"] for k in (0, 1, 5) for b in BANDS))
R["only_training_rows_read"] = True
json.dump(R, open(X.EVID + "/v09_normalization.json", "w"), indent=1)
print(json.dumps({k: R[k] for k in ("header_vs_manifest_exact_mismatches_in_600_fits", "worst_rel_err_by_variant", "constants_exceeding_1e-11_by_variant", "pixel_count_mismatches", "filled_pixels_excluded_B_buffer0_by_band", "filled_pixels_excluded_A_all_buffers")}, indent=1))

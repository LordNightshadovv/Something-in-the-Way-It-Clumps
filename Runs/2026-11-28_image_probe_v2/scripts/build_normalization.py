#!/usr/bin/env python3
"""M1 (Mac, no model fitting): training-only normalisation constants of both variants and the z_bkg check.

Writes into ``--out`` (default ``outputs/``):
  normalization_constants_v2.json   constants of variants {v1, allsub} x samples {A, B} x buffers {0, 1, 5}, fitted on the
                                    TRAINING clumps only (definitions: ``v2_norm.DEFINITION``); the v1 variant is also
                                    compared with ``Runs/2026-11-27_image_cutouts_v2/outputs/normalization_constants.json``
  z_bkg_report.json / .csv / _table.md   z_bkg (z-value of each clump's own BKGVAL; audit definition) per band, per split
                                    (train vs validation) for both variants, plus the per-clump mean of z over the field
                                    (a pixel-level companion) for buffer 0.

Test discipline: only train / validation clumps are read (``v2_data``); the held-out partition has no z_bkg here.
Usage:  python build_normalization.py [--out outputs] [--samples A B] [--buffers 0 1 5]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v2_data as D          # noqa: E402
import v2_norm as N          # noqa: E402
import v2_upstream as UP     # noqa: E402

RUN = HERE.parent

# the 2026-11-28 audit's z_bkg means (sample B, buffer 0, v1 constants, from cutout_manifest.csv): used only as a cross-check
AUDIT_Z_BKG = {"validation": {"250": 0.3104, "350": 0.2593, "500": 0.2231},
               "train": {"250": -0.0603, "350": -0.0665, "500": -0.0617}}


def fit_all(src: D.DataSource, samples, buffers, variants, index) -> dict:
    raw = np.load(src.arrays / "raw_bands.npy", mmap_mode="r")
    valid = np.load(src.arrays / "valid.npy", mmap_mode="r")
    bkg, sig = D.load_background(src)
    row_of = dict(zip(index.clump_id.astype(int), index.row.astype(int)))
    out = {}
    for v in variants:
        out[v] = {"subtract_bands": list(N.subtract_set(v)), "note": N.VARIANT_NOTE[v], "samples": {}}
        for S in samples:
            out[v]["samples"][S] = {}
            for b in buffers:
                tr = pd.read_csv(src.split_path(S, b, "train"), usecols=["clump_id", "spatial_section"])
                assert (tr.spatial_section == "train").all()
                rows = np.array([row_of[int(c)] for c in tr.clump_id], dtype=np.int64)
                t0 = time.time()
                fit = N.fit_constants(raw, valid, bkg, sig, rows, N.subtract_set(v))
                fit["train_split_export_sha256"] = UP.sha256_file(src.split_path(S, b, "train"))
                out[v]["samples"][S][str(b)] = fit
                print(f"[{time.strftime('%H:%M:%S')}] {v} {S} buffer {b}: {fit['n_clumps_used_for_mu_sigma']}/"
                      f"{fit['n_clumps_in_training_set']} clumps, {time.time() - t0:.0f}s  "
                      f"mu={ {k: round(x, 4) for k, x in fit['mu_band'].items()} }", flush=True)
    return out


def compare_with_upstream(src: D.DataSource, fitted_v1: dict) -> dict:
    """Max abs difference between the recomputed v1 constants and the dataset run's saved ones (every sample / buffer found)."""
    ref = json.loads(src.constants_path.read_text())
    worst = {"s_band": 0.0, "mu_band": 0.0, "sigma_band": 0.0, "n_pixels": 0, "n_clumps_used": 0}
    n_cmp = 0
    for S, per_b in fitted_v1["samples"].items():
        for b, fit in per_b.items():
            r = ref["samples"][S][b]
            n_cmp += 1
            for k in ("s_band", "mu_band", "sigma_band"):
                for band in fit[k]:
                    worst[k] = max(worst[k], abs(fit[k][band] - r[k][band]))
            for band in fit["n_pixels"]:
                worst["n_pixels"] = max(worst["n_pixels"], abs(fit["n_pixels"][band] - r["n_pixels"][band]))
            worst["n_clumps_used"] = max(worst["n_clumps_used"],
                                         abs(fit["n_clumps_used_for_mu_sigma"] - r["n_clumps_used_for_mu_sigma"]))
    return {"n_sample_buffer_combinations_compared": n_cmp, "max_abs_difference": worst,
            "reference_sha256": UP.sha256_file(src.constants_path)}


def zbkg_report(src: D.DataSource, consts: dict, samples, buffers, index, with_field_mean: bool) -> dict:
    bkg, _ = D.load_background(src)
    raw = np.load(src.arrays / "raw_bands.npy", mmap_mode="r")
    valid = np.load(src.arrays / "valid.npy", mmap_mode="r")
    rep = {}
    for S in samples:
        rep[S] = {}
        for b in buffers:
            rows = {p: D.load_ids_rows(src, S, b, p, index)[1] for p in D.PARTS}
            rep[S][str(b)] = {}
            for v in N.VARIANT_ORDER:
                const = N.band_arrays(consts[v]["samples"][S][str(b)])
                sub = N.subtract_set(v)
                zb = {p: N.z_background(bkg[rows[p]], const, sub) for p in D.PARTS}
                entry = {"z_bkg": N.split_comparison(zb)}
                if with_field_mean and b == 0:
                    fm = {p: N.field_mean_z(raw, valid, bkg, const, sub, rows[p]) for p in D.PARTS}
                    entry["field_mean_z"] = N.split_comparison(fm)
                rep[S][str(b)][v] = entry
    return rep


def to_long(rep: dict) -> pd.DataFrame:
    rows = []
    for S, per_b in rep.items():
        for b, per_v in per_b.items():
            for v, ent in per_v.items():
                for q, cmpd in ent.items():
                    for band, d in cmpd.items():
                        for sp in D.PARTS:
                            rows.append({"sample": S, "buffer": int(b), "variant": v, "quantity": q, "band_um": int(band),
                                         "split": sp, **d[sp], "shift_validation_minus_train": d["shift_validation_minus_train"],
                                         "shift_in_train_std": d["shift_in_train_std"]})
    return pd.DataFrame(rows)


def markdown_table(rep: dict, sample="B", buffer="0") -> str:
    lines = [f"### z_bkg, sample {sample}, buffer {buffer} arcmin (train vs validation; constants fitted on training clumps)\n",
             "| band (um) | variant | train mean | train std | validation mean | validation std | shift (val - train) | shift / train std |",
             "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for band in map(str, N.BANDS):
        for v in N.VARIANT_ORDER:
            d = rep[sample][buffer][v]["z_bkg"][band]
            sh = d["shift_in_train_std"]
            lines.append(f"| {band} | {v} | {d['train']['mean']:.4f} | {d['train']['std']:.4f} | {d['validation']['mean']:.4f} | "
                         f"{d['validation']['std']:.4f} | {d['shift_validation_minus_train']:+.4f} | "
                         f"{'n/a (std 0)' if sh is None else f'{sh:+.3f}'} |")
    if "field_mean_z" in rep[sample][buffer]["v1"]:
        lines += ["", f"### Per-clump mean of z over the 50 x 50 field (valid pixels), sample {sample}, buffer {buffer} arcmin\n",
                  "| band (um) | variant | train mean | train std | validation mean | validation std | shift (val - train) | shift / train std |",
                  "|---:|---|---:|---:|---:|---:|---:|---:|"]
        for band in map(str, N.BANDS):
            for v in N.VARIANT_ORDER:
                d = rep[sample][buffer][v]["field_mean_z"][band]
                sh = d["shift_in_train_std"]
                lines.append(f"| {band} | {v} | {d['train']['mean']:.4f} | {d['train']['std']:.4f} | {d['validation']['mean']:.4f} | "
                             f"{d['validation']['std']:.4f} | {d['shift_validation_minus_train']:+.4f} | "
                             f"{'n/a' if sh is None else f'{sh:+.3f}'} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=RUN / "outputs")
    ap.add_argument("--samples", nargs="+", default=["A", "B"])
    ap.add_argument("--buffers", nargs="+", type=int, default=[0, 1, 5])
    ap.add_argument("--constants-only", action="store_true")
    a = ap.parse_args()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pins = {k: UP.verify(k) for k in ("Runs/2026-11-27_image_cutouts_v2/scripts/fit_normalization.py",
                                      "Runs/2026-11-27_image_cutouts_v2/scripts/model_input_v2.py",
                                      "Runs/2026-11-27_image_cutouts_v2/outputs/normalization_constants.json",
                                      "Runs/2026-11-27_image_cutouts_v2/outputs/arrays/index.csv")}
    src = D.DataSource()
    index = D.read_index(src)
    fitted = fit_all(src, a.samples, a.buffers, N.VARIANT_ORDER, index)
    cmp_ = compare_with_upstream(src, fitted["v1"])
    print("v1 vs the dataset run's constants:", json.dumps(cmp_["max_abs_difference"]), flush=True)
    consts_doc = {"definition": N.DEFINITION, "bands": list(N.BANDS), "partitions_used": "train only",
                  "variants": fitted, "reproduction_of_dataset_run_constants_by_variant_v1": cmp_,
                  "inputs": {"upstream_pins": pins, "script_sha256": UP.sha256_file(Path(__file__)),
                             "v2_norm_sha256": UP.sha256_file(HERE / "v2_norm.py")}}
    (out / "normalization_constants_v2.json").write_text(json.dumps(consts_doc, indent=1))
    if a.constants_only:
        return
    rep = zbkg_report(src, fitted, a.samples, a.buffers, index, with_field_mean=True)
    audit_diff = {}
    if "B" in rep:
        for sp, d in AUDIT_Z_BKG.items():
            audit_diff[sp] = {band: abs(rep["B"]["0"]["v1"]["z_bkg"][band][sp]["mean"] - val) for band, val in d.items()}
    doc = {"definition": "z_bkg = (arcsinh(x_bkg / s_band) - mu_band) / sigma_band with x_bkg = BKGVAL for a band that is NOT "
                         "subtracted and 0 for a band that is (constants fitted on the training clumps of the sample and "
                         "buffer; BKGVAL from arrays/background.npy, as the loader uses).  field_mean_z = per-clump mean of z "
                         "over the valid pixels of the 50 x 50 field.",
           "partitions": list(D.PARTS),
           "held_out_partition": "not computed and not read (test discipline); the audit's held-out z_bkg values are not reproduced here",
           "audit_reference_values_B_buffer0_v1": AUDIT_Z_BKG,
           "abs_difference_to_audit_reference": audit_diff,
           "samples": rep, "seconds": round(time.time() - t0, 1)}
    (out / "z_bkg_report.json").write_text(json.dumps(doc, indent=1))
    to_long(rep).to_csv(out / "z_bkg_report.csv", index=False, float_format="%.10g")
    md = "\n".join(markdown_table(rep, S, "0") for S in a.samples if S in rep and "0" in rep[S])
    (out / "z_bkg_table.md").write_text(md)
    print(md)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

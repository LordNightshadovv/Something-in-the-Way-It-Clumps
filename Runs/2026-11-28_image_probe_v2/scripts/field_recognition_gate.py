#!/usr/bin/env python3
"""S4: the pending field-recognition gate of ``Policies/image_cutout_policy_v1.md`` section 9 (Mac, no CNN, no labels).

For each normalisation variant (v1 = SPIRE unsubtracted, allsub = BKGVAL subtracted in all five bands) the per-image summary
features (``v2_gate``) of every TRAIN + VALIDATION clump of the sample are computed from the raw arrays with the
training-only constants of that variant (``outputs/normalization_constants_v2.json``) and used to predict the source Hi-GAL
tile, with and without sky position.  See ``v2_gate`` for the models, the cross-validation and the permutation nulls.

Writes ``field_recognition_gate.json`` and ``field_recognition_gate.md`` to ``--out``.  No label is read (only geometry, the
tile and the cluster ids); no held-out clump is read (``v2_data``).
Usage: python field_recognition_gate.py [--samples B] [--variants v1 allsub] [--n-perm 8] [--out outputs]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_lib_v1 as PL    # noqa: E402
import v2_data as D          # noqa: E402
import v2_gate as G          # noqa: E402
import v2_norm as N          # noqa: E402
import v2_upstream as UP     # noqa: E402

RUN = HERE.parent


def compute_summaries(src: D.DataSource, table, consts: dict, variant: str, sample: str, buffer: int = 0,
                      chunk: int = 512) -> np.ndarray:
    """(n, 45): 25 z-summaries then the 20 brightness features, rows in the order of ``table`` (train then validation)."""
    fill = UP.load_cutouts_loader().nearest_valid_fill
    raw = np.load(src.arrays / "raw_bands.npy", mmap_mode="r")
    valid = np.load(src.arrays / "valid.npy", mmap_mode="r")
    ell = np.load(src.arrays / "ellipse.npy", mmap_mode="r")
    bkg = np.load(src.arrays / "background.npy")
    const = N.band_arrays(consts["variants"][variant]["samples"][sample][str(buffer)])
    sub = N.subtract_set(variant)
    rows = table.array_row.to_numpy(np.int64)
    out = np.empty((len(rows), 45), dtype=np.float64)
    for c0 in range(0, len(rows), chunk):
        r = rows[c0:c0 + chunk]
        rw, vl, el = np.asarray(raw[r]), np.asarray(valid[r]), np.asarray(ell[r])
        z, _ = N.normalize_stack(rw, vl, bkg[r], const, sub, fill)
        out[c0:c0 + len(r), :25] = G.image_summaries(z)
        out[c0:c0 + len(r), 25:] = PL.brightness_features(rw, vl, bkg[r], el, subtract_bands=sub)
    return out


def md_table(doc: dict) -> str:
    lines = ["| sample | variant | model | accuracy | log loss |", "|---|---|---|---:|---:|"]
    for S, per_v in doc["samples"].items():
        for v, r in per_v.items():
            for m, sc in r["models"].items():
                lines.append(f"| {S} | {v} | {m} | {sc['accuracy']:.4f} | {sc['log_loss']:.4f} |")
    lines += ["", "| sample | variant | position model | delta accuracy (pos+summ - pos) | delta log loss | p global perm | p within-block perm | "
              "summaries-only acc / chance | R2 of l from summaries |", "|---|---|---|---:|---:|---:|---:|---|---:|"]
    for S, per_v in doc["samples"].items():
        for v, r in per_v.items():
            for pos, e in r["effect_of_summaries_given_position"].items():
                pg = r["permutation_nulls_pos_spline"]["global_permutation"]["p_value_log_loss"] if pos == "pos_spline" else None
                pw = r["permutation_nulls_pos_spline"]["within_block_permutation"]["p_value_log_loss"] if pos == "pos_spline" else None
                lines.append(f"| {S} | {v} | {pos} | {e['delta_accuracy']:+.4f} | {e['delta_log_loss']:+.4f} | "
                             f"{'-' if pg is None else f'{pg:.3f}'} | {'-' if pw is None else f'{pw:.3f}'} | "
                             f"{r['summaries_only_vs_chance']['accuracy']:.3f} / {r['summaries_only_vs_chance']['chance_accuracy']:.3f} | "
                             f"{r['l_from_summaries']['r2']:.3f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=RUN / "outputs")
    ap.add_argument("--constants", type=Path, default=None)
    ap.add_argument("--samples", nargs="+", default=["B"])
    ap.add_argument("--variants", nargs="+", default=list(N.VARIANT_ORDER))
    ap.add_argument("--n-perm", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    t0 = time.time()
    src = D.DataSource()
    consts = json.loads((a.constants or (a.out / "normalization_constants_v2.json")).read_text())
    index = D.read_index(src)
    doc = {"definition": __doc__, "partitions": list(D.PARTS), "buffer": 0, "variants": a.variants,
           "target": "source Hi-GAL tile = field_lon_250 of cutout_manifest.csv (train + validation rows only)",
           "samples": {}, "inputs": {"constants_sha256": UP.sha256_file(a.constants or (a.out / "normalization_constants_v2.json"))}}
    for S in a.samples:
        tab = D.load_sample_table(src, S, 0, index, with_labels=False)
        doc["samples"][S] = {}
        agree = float(tab.tile_bands_agree.mean())
        for v in a.variants:
            ts = time.time()
            summ = compute_summaries(src, tab, consts, v, S)
            tsum = time.time() - ts
            r = G.run_gate(summ, tab.pmw_glon_deg.to_numpy(), tab.pmw_glat_deg.to_numpy(), tab.tile.to_numpy(),
                           n_perm=a.n_perm, seed=a.seed, n_jobs=a.jobs,
                           summ_groups={"z_summaries_only": np.arange(25), "brightness_only": np.arange(25, 45)})
            r["fraction_clumps_all_five_bands_same_tile"] = agree
            r["seconds_summaries"] = round(tsum, 1)
            r["seconds_total"] = round(time.time() - ts, 1)
            doc["samples"][S][v] = r
            print(f"[{time.strftime('%H:%M:%S')}] {S} {v}: tiles {r['n_tiles']}, n {r['n_clumps']}, "
                  f"pos_spline acc {r['models']['pos_spline']['accuracy']:.3f}, summ_only acc {r['models']['summ_only']['accuracy']:.3f}, "
                  f"+summ acc {r['models']['pos_spline+summ']['accuracy']:.3f} ({r['seconds_total']}s)", flush=True)
    doc["seconds"] = round(time.time() - t0, 1)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "field_recognition_gate.json").write_text(json.dumps(doc, indent=1))
    md = md_table(doc)
    (a.out / "field_recognition_gate.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()

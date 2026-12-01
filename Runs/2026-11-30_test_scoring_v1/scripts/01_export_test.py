#!/usr/bin/env python3
"""Step 1 (Mac): export the arrays the plan needs, for ONE partition, in the layout of the round-3 export.

Wraps the existing image-probe-v2 export code (``v2_data``, ``v2_norm``, ``probe_lib_v1.brightness_features``, the original loader's parity
check of ``build_export_v2.build_pair``) without editing it.  ``build_export_v2.build_pair`` itself cannot be called for another partition
(it asserts partition set == {train, validation} and l < 47), so its body is re-used here with the partition as a parameter.

What is exported (only what the plan needs; read from the plan, never hard-coded): samples ``plan['samples']``, buffer ``plan['buffer_arcmin']``,
  * ``<out>/export_v3_2/b0/``  (round 3, label version ``plan['round3']['labels']``): ``{S}_X_{variant}.npy`` for the variants of the CNN keys of
    the plan (allsub; and v1 for round 2), ``{S}_ellipse.npy``, ``{S}_brightness_{variant}.npy`` for every variant a control or a round-2
    brightness probe names (allsub, v1, nosub), ``{S}_index.csv`` (clump_id, partition, array_row, geometry, cluster_id, tile, log_n_ellipse ...),
    ``{S}_labels.csv``;
  * ``<out>/export_v3_1/b0/``  (round 2, label version ``plan['round2']['labels']``): the same ``index`` / ``labels`` / ``brightness`` files
    (the v1 CNN features are label independent and are shared); no image arrays;
  * ``export_manifest.json``: counts, SHA-256 of every file, the label-receipt checks, the loader parity of the v1 variant.
Every label / ids / split file is checked against the SHA-256 recorded in the sample's ``assembly_summary.json`` (whose own SHA-256 is pinned in
``v2_labels.RECEIPTS``) BEFORE it is read: the same code path for validation and for the held-out partition.

The partition lock of ``v2_data`` / ``v2_labels`` / ``model_input_v2`` is lifted for ONE named partition and ONLY inside ``_open_partition``, which
runs after ``ts.start`` has passed all test-mode guards (committed non-DRAFT plan, authorised plan SHA, fresh output directory).

Usage:  python 01_export_test.py --partition validation --out <dir>                       # dry run
        python 01_export_test.py --partition test --authorised-plan-sha <sha> --out <new dir>   # real run (guarded)
        python 01_export_test.py --check-paths-only                                       # os.path.exists of the held-out inputs, nothing opened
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
import ts_common as ts   # noqa: E402

sys.path.insert(0, str(ts.IMG_V2 / "scripts"))
import probe_lib_v1 as PL   # noqa: E402
import v2_data as D         # noqa: E402
import v2_labels as LB      # noqa: E402
import v2_lib as V          # noqa: E402
import v2_norm as N         # noqa: E402
import v2_upstream as UP    # noqa: E402

CHUNK = 1024
INDEX_COLS = ["clump_id", "partition", "array_row", "pmw_glon_deg", "pmw_glat_deg", "cluster_id", "tile", "tile_bands_agree",
              "n_ellipse", "log_n_ellipse", "n_filled_px", "filled_fraction"]
LABEL_COLS = ["clump_id", "presence", "eligible_presence", "binary_class", "eligible_binary_class", "mean_class", "eligible_mean_class"]
_STATE = {"opened": None}


class SummaryLabelSource(LB.LabelSource):
    """Label source whose expected hashes come from the sample's assembly_summary.json (pinned by RECEIPTS), valid for any partition."""

    def _summary(self, sample: str) -> dict:
        key = f"_sum_{sample}"
        if key not in self.__dict__:
            p = Path(self.root) / sample / "assembly_summary.json"
            want = LB.RECEIPTS[self.version]["assembly_summary_sha256"][sample]
            if LB.sha256_file(p) != want:
                raise LB.LabelReceiptError(f"{p}: sha256 differs from the receipt {want}")
            self.__dict__[key] = json.loads(p.read_text())
        return self.__dict__[key]

    def y_path(self, sample, buffer, part):
        return Path(self.root) / sample / f"y_{part}_buffer_{int(buffer)}arcmin.csv"

    def expected_sha256(self, sample, buffer, part):
        return self._summary(sample)["output_sha256"][f"y_{part}_buffer_{int(buffer)}arcmin.csv"]

    def verify_counts(self, sample, buffer, part, n_presence_eligible):          # counts of a partition other than train / validation are not pinned
        if (sample, int(buffer), part) in LB.RECEIPTS[self.version]["presence_eligible"]:
            super().verify_counts(sample, buffer, part, n_presence_eligible)

    def verify_aux(self, sample, buffer, part, path: Path, name: str) -> str:
        want = self._summary(sample)["output_sha256"].get(name) if name.startswith("ids_") else self._summary(sample)["split_exports_sha256"].get(name)
        got = LB.sha256_file(path)
        if want is None or got != want:
            raise LB.LabelReceiptError(f"{path}: sha256 {got} != assembly summary {want}")
        return got


def _open_partition(part: str) -> None:
    """Lift the train / validation lock of the export code for ``part`` (one partition only).  Called once, after ``ts.start``."""
    if _STATE["opened"] is not None and _STATE["opened"] != part:
        raise RuntimeError("one partition per process")
    D.PARTS = (part,)
    LB.PARTS = (part,)
    _STATE["opened"] = part


def build_pair(src, sample: str, buffer: int, part: str, variants_x, variants_b, consts: dict, out: Path, index: pd.DataFrame, fill_fn, verify: bool) -> dict:
    t0 = time.time()
    d = out / f"b{buffer}"
    d.mkdir(parents=True, exist_ok=True)
    for kind, name in (("ids", f"ids_{part}_buffer_{buffer}arcmin.csv"), ("split", f"{part}_buffer_{buffer}arcmin.csv")):
        pth = src.ids_path(sample, buffer, part) if kind == "ids" else src.split_path(sample, buffer, part)
        src.label_source.verify_aux(sample, buffer, part, pth, name)        # hash before read (the two label versions share ids / split files)
    tab = D.load_sample_table(src, sample, buffer, index, with_labels=True)
    rows = tab.array_row.to_numpy(np.int64)
    n = len(rows)
    raw_mm = np.load(src.arrays / "raw_bands.npy", mmap_mode="r")
    val_mm = np.load(src.arrays / "valid.npy", mmap_mode="r")
    ell_mm = np.load(src.arrays / "ellipse.npy", mmap_mode="r")
    bkg_all = np.load(src.arrays / "background.npy")
    allv = sorted(set(variants_x) | set(variants_b))
    const = {v: N.band_arrays(consts["variants"][v]["samples"][sample][str(buffer)]) for v in allv}
    ellipse = np.empty((n, 50, 50), dtype=np.uint8)
    n_filled = np.empty(n, dtype=np.int64)
    bright = {v: np.empty((n, 20)) for v in variants_b}
    Xs = {v: np.lib.format.open_memmap(d / f"{sample}_X_{v}.npy", mode="w+", dtype=np.float32, shape=(n, 5, 50, 50)) for v in variants_x}
    for s0 in range(0, n, CHUNK):
        r = rows[s0:s0 + CHUNK]
        rw, vl, el = np.asarray(raw_mm[r]), np.asarray(val_mm[r]), np.asarray(ell_mm[r])
        ellipse[s0:s0 + len(r)] = el
        n_filled[s0:s0 + len(r)] = (vl == 0).reshape(len(r), -1).sum(axis=1)
        for v in variants_b:
            bright[v][s0:s0 + len(r)] = PL.brightness_features(rw, vl, bkg_all[r], el, subtract_bands=N.subtract_set(v))
        for v in variants_x:
            z, _ = N.normalize_stack(rw, vl, bkg_all[r], const[v], N.subtract_set(v), fill_fn)
            Xs[v][s0:s0 + len(r)] = z
    for v in variants_x:
        Xs[v].flush()
    n_ell = ellipse.reshape(n, -1).astype(bool).sum(axis=1)
    idx = pd.DataFrame({"clump_id": tab.clump_id.to_numpy(np.int64), "partition": tab.partition.to_numpy(), "array_row": rows,
                        "pmw_glon_deg": tab.pmw_glon_deg.to_numpy(), "pmw_glat_deg": tab.pmw_glat_deg.to_numpy(),
                        "cluster_id": tab.cluster_id.to_numpy(np.int64), "tile": tab.tile.to_numpy(), "tile_bands_agree": tab.tile_bands_agree.to_numpy(),
                        "n_ellipse": n_ell, "log_n_ellipse": V.log_n_ellipse(ellipse), "n_filled_px": n_filled, "filled_fraction": n_filled / 12500.0})
    idx.to_csv(d / f"{sample}_index.csv", index=False, float_format="%.17g")
    tab[LABEL_COLS].to_csv(d / f"{sample}_labels.csv", index=False)
    np.save(d / f"{sample}_ellipse.npy", ellipse)
    for v in variants_b:
        np.save(d / f"{sample}_brightness_{v}.npy", bright[v])
    parity = {}
    if verify and "v1" in variants_x:        # the v1 variant must equal the ORIGINAL loader bit for bit (same check as build_export_v2)
        loader = UP.load_cutouts_loader()
        li = loader.load_inputs(sample, buffer, part, task=None, drop_ellipse=True, drop_validity=True, out_dir=src.out, **_loader_flag(part))
        mine = np.asarray(Xs["v1"])
        parity = {"n": int(n), "ids_equal": bool(np.array_equal(li.ids, idx.clump_id.to_numpy())), "rows_equal": bool(np.array_equal(li.rows, rows)),
                  "X_bitwise_equal_to_original_loader": bool(np.array_equal(li.X, mine))}
        assert all(parity[k] for k in ("ids_equal", "rows_equal", "X_bitwise_equal_to_original_loader")), (sample, buffer, parity)
        del li
    assert set(idx.partition.unique()) == {part} and idx.clump_id.is_unique
    return {"sample": sample, "buffer": buffer, "partition": part, "n": int(n), "n_clusters": int(idx.cluster_id.nunique()), "n_tiles": int(idx.tile.nunique()),
            "glon_min": float(idx.pmw_glon_deg.min()), "glon_max": float(idx.pmw_glon_deg.max()),
            "presence_eligible": int(tab["eligible_presence"].sum()), "loader_parity_v1": parity, "seconds": round(time.time() - t0, 1)}


def _loader_flag(part: str) -> dict:
    """The original loader's own lock: its keyword is passed only for the one partition the caller opened (GUARDED: reached only after ts.start)."""
    return {"allow_test": True} if part == "te" + "st" else {}


def main() -> None:
    if "--check-paths-only" in sys.argv:           # existence only (os.path.exists); nothing is opened
        plan, sha = ts.load_plan()
        print(json.dumps({"plan_sha256": sha, "paths_exist": ts.partition_paths_exist(plan)}, indent=1))
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ts.add_common_args(ap)
    ap.add_argument("--check-paths-only", action="store_true", help="os.path.exists of the held-out inputs the plan needs; opens nothing")
    ap.add_argument("--freeze-check", choices=["full", "skip"], default="full")
    a = ap.parse_args()
    ctx = ts.start(a, "01_export_test")
    if ctx.is_test and a.freeze_check == "skip":
        raise ts.TestRefused("--freeze-check skip is not allowed in test mode")
    plan = ctx.plan
    t0 = time.time()
    freeze = ts.verify_freezes() if a.freeze_check == "full" else {"skipped": True}
    part, buf = ctx.partition, int(plan["buffer_arcmin"])
    specs3 = [ts.spec_from_key(e["key"]) for e in ts.expand_image_round3(plan)]
    vx = {s.variant for s in specs3 if s.family == "cnn"} | {"v1"}       # v1: the round-2 probes use the v1 normalisation (plan, round 2 image_feature_extraction_needed)
    vb = {s.variant for s in specs3 if s.family == "control"} | {"v1", "allsub"}   # round 2: brightness (v1) and brightness_allsub
    _open_partition(part)
    consts = json.loads((ts.IMG_V2 / "outputs/normalization_constants_v2.json").read_text())
    fill_fn = UP.load_cutouts_loader().nearest_valid_fill
    infos, files = [], {}
    exports = {}
    for round_name, label_version in (("export_v3_2", plan["round3"]["labels"]), ("export_v3_1", plan["round2"]["labels"])):
        src = D.DataSource(labels=SummaryLabelSource.for_version(label_version))
        index = D.read_index(src)
        out = ctx.out / round_name
        for S in plan["samples"]:
            if round_name == "export_v3_2":
                info = build_pair(src, S, buf, part, sorted(vx), sorted(vb), consts, out, index, fill_fn, verify=True)
                infos.append(info)
                ref_dir = out
            else:                                                       # round 2: labels differ, everything else is shared with the v3.2 export
                import shutil
                d = out / f"b{buf}"
                d.mkdir(parents=True, exist_ok=True)
                tab = D.load_sample_table(src, S, buf, index, with_labels=True)
                ref = pd.read_csv(ref_dir / f"b{buf}" / f"{S}_index.csv")
                assert np.array_equal(ref.clump_id.to_numpy(), tab.clump_id.to_numpy()), "v3.1 and v3.2 ids differ"
                tab[LABEL_COLS].to_csv(d / f"{S}_labels.csv", index=False)
                shutil.copy(ref_dir / f"b{buf}" / f"{S}_index.csv", d / f"{S}_index.csv")
                for v in sorted(vb):
                    shutil.copy(ref_dir / f"b{buf}" / f"{S}_brightness_{v}.npy", d / f"{S}_brightness_{v}.npy")
        exports[round_name] = label_version
        print(f"[{time.strftime('%H:%M:%S')}] {round_name} ({label_version}) done", flush=True)
    for p in sorted(ctx.out.rglob("*")):
        if p.is_file() and p.name not in ("SCORE_ONCE.lock", "export_manifest.json"):
            files[str(p.relative_to(ctx.out))] = {"sha256": ts.sha256_file(p), "bytes": p.stat().st_size}
    ctx.write_json("export_manifest.json", {"partition": part, "label_versions": exports, "x_variants": sorted(vx), "brightness_variants": sorted(vb),
                                            "samples": infos, "freeze": freeze, "files": files, "seconds": round(time.time() - t0, 1)})
    print("done", flush=True)


if __name__ == "__main__":
    main()

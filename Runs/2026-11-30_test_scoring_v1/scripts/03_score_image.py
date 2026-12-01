#!/usr/bin/env python3
"""Step 3 of the one-shot scoring run: score the saved image-probe heads (round 3: image probe v2; round 2: image probe v1) on one partition.

Runs where the extracted features are (pt10; numpy + pandas + scipy only, no torch, no scikit-learn fit).  Reads the plan
(``ts_common.PLAN_REL``) for the list of models; never lists models itself.

What it does, per listed head
  round 3 (``plan.round3.image_primary`` / ``image_controls``; heads of ``--heads-r3``, saved by ``fit_probe_v2.py``):
    * npz + json sidecar SHA-256 against the freeze (``ts_common.verify_model_files``) and the sidecar's own ``npz_sha256``;
      loaded with ``np.load(allow_pickle=False)`` (``v2_heads.SavedHead``);
    * the SELECTED penalty = the sidecar's ``roles['full_grid']`` grid index (the validation minimiser of the main metric over the full
      19-value grid, clipped scoring for the mean class; ties to the stronger penalty).  It is cross-checked against the fit json
      (``--fits-dir``: ``v2_lib.select_best`` of the stored grid) and its penalty value against the fit's ``lambda_grid``;
    * features of the partition's clumps from the export / extracted features (same matrix layout as ``fit_probe_v2.Workspace.matrix``),
      standardised with the head's STORED training mean / scale (``SavedHead.predict_raw`` -> ``V.apply_standardization``), head applied at
      the selected row: probability (logistic) or raw value (ridge); mean class additionally clipped to [1, 2] (``V.clip_mean_class``).
      Probabilities are NOT clipped here (the original pipeline stores the raw probability; the 1e-15 clip belongs to the log-loss metric).
  round 2 (``plan.round2.image_configs``; heads of ``--heads-r2``, saved by ``Runs/2026-11-29_round2_save_v1/scripts/02_probe_save.py``):
    * one selected head per file (arrays coef, intercept, mu, sd, is_logistic); prediction = expit((x - mu) / sd @ coef + intercept) or the
      linear value (mean class: also clipped to [1, 2] for the plan's clipped metric; the raw value is kept in ``pred_raw``).

Rows = clumps of ``--partition`` in the export index with ``eligible_<task>`` and a non-null label (``Workspace.task_rows``).  Data come only
from ``--export-dir`` / ``--features-dir`` (round 2: ``--export-dir-r2`` / ``--features-dir-r2``; default = the same directories read with the
round-2 file layout ``<dir>/{S}_brightness.npy`` ... when ``--r2-layout v1``, or the v2 layout ``<dir>/b0/{S}_brightness_v1.npy`` and
``<features>/b0/{S}_v1_gray_{net}_none_{field,target}.npy`` when ``--r2-layout v2``).

Outputs  ``<out>/preds_image_r3/<key>.csv``, ``<out>/preds_image_r2/<key>.csv`` (clump_id, y, pred, pred_raw) and
``<out>/image_scoring_summary.json`` (per key: n rows, selected grid index and penalty, SHA-256 of head and feature files; in a dry run on
the validation partition also max |prediction - stored prediction|).  ``--reference-*`` (stored validation predictions) is a dry-run option
and is refused when the partition is the held-out one.

Guards: ``ts_common.start`` (partition switch, plan / authorisation / score-once).  ``--freeze-check skip`` is refused in held-out mode.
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
import ts_common as TS                                # noqa: E402

sys.path.insert(0, str(TS.IMG_V2 / "scripts"))
import v2_heads as HD                                 # noqa: E402
import v2_lib as V                                    # noqa: E402

FS_LABEL = {"field": "field", "field_target": "field+target"}
TASKS = ("presence", "binary_class", "mean_class")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def expit(s: np.ndarray) -> np.ndarray:
    from scipy.special import expit as _e
    return _e(s)


# ---- small utilities ---------------------------------------------------------------------------------------------------------
class Hashes:
    """SHA-256 of every input file, computed once."""
    def __init__(self):
        self.d = {}

    def __call__(self, p) -> str:
        p = str(Path(p).resolve())
        if p not in self.d:
            self.d[p] = TS.sha256_file(p)
        return self.d[p]


def manifest_hashes(export_dir: Path) -> dict:
    """{path relative to ``export_dir``: sha256} of the export manifest (``files_written`` of the v2 export, ``files`` of the v1 export), {} if none.
    The manifest is looked up inside ``export_dir`` (the older exports) and, failing that, next to it: ``01_export_test.py`` writes ONE
    ``export_manifest.json`` beside its ``export_v3_2`` / ``export_v3_1`` directories, with keys prefixed by the directory name (stripped here)."""
    export_dir = Path(export_dir)
    mp, prefix = export_dir / "export_manifest.json", ""
    if not mp.is_file():
        mp, prefix = export_dir.parent / "export_manifest.json", export_dir.name + "/"
        if not mp.is_file():
            return {}
    m = json.loads(mp.read_text())
    out = {}
    for k in ("files_written", "files"):
        for rel, r in (m.get(k) or {}).items():
            if rel.startswith(prefix):
                out[rel[len(prefix):]] = r["sha256"] if isinstance(r, dict) else r
    return out


def check_export_file(export_dir: Path, rel: str, hashes: Hashes, mani: dict, record: dict) -> Path:
    """The file must equal the export manifest's SHA-256 when the manifest lists it (abort otherwise)."""
    p = Path(export_dir) / rel
    h = hashes(p)
    if rel in mani and mani[rel] != h:
        raise TS.FreezeError(f"{p}: sha256 {h} differs from the export manifest {mani[rel]}")
    record[rel] = {"sha256": h, "in_export_manifest": rel in mani}
    return p


def write_csv(df: pd.DataFrame, path: Path, ctx) -> None:
    if ctx.is_test and path.exists():
        raise TS.TestRefused(f"refusing to overwrite {path} (score once)")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.17g")


# ---- data of one (sample, buffer): index, labels, partition rows ----------------------------------------------------------------
class Partition:
    """Index and labels of one export pair; rows of the chosen partition.  No train/validation assertion: a held-out export has its own rows only."""
    def __init__(self, ix_path: Path, lab_path: Path, partition: str):
        ix = pd.read_csv(ix_path)
        lab = pd.read_csv(lab_path)
        if not np.array_equal(ix.clump_id.to_numpy(), lab.clump_id.to_numpy()):
            raise ValueError(f"{lab_path}: rows do not follow {ix_path}")
        self.ix, self.lab, self.partition = ix, lab, partition
        self.in_part = (ix.partition == partition).to_numpy()
        if not self.in_part.any():
            raise ValueError(f"{ix_path}: no row of partition {partition!r} (partitions present: {sorted(ix.partition.unique())})")
        self.part_rows = np.flatnonzero(self.in_part)

    def task_rows(self, task: str) -> np.ndarray:
        elig = self.lab[f"eligible_{task}"].to_numpy(bool) & self.lab[task].notna().to_numpy()
        return np.flatnonzero(self.in_part & elig)

    def logn(self) -> np.ndarray:
        return self.ix["log_n_ellipse"].to_numpy(float)


def take_rows(path: Path, rows: np.ndarray) -> np.ndarray:
    a = np.load(path, mmap_mode="r", allow_pickle=False)
    return np.asarray(a[rows])


# ---- round 3 -----------------------------------------------------------------------------------------------------------------
class R3Data:
    """Feature matrices of the partition rows of round-3 specs (cached per feature group), layout of ``fit_probe_v2.Workspace.matrix``."""
    def __init__(self, export_dir, features_dir, partition, hashes, buffer):
        self.export, self.features, self.partition, self.h, self.buffer = Path(export_dir), Path(features_dir), partition, hashes, buffer
        self.mani = manifest_hashes(self.export)
        if partition != "validation" and not self.mani:           # held-out mode: the hash check is never skipped
            raise TS.FreezeError(f"no export manifest for {self.export}: the file hashes would not be checked")
        self.pt, self.cache, self.files = {}, {}, {}

    def pair(self, S: str) -> Partition:
        if S not in self.pt:
            rec = self.files.setdefault(f"export:{S}", {})
            ixp = check_export_file(self.export, f"b{self.buffer}/{S}_index.csv", self.h, self.mani, rec)
            lbp = check_export_file(self.export, f"b{self.buffer}/{S}_labels.csv", self.h, self.mani, rec)
            self.pt[S] = Partition(ixp, lbp, self.partition)
        return self.pt[S]

    def matrix(self, spec: V.Spec):
        """(F of the partition rows or None, files used)."""
        S = spec.sample
        pt = self.pair(S)
        gk = (S, spec.buffer, spec.family, spec.variant, spec.rep, spec.net, spec.ln, spec.featset)
        if gk in self.cache:
            return self.cache[gk]
        if spec.family == "control":
            if spec.net == "area_only":
                out = (None, {})
            else:
                rel = f"b{spec.buffer}/{S}_brightness_{spec.variant}.npy"
                p = check_export_file(self.export, rel, self.h, self.mani, self.files.setdefault(f"export:{S}", {}))
                B = take_rows(p, pt.part_rows)
                out = (B[:, V.brightness_columns("ell" if spec.net == "bright_ell" else "field")], {rel: self.h(p)})
        else:
            fp = self.features / spec.feature_file("field")
            fld = take_rows(fp, pt.part_rows)
            n = fld.shape[0]
            F = fld.reshape(n, -1)
            used = {spec.feature_file("field"): self.h(fp)}
            if spec.featset == "field_target":
                tp = self.features / spec.feature_file("target")
                F = np.concatenate([F, take_rows(tp, pt.part_rows).reshape(n, -1)], axis=1)
                used[spec.feature_file("target")] = self.h(tp)
            out = (F, used)
        self.cache = {gk: out}                    # one group at a time (the specs are grouped by feature file)
        return out


def stored_label_r3(spec: V.Spec) -> str:
    """Column label of the stored validation prediction file (``aggregate_v2.Entry.label``)."""
    if spec.family == "control":
        return {"bright_ell": "brightness-only (ellipse + field)", "bright_field": "brightness-only (field only, ellipse-free)",
                "area_only": "area only (log N_ellipse)"}[spec.net] + (f" [{spec.variant}]" if spec.variant != "none" else "") \
            + ("" if spec.area == "none" else f" + {spec.area}")
    return f"{spec.net} {FS_LABEL[spec.featset]} [{spec.variant}, {spec.rep}, ln={spec.ln}, area={spec.area}]"


def score_r3(items, a, ctx, hashes, summary):
    data = R3Data(a.export_dir, a.features_dir, ctx.partition, hashes, ctx.plan["buffer_arcmin"])
    expect_labels = ctx.plan["round3"]["labels"]
    # the manifest of the heads must be the frozen one
    frozen = TS.R3_IMG_FROZEN
    if frozen.is_file():
        rec = json.loads(frozen.read_text())["saved_heads"]["manifest"]["sha256"]
        got = TS.sha256_file(Path(a.heads_r3) / "manifest.csv")
        if got != rec:
            raise TS.FreezeError(f"{a.heads_r3}/manifest.csv sha256 {got} != frozen {rec}")
    out = []
    order = sorted(items, key=lambda e: (e["sample"], TS.spec_from_key(e["key"]).family, TS.spec_from_key(e["key"]).net,
                                         TS.spec_from_key(e["key"]).variant, TS.spec_from_key(e["key"]).featset, e["task"]))
    for e in order:
        key = e["key"]
        spec = TS.spec_from_key(key)
        assert spec.key() == key, (spec.key(), key)
        side_p, npz_p = Path(a.heads_r3) / f"{key}.json", Path(a.heads_r3) / f"{key}.npz"
        frozen_sha = TS.verify_model_files([side_p, npz_p]) if a.freeze_check != "skip" else {}
        side = json.loads(side_p.read_text())
        if side["label_version"] != expect_labels or side["spec"] != spec.to_dict() or side.get("smoke"):
            raise TS.FreezeError(f"{key}: sidecar label_version/spec/smoke differ from the plan ({side['label_version']}, {side.get('smoke')})")
        head = HD.SavedHead(npz_p, expected_sha256=side["npz_sha256"])
        gi = int(side["roles"]["full_grid"])
        row = head.row_of_grid_index(gi)
        lam = float(head.lam[row])
        fitchk = {}
        fj = Path(a.fits_dir) / f"{key}.json" if a.fits_dir else None
        if fj is not None and fj.is_file():
            fit = json.loads(fj.read_text())
            main = fit["main_metric"]
            gi_fit = V.select_best([g["val"][main] for g in fit["grid"]])
            if gi_fit != gi or not np.isclose(fit["lambda_grid"][gi], lam, rtol=1e-12, atol=0.0):
                raise TS.FreezeError(f"{key}: head's selected index {gi} (lambda {lam}) != fit json's {gi_fit} (lambda {fit['lambda_grid'][gi_fit]})")
            fitchk = {"fit_json_selected_index": gi_fit, "fit_json_agrees": True}
        pt = data.pair(spec.sample)
        F, used = data.matrix(spec)
        tr_rows = pt.task_rows(spec.task)
        pos = np.searchsorted(pt.part_rows, tr_rows)             # rows of the task inside the partition rows
        Fv = None if F is None else F[pos]
        logn = None if spec.area == "none" else pt.logn()[tr_rows]
        raw = head.predict_raw(Fv, logn, row)
        pred = V.finalize_prediction(spec.task, raw, clipped=True)
        df = pd.DataFrame({"clump_id": pt.ix.clump_id.to_numpy()[tr_rows], "y": pt.lab[spec.task].to_numpy(float)[tr_rows], "pred": pred, "pred_raw": raw})
        write_csv(df, ctx.out / "preds_image_r3" / f"{key}.csv", ctx)
        rec = {"round": 3, "group": e["group"], "key": key, "n": int(len(df)), "selected_grid_index": gi, "selected_penalty": lam,
               "head_npz_sha256": hashes(npz_p), "head_json_sha256": hashes(side_p), "frozen_hash_check": bool(frozen_sha),
               "feature_files_sha256": used, "head_n_train": side["n_train"], "n_features": side["n_features"], **fitchk}
        out.append((e, spec, df, rec))
        summary[key] = rec
    return out, data.files


def reference_r3(results, a, summary):
    """Dry run only: max |prediction - stored| against the stored validation prediction files (aggregate_v2 output) and the fit npz."""
    rd, cache = Path(a.reference_dir), {}
    for e, spec, df, rec in results:
        S, task = spec.sample, spec.task
        rk = (S, task)
        if rk not in cache:
            cache[rk] = pd.read_csv(rd / f"val_predictions_v2_{S}_b{spec.buffer}_{task}.csv")
        ref = cache[rk]
        col = stored_label_r3(spec)
        if col not in ref.columns:
            rec["reference_error"] = f"column {col!r} not in the stored file"
            continue
        ids_equal = bool(np.array_equal(ref.clump_id.to_numpy(), df.clump_id.to_numpy()))
        d = float(np.max(np.abs(ref[col].to_numpy(float) - df["pred"].to_numpy()))) if ids_equal else float("nan")
        rec["reference_file"] = f"val_predictions_v2_{S}_b{spec.buffer}_{task}.csv"
        rec["reference_ids_equal"] = ids_equal
        rec["max_abs_diff_vs_stored_prediction_csv"] = d                    # the csv holds 10 significant digits ('%.10g')
        if a.fits_dir:
            z = np.load(Path(a.fits_dir) / f"{spec.key()}.npz", allow_pickle=False)["val_pred_raw"][rec["selected_grid_index"]]
            elig_rows = df.shape[0]
            rec["max_abs_diff_vs_fit_npz_raw"] = float(np.max(np.abs(z - df["pred_raw"].to_numpy()))) if len(z) == elig_rows else float("nan")


# ---- round 2 -----------------------------------------------------------------------------------------------------------------
class R2Data:
    """Round-2 inputs in either layout: v1 (probe v1 export: ``{S}_brightness.npy``, ``{S}_{net}_field.npy``) or v2 (``b0/`` + gray v1-variant features)."""
    def __init__(self, export_dir, features_dir, layout, partition, hashes, buffer=0):
        self.export, self.features, self.layout, self.partition, self.h, self.buffer = Path(export_dir), Path(features_dir), layout, partition, hashes, buffer
        self.mani = manifest_hashes(self.export)
        if partition != "validation" and not self.mani:           # held-out mode: the hash check is never skipped
            raise TS.FreezeError(f"no export manifest for {self.export}: the file hashes would not be checked")
        self.pt, self.files = {}, {}

    def pair(self, S):
        if S not in self.pt:
            base = "" if self.layout == "v1" else f"b{self.buffer}/"
            rec = self.files.setdefault(f"export:{S}", {})
            ixp = check_export_file(self.export, f"{base}{S}_index.csv", self.h, self.mani, rec)
            lbp = check_export_file(self.export, f"{base}{S}_labels.csv", self.h, self.mani, rec)
            self.pt[S] = Partition_r2(ixp, lbp, self.partition)
        return self.pt[S]

    def matrix(self, S, net, featset):
        pt = self.pair(S)
        rows = pt.part_rows
        base = "" if self.layout == "v1" else f"b{self.buffer}/"
        if net in ("brightness", "brightness_allsub"):
            if self.layout == "v1":
                rel = f"{S}_brightness.npy" if net == "brightness" else f"{S}_brightness_allsub.npy"
            else:
                rel = f"b{self.buffer}/{S}_brightness_{'v1' if net == 'brightness' else 'allsub'}.npy"
            p = check_export_file(self.export, rel, self.h, self.mani, self.files.setdefault(f"export:{S}", {}))
            return take_rows(p, rows), {rel: self.h(p)}
        parts = ["field", "target"] if featset == "field_target" else ["field"]
        mats, used = [], {}
        for part in parts:
            rel = f"{S}_{net}_{part}.npy" if self.layout == "v1" else f"b{self.buffer}/{S}_v1_gray_{net}_none_{part}.npy"
            p = self.features / rel
            m = take_rows(p, rows)
            mats.append(m.reshape(m.shape[0], -1))
            used[rel] = self.h(p)
        return np.concatenate(mats, axis=1), used


class Partition_r2(Partition):
    """Same as ``Partition`` (the v1 export has no log_n_ellipse column; round-2 heads do not use it)."""


def parse_r2_key(key: str):
    S, net, fs, validity, task = key.split("__")
    return S, net, fs, validity, task


def score_r2(items, a, ctx, hashes, summary):
    layout = a.r2_layout
    ed = a.export_dir_r2 or a.export_dir
    fd = a.features_dir_r2 or a.features_dir
    data = R2Data(ed, fd, layout, ctx.partition, hashes, ctx.plan["buffer_arcmin"])
    out, cache = [], {}
    for e in sorted(items, key=lambda e: (e["sample"], e["key"])):
        key = e["key"]
        S, net, fs, validity, task = parse_r2_key(key)
        assert S == e["sample"] and task == e["task"] and validity == "none"
        npz_p, side_p = Path(a.heads_r2) / f"{key}.npz", Path(a.heads_r2) / f"{key}.json"
        frozen_sha = TS.verify_model_files([side_p, npz_p]) if a.freeze_check != "skip" else {}
        side = json.loads(side_p.read_text())
        if side["labels_version"] != ctx.plan["round2"]["labels"] or side["group"] != "v1" or side["model_id"] != key or side["status"] != "validation_only":
            raise TS.FreezeError(f"{key}: sidecar differs from the plan (labels {side['labels_version']}, group {side['group']})")
        if TS.sha256_file(npz_p) != side["npz"]["sha256"]:
            raise TS.FreezeError(f"{key}: npz sha256 differs from the sidecar's")
        z = np.load(npz_p, allow_pickle=False)
        arr = {k: z[k] for k in z.files}
        gk = (S, net, fs)
        if gk not in cache:
            cache.clear()
            cache[gk] = data.matrix(S, net, fs)
        F, used = cache[gk]
        pt = data.pair(S)
        tr_rows = pt.task_rows(task)
        pos = np.searchsorted(pt.part_rows, tr_rows)
        X = (np.asarray(F[pos], dtype=np.float64) - arr["mu"]) / arr["sd"]
        s = X @ arr["coef"] + float(arr["intercept"])
        if int(arr["is_logistic"]) == 1:
            raw = expit(s)
            pred = raw
        else:
            raw = s
            pred = V.clip_mean_class(raw)
        df = pd.DataFrame({"clump_id": pt.ix.clump_id.to_numpy()[tr_rows], "y": pt.lab[task].to_numpy(float)[tr_rows], "pred": pred, "pred_raw": raw})
        write_csv(df, ctx.out / "preds_image_r2" / f"{key}.csv", ctx)
        rec = {"round": 2, "group": "round2_image", "key": key, "n": int(len(df)), "selected_penalty": float(arr["penalty"]),
               "selected_grid_index": int(arr["penalty_index"]), "head_npz_sha256": hashes(npz_p), "head_json_sha256": hashes(side_p),
               "frozen_hash_check": bool(frozen_sha), "feature_files_sha256": used, "head_n_train": int(arr["n_train"]),
               "n_features": int(F.shape[1]), "r2_layout": layout}
        if "val_pred" in arr:
            rec["stored_head_n_validation_rows"] = int(arr["val_pred"].shape[0])
        out.append((e, key, df, rec, arr))
        summary[key] = rec
    return out, data.files


def reference_r2(results, a, summary):
    """Dry run only: against the head's own stored validation prediction (save-run, exact) and the probe-v1 prediction files (independent)."""
    rd, cache = (Path(a.reference_r2_dir) if a.reference_r2_dir else None), {}
    for e, key, df, rec, arr in results:
        S, net, fs, validity, task = parse_r2_key(key)
        if "val_pred" in arr and arr["val_pred"].shape[0] == len(df):
            rec["max_abs_diff_vs_head_val_pred_npz"] = float(np.max(np.abs(arr["val_pred"] - df["pred_raw"].to_numpy())))
        else:
            rec["max_abs_diff_vs_head_val_pred_npz"] = None
            rec["val_pred_note"] = f"head's stored val_pred has {arr['val_pred'].shape[0] if 'val_pred' in arr else None} rows, scored {len(df)}"
        if rd is not None:
            if (S, task) not in cache:
                cache[(S, task)] = pd.read_csv(rd / f"val_predictions_{S}_{task}.csv")
            ref = cache[(S, task)]
            col = {"brightness": "brightness-only", "brightness_allsub": "brightness-only (variant: background removed in all bands)"}.get(net)
            if col is None:
                col = f"{net} {FS_LABEL[fs]}" + (" (no validity)" if S == "B" else "")
            if col not in ref.columns:
                rec["reference_error"] = f"column {col!r} missing"
                continue
            r = ref.set_index("clump_id")[col]
            both = df[df.clump_id.isin(r.index)]
            rec["reference_n_overlap"] = int(len(both))
            rec["max_abs_diff_vs_probe_v1_prediction_csv"] = float(np.max(np.abs(r.loc[both.clump_id].to_numpy() - both["pred_raw"].to_numpy()))) if len(both) else None
            rec["reference_ids_equal"] = bool(np.array_equal(r.index.to_numpy(), df.clump_id.to_numpy()))


# ---- main --------------------------------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    TS.add_common_args(ap)
    ap.add_argument("--export-dir", type=Path, required=True, help="round-3 export (b0/{S}_index.csv, labels, brightness)")
    ap.add_argument("--features-dir", type=Path, required=True, help="round-3 extracted features (b0/{S}_{variant}_gray_{net}_none_{field,target}.npy)")
    ap.add_argument("--export-dir-r2", type=Path, default=None, help="round-2 export (default: --export-dir)")
    ap.add_argument("--features-dir-r2", type=Path, default=None, help="round-2 features (default: --features-dir)")
    ap.add_argument("--r2-layout", choices=("v1", "v2"), default="v2",
                    help="file layout of the round-2 inputs: v1 = probe-v1 export, v2 = the round-3 export with variant v1 and the gray v1-variant features")
    ap.add_argument("--heads-r3", type=Path, default=TS.R3_IMG_HEADS)
    ap.add_argument("--heads-r2", type=Path, default=TS.R2_IMG_HEADS)
    ap.add_argument("--freeze-check", choices=("full", "models", "skip"), default="full",
                    help="full: all three freeze records + model hashes (needs the Mac repository); models: model-file hashes only (pt10 copy); "
                         "skip: dry-run speed only, refused for the held-out partition")
    ap.add_argument("--fits-dir", type=Path, default=None, help="round-3 fit jsons / npz (cross-check of the selected penalty; dry-run reference)")
    ap.add_argument("--reference-dir", type=Path, default=None, help="dry run only: directory with val_predictions_v2_{S}_b0_{task}.csv")
    ap.add_argument("--reference-r2-dir", type=Path, default=None, help="dry run only: directory with probe v1's val_predictions_{S}_{task}.csv")
    ap.add_argument("--only", choices=("r3", "r2", "both"), default="both")
    a = ap.parse_args()
    ctx = TS.start(a, "03_score_image")
    if ctx.is_test and (a.freeze_check == "skip" or a.reference_dir or a.reference_r2_dir):
        raise TS.TestRefused("held-out mode refuses --freeze-check skip and the --reference-* options")
    plan = ctx.plan
    r3_items, r2_items = TS.expand_image_round3(plan), TS.expand_image_round2(plan)
    log(f"partition {ctx.partition}; plan sha256 {ctx.plan_sha[:16]}; {len(r3_items)} round-3 and {len(r2_items)} round-2 head configurations")
    freeze = {"mode": a.freeze_check}
    if a.freeze_check == "full":
        freeze["records"] = TS.verify_freezes()
        log("freeze records verified:", {k: v.get("n_hashes", v.get("result")) for k, v in freeze["records"].items()})
    hashes, summary, files = Hashes(), {}, {}
    res3 = res2 = []
    if a.only in ("r3", "both"):
        res3, f3 = score_r3(r3_items, a, ctx, hashes, summary)
        files["round3"] = f3
        if a.reference_dir:
            reference_r3(res3, a, summary)
        log(f"round 3: {len(res3)} heads scored")
    if a.only in ("r2", "both"):
        res2, f2 = score_r2(r2_items, a, ctx, hashes, summary)
        files["round2"] = f2
        if a.reference_dir or a.reference_r2_dir:
            reference_r2(res2, a, summary)
        log(f"round 2: {len(res2)} heads scored")
    groups = {}
    for k, r in summary.items():
        for field in ("max_abs_diff_vs_stored_prediction_csv", "max_abs_diff_vs_fit_npz_raw", "max_abs_diff_vs_head_val_pred_npz",
                      "max_abs_diff_vs_probe_v1_prediction_csv"):
            if r.get(field) is not None and r.get(field) == r.get(field):
                g = groups.setdefault(f"round{r['round']}:{r['group']}:{field}", [0, 0.0])
                g[0] += 1
                g[1] = max(g[1], r[field])
    ctx.write_json("image_scoring_summary.json", {"freeze_check": freeze, "n_round3": len(res3), "n_round2": len(res2),
                                                  "export_files": files, "dry_run_max_abs_diff_by_group": {k: {"n": n, "max": m} for k, (n, m) in groups.items()},
                                                  "models": summary})
    for k, (n, m) in sorted(groups.items()):
        log(f"{k}: n={n} max|diff|={m:.3e}")
    log("done")


if __name__ == "__main__":
    main()

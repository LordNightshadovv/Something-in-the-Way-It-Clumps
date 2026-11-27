#!/usr/bin/env python3
"""Stage 1 (Mac, one light process): catalogue-eligible, image-eligible and shared rows; counts and drop reasons;
identity checks; the input bundle for pt10.  Train and validation only; no test file is named or opened.

Catalogue side: the week9 frozen loader (`data.py`, unchanged, hash-checked against the frozen snapshot) on the assembly
v2 inputs, cell D, buffer 0, base feature set, complete_physical, sky region.  The per-clump flags below re-derive the
loader's `keep` mask step by step (task eligibility, sky region, complete physical features) and are asserted equal to the
loader's rows.
Image side: sample B (and separately A) of Runs/2026-11-27_image_cutouts_v2, rows with the task's label
(eligibility flag true and label not null, the loader rule of the image probe).
Shared = intersection, separately for train and validation.
"""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd

import cr_common as C

sys.path.insert(0, str(C.FROZEN_SCRIPTS))
import data as FD                                    # the frozen loader, unchanged   # noqa: E402

OUT = C.RUN / "outputs"
OUT_SH = OUT / "shared_sets"
OUT_IN = OUT / "pt10_inputs"
for d in (OUT, OUT_SH, OUT_IN, OUT / "verification"):
    d.mkdir(parents=True, exist_ok=True)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------------------------------------------
# 0. the frozen code is the frozen code
# ----------------------------------------------------------------------------------------------------------------
snapshot_manifest = json.loads((C.SNAPSHOT / "SHA256.json").read_text())
frozen_hashes = {}
for name in ("data", "model", "run", "score_frozen", "sweep_cell_d"):
    h = C.sha256_file(C.FROZEN_SCRIPTS / f"{name}.py")
    frozen_hashes[f"scripts/{name}.py"] = {"sha256": h, "snapshot": snapshot_manifest[f"scripts/{name}.py"],
                                           "equal": h == snapshot_manifest[f"scripts/{name}.py"]}
assert all(v["equal"] for v in frozen_hashes.values()), frozen_hashes
assert C.sha256_file(C.SNAPSHOT / "SHA256.json") == "16cd9e5193a965cc3dade2c78bdd14170a8fc50c0b57c7323477240a6bc598c0"
log("frozen scripts equal the snapshot's hashes")


# ----------------------------------------------------------------------------------------------------------------
# 1. frozen configurations from the frozen sweep receipts (hash-checked against the snapshot manifest)
# ----------------------------------------------------------------------------------------------------------------
configs = {}
receipt_hashes = {}
for sweep in ("cell_D_sweep_v1", "cell_D_presence_v1"):
    path = C.SNAPSHOT / sweep / "sweep.json"
    h = C.sha256_file(path)
    assert h == snapshot_manifest[f"{sweep}/sweep.json"], sweep
    receipt_hashes[f"{sweep}/sweep.json"] = h
    rec = json.loads(path.read_text())
    for key, sel in rec["selected"].items():
        task, family = key.split("_", 1)
        m = sel["model"]
        configs[key] = {"task": task, "estimator": m["estimator"], "setting": sel["setting"],
                        "overrides": m["parameter_overrides"], "parameters": m["parameters"], "seed": m["seed"],
                        "jobs": m["jobs"], "device": m["device"], "feature_set": m["feature_set"],
                        "selection": m["selection"], "missing_treatment": m["missing_treatment"],
                        "sweep_receipt": f"{sweep}/sweep.json", "sweep_seeds": rec["seeds"]}
assert set(configs) == {"presence_lightgbm", "presence_random_forest", "classification_lightgbm",
                        "classification_random_forest", "regression_lightgbm", "regression_random_forest"}
C.write_json(OUT_IN / "frozen_configs.json", {"configs": configs, "receipt_sha256": receipt_hashes,
                                              "snapshot_manifest_sha256": C.sha256_file(C.SNAPSHOT / "SHA256.json")})
log("frozen configs:", {k: (v["setting"], v["overrides"], v["device"], v["seed"]) for k, v in configs.items()})


# ----------------------------------------------------------------------------------------------------------------
# 2. catalogue side: the loader and its per-clump flags
# ----------------------------------------------------------------------------------------------------------------
def read_catalogue_frames(partition: str):
    """The loader's own file reads (same hash checks), returning the pieces needed for per-clump flags."""
    stem = f"{partition}_buffer_{C.BUFFER}arcmin"
    manifest = json.loads(FD._verified_bytes(C.ROOT, FD.ASSEMBLY / "assembly_summary.json", FD.MANIFEST_SHA256))
    frozen_sha = manifest["lineage"]["frozen_assembly_manifest_sha256"]
    frozen = json.loads(FD._verified_bytes(C.ROOT, FD.FROZEN_ASSEMBLY / "assembly_summary.json", frozen_sha))
    files = {key: FD.ASSEMBLY / f"{key}_{stem}.csv" for key in ("X", "y", "ids")}
    hashes = {str(p): manifest["output_sha256"][p.name] for p in files.values()}
    split_path = FD.SPATIAL / f"{stem}.csv"
    hashes[str(split_path)] = frozen["fingerprinted_context_sha256"][str(split_path)]

    def read(path, **kw):
        return pd.read_csv(io.BytesIO(FD._verified_bytes(C.ROOT, path, hashes[str(path)])), **kw)

    idt = {"clump_id": "string"}
    inputs = read(files["X"])
    labels = read(files["y"], dtype=idt)
    index = read(files["ids"], dtype=idt)
    spatial = read(split_path, usecols=["clump_id", "elia_glon", "elia_glat", "elia__dist", "spatial_section"],
                   dtype=idt)
    assert index.clump_id.equals(labels.clump_id) and index.clump_id.equals(spatial.clump_id)
    assert spatial.spatial_section.eq(partition).all()
    return inputs, labels, index, spatial, hashes


def catalogue_flags(partition: str, task: str):
    inputs, labels, index, spatial, hashes = read_catalogue_frames(partition)
    tcol, ecol = C.LABEL_COLS[task]
    target, eligible = labels[tcol], labels[ecol]
    assert pd.api.types.is_bool_dtype(eligible) and eligible.equals(target.notna())
    sky = spatial.elia_glon.between(10, 60) & spatial.elia_glat.abs().le(1)
    phys = inputs[list(FD.PHYSICAL)].notna().all(axis=1)
    keep = eligible & sky & phys
    return pd.DataFrame({
        "clump_id": index.clump_id.astype(str).to_numpy(), "parent_order": index.parent_order.to_numpy(),
        "task_eligible": eligible.to_numpy(), "in_sky": sky.to_numpy(), "phys_complete": phys.to_numpy(),
        "cat_keep": keep.to_numpy(), "y": target.to_numpy(dtype=float)}), hashes


# ----------------------------------------------------------------------------------------------------------------
# 3. image side
# ----------------------------------------------------------------------------------------------------------------
img_summary = {s: json.loads((C.IMG_RUN / "outputs" / "catalogue_inputs" / s / "assembly_summary.json").read_text())
               for s in C.SAMPLES}


def image_read(sample: str, kind: str, partition: str, **kw):
    assert partition in C.PARTITIONS
    name = f"{kind}_{partition}_buffer_{C.BUFFER}arcmin.csv"
    path = C.IMG_RUN / "outputs" / "catalogue_inputs" / sample / name
    raw = path.read_bytes()
    assert C.sha256_bytes(raw) == img_summary[sample]["output_sha256"][name], name
    return pd.read_csv(io.BytesIO(raw), **kw), C.sha256_bytes(raw)


def image_frame(sample: str, partition: str, task: str):
    ids, h1 = image_read(sample, "ids", partition, dtype={"clump_id": "string"})
    y, h2 = image_read(sample, "y", partition, dtype={"clump_id": "string"})
    assert ids.clump_id.equals(y.clump_id)
    tcol, ecol = C.LABEL_COLS[task]
    elig = y[ecol].to_numpy(bool) & y[tcol].notna().to_numpy()
    assert (y[ecol].to_numpy(bool) == y[tcol].notna().to_numpy()).all()
    return pd.DataFrame({"clump_id": ids.clump_id.astype(str).to_numpy(), "img_elig": elig,
                         "y": y[tcol].to_numpy(dtype=float)}), {f"ids_{partition}": h1, f"y_{partition}": h2}


log("reading the cutout manifest (round_trip floats), reason columns only")
mf_path = C.IMG_RUN / "outputs" / "cutout_manifest.csv"
manifest = pd.read_csv(mf_path, float_precision="round_trip",
                       usecols=["clump_id", "section", "incl_A", "incl_B", "status", "reason_A", "reason_B"])
manifest["clump_id"] = manifest.clump_id.astype(str)
manifest = manifest.set_index("clump_id")
assert manifest.index.is_unique and len(manifest) == 17596


# ----------------------------------------------------------------------------------------------------------------
# 4. identity of the feature values and labels (assembly v2 vs the image dataset's catalogue inputs)
# ----------------------------------------------------------------------------------------------------------------
def identity_check():
    out = {}
    for s in C.SAMPLES:
        for p in C.PARTITIONS:
            res = {}
            for kind in ("X", "y"):
                v2_name = f"{kind}_{p}_buffer_0arcmin.csv"
                a = pd.read_csv(C.ASSEMBLY_V2 / v2_name, dtype=str, keep_default_na=False)
                b, _ = image_read(s, kind, p, dtype=str, keep_default_na=False)
                ia = pd.read_csv(C.ASSEMBLY_V2 / f"ids_{p}_buffer_0arcmin.csv", dtype=str)
                ib, _ = image_read(s, "ids", p, dtype=str)
                if "clump_id" in a.columns:                     # y files carry the id column themselves
                    assert (a.clump_id.to_numpy() == ia.clump_id.to_numpy()).all()
                    assert (b.clump_id.to_numpy() == ib.clump_id.to_numpy()).all()
                else:
                    a.insert(0, "clump_id", ia.clump_id.to_numpy())
                    b.insert(0, "clump_id", ib.clump_id.to_numpy())
                assert list(a.columns) == list(b.columns), (list(a.columns), list(b.columns))
                common = a.merge(b, on="clump_id", suffixes=("_v2", "_img"))
                cols = [c for c in a.columns if c != "clump_id"]
                mism = {c: int((common[c + "_v2"] != common[c + "_img"]).sum()) for c in cols}
                res[kind] = {"rows_compared": int(len(common)), "columns": len(cols),
                             "cells_compared": int(len(common) * len(cols)),
                             "mismatching_cells": int(sum(mism.values())),
                             "columns_with_mismatch": [c for c, v in mism.items() if v]}
            out[f"{s}_{p}"] = res
    return out


log("identity check of X and y (text equality, all columns, all rows present in both)")
identity = identity_check()
C.write_json(OUT / "verification" / "v2_vs_image_catalogue_inputs_identity.json", identity)
for k, v in identity.items():
    assert v["X"]["mismatching_cells"] == 0 and v["y"]["mismatching_cells"] == 0, (k, v)
log("identity: zero mismatching cells in X and y for", list(identity))


# ----------------------------------------------------------------------------------------------------------------
# 5. shared sets, counts, drop reasons
# ----------------------------------------------------------------------------------------------------------------
cat_frames, img_frames, input_hashes = {}, {}, {"catalogue": {}, "image": {}}
loader_meta = {}
for task in C.TASKS:
    for p in C.PARTITIONS:
        fl, hs = catalogue_flags(p, task)
        # the loader itself, unchanged: its rows must equal the flags' keep rows
        X, y, ids, groups, meta = FD.load_split(C.ROOT, p, C.CELL, C.BUFFER, feature_set="base", complete_physical=True,
                                                task=C.TASK_TO_CAT[task])
        keep_ids = fl.clump_id[fl.cat_keep].to_numpy()
        assert (ids.astype(str).to_numpy() == keep_ids).all(), (task, p)
        assert np.array_equal(y.to_numpy(float), fl.y[fl.cat_keep].to_numpy(float))
        key = {"presence": "presence_eligible", "binary_class": "binary_eligible", "mean_class": "mean_class_eligible"}[task]
        assert meta[f"{key}_rows"] == int(fl.task_eligible.sum())
        assert meta[f"{key}_in_sky_region_rows"] == int((fl.task_eligible & fl.in_sky).sum())
        assert meta["rows"] == int(fl.cat_keep.sum())
        cat_frames[(task, p)] = fl
        loader_meta[f"{task}_{p}"] = {k: v for k, v in meta.items() if k not in ("input_sha256",)}
        input_hashes["catalogue"].update(hs)
        # the pt10 bundle: exactly the loader's X (14 base features), y, ids, groups
        bundle = X.copy()
        bundle.insert(0, "y", y.to_numpy(float))
        bundle.insert(0, "clump_id", ids.astype(str).to_numpy())
        bundle["component"] = groups.astype(str).to_numpy()
        bundle.to_csv(OUT_IN / f"catalogue_{task}_{p}.csv", index=False, float_format="%.17g")
log("loader rows equal the per-clump keep flags for every task and partition")

# v2 partition membership of every clump (for 'new row' and 'other partition' reasons)
v2_ids = {p: set(cat_frames[("presence", p)].clump_id) for p in C.PARTITIONS}

member_rows, count_rows, status_rows = [], [], []
drops_cat, drops_img = [], []
for s in C.SAMPLES:
    for task in C.TASKS:
        img_ids_all = {}
        for p in C.PARTITIONS:
            fr, hs = image_frame(s, p, task)
            img_frames[(s, task, p)] = fr
            img_ids_all[p] = set(fr.clump_id)
            input_hashes["image"].setdefault(s, {}).update(hs)
        for p in C.PARTITIONS:
            other = [q for q in C.PARTITIONS if q != p][0]
            cf, ifr = cat_frames[(task, p)], img_frames[(s, task, p)]
            cat_keep = set(cf.clump_id[cf.cat_keep])
            img_elig = set(ifr.clump_id[ifr.img_elig])
            shared = cat_keep & img_elig
            # labels of shared rows agree between the loader (assembly v2) and the image dataset
            ymap_c = cf.set_index("clump_id").y
            ymap_i = ifr.set_index("clump_id").y
            sh = sorted(shared)
            assert np.array_equal(ymap_c.loc[sh].to_numpy(), ymap_i.loc[sh].to_numpy())
            # order of shared rows = catalogue loader order
            order = [c for c in cf.clump_id[cf.cat_keep] if c in shared]
            for c in order:
                member_rows.append((s, task, p, c))
            # ---- reasons: catalogue-eligible rows that are not image-eligible
            lost_cat = sorted(cat_keep - img_elig)
            reasons_c = []
            for c in lost_cat:
                if c in img_ids_all[p]:
                    r = "listed by the image sample in this partition but label null / task-ineligible there"
                elif c in img_ids_all[other]:
                    r = "listed by the image sample in the other partition"
                elif c in manifest.index:
                    mr = manifest.at[c, f"reason_{s}"]
                    if mr == "included":
                        r = "manifest says included but clump is not in the image id lists"
                    else:
                        r = f"image sample {s} excludes the clump: {mr}"
                else:
                    r = "clump not in the image manifest"
                reasons_c.append(r)
            for r, n in pd.Series(reasons_c, dtype=object).value_counts().items():
                drops_cat.append((s, task, p, r, int(n)))
            # ---- reasons: image-eligible rows that are not catalogue-eligible
            lost_img = sorted(img_elig - cat_keep)
            cfi = cf.set_index("clump_id")
            reasons_i = []
            for c in lost_img:
                if c in cfi.index:
                    row = cfi.loc[c]
                    if not row.task_eligible:
                        r = "task-ineligible in the assembly v2 labels"
                    elif not row.in_sky:
                        r = "outside the sky region (10 <= l <= 60 deg, |b| <= 1 deg)"
                    elif not row.phys_complete:
                        r = "a physical feature is missing (complete_physical)"
                    else:
                        r = "UNEXPLAINED"
                elif c in v2_ids[other]:
                    r = "in assembly v2 but in the other partition"
                else:
                    r = "not a row of assembly v2 (new row under the image footprint)"
                reasons_i.append(r)
            for r, n in pd.Series(reasons_i, dtype=object).value_counts().items():
                drops_img.append((s, task, p, r, int(n)))
            assert "UNEXPLAINED" not in reasons_i
            # ---- counts
            fl_ = cf
            row = {
                "sample": s, "task": task, "partition": p,
                "cat_partition_rows_v2": int(len(cf)),
                "cat_task_eligible": int(cf.task_eligible.sum()),
                "cat_task_eligible_in_sky": int((cf.task_eligible & cf.in_sky).sum()),
                "cat_eligible_in_sky_complete_physical": int(cf.cat_keep.sum()),
                "img_partition_rows": int(len(ifr)),
                "img_label_eligible": int(ifr.img_elig.sum()),
                "shared": int(len(shared)),
                "cat_lost": int(len(lost_cat)), "img_lost": int(len(lost_img)),
            }
            if task != "mean_class":
                row["cat_positives"] = int(cf.y[cf.cat_keep].sum())
                row["img_positives"] = int(ifr.y[ifr.img_elig].sum())
                row["shared_positives"] = int(ymap_c.loc[sh].sum())
            else:
                row["cat_mean_label"] = float(cf.y[cf.cat_keep].mean())
                row["img_mean_label"] = float(ifr.y[ifr.img_elig].mean())
                row["shared_mean_label"] = float(ymap_c.loc[sh].mean())
            count_rows.append(row)
            # per-clump status table (both sides)
            ids_union = sorted(cat_keep | img_elig)
            for c in ids_union:
                status_rows.append((s, task, p, c, c in cat_keep, c in img_elig, c in shared))
            log(f"{s} {task:12s} {p:10s} cat {len(cat_keep):5d}  img {len(img_elig):5d}  shared {len(shared):5d}")

members = pd.DataFrame(member_rows, columns=["sample", "task", "partition", "clump_id"])
members.to_csv(OUT_SH / "membership.csv", index=False)
members.to_csv(OUT_IN / "membership.csv", index=False)
counts = pd.DataFrame(count_rows)
counts.to_csv(OUT / "shared_counts.csv", index=False)
pd.DataFrame(drops_cat, columns=["sample", "task", "partition", "reason", "n"]).to_csv(
    OUT / "drops_catalogue_eligible_not_image_eligible.csv", index=False)
pd.DataFrame(drops_img, columns=["sample", "task", "partition", "reason", "n"]).to_csv(
    OUT / "drops_image_eligible_not_catalogue_eligible.csv", index=False)
pd.DataFrame(status_rows, columns=["sample", "task", "partition", "clump_id", "catalogue_eligible", "image_eligible",
                                   "shared"]).to_csv(OUT_SH / "clump_status.csv", index=False)

# feature identity on the shared rows: the loader's X (assembly v2 values) vs the image dataset's catalogue inputs.
# The image dataset's X files hold the seven physical columns and the Herschel fluxes; the loader's 14 features are
# computed from the same columns (plus the Elia distance of the frozen spatial file).  Compare the raw columns on shared rows.
raw_cols = list(FD.PHYSICAL) + list(FD.HERSCHEL)
ident_shared = {}
for s in C.SAMPLES:
    for p in C.PARTITIONS:
        a = pd.read_csv(C.ASSEMBLY_V2 / f"X_{p}_buffer_0arcmin.csv", float_precision="round_trip")[raw_cols]
        ia = pd.read_csv(C.ASSEMBLY_V2 / f"ids_{p}_buffer_0arcmin.csv", dtype=str)
        a.insert(0, "clump_id", ia.clump_id.to_numpy())
        b, _ = image_read(s, "X", p, float_precision="round_trip")
        ib, _ = image_read(s, "ids", p, dtype=str)
        b = b[raw_cols]
        b.insert(0, "clump_id", ib.clump_id.to_numpy())
        for task in C.TASKS:
            sh = members[(members["sample"] == s) & (members.task == task) & (members.partition == p)].clump_id
            aa = a.set_index("clump_id").loc[sh]
            bb = b.set_index("clump_id").loc[sh]
            both_nan = aa.isna().to_numpy() & bb.isna().to_numpy()
            equal = (aa.to_numpy() == bb.to_numpy()) | both_nan
            ident_shared[f"{s}_{task}_{p}"] = {"shared_rows": int(len(sh)), "columns": len(raw_cols),
                                               "cells": int(equal.size), "unequal_cells": int((~equal).sum())}
            assert (~equal).sum() == 0
C.write_json(OUT / "verification" / "shared_rows_feature_identity.json", ident_shared)
log("raw feature values on shared rows equal between assembly v2 and the image dataset's catalogue inputs")

# image-dataset funnel: parents of each partition (centre rule) -> sample B / A, by the manifest's reason string
funnel = []
for s_ in C.SAMPLES:
    for p_ in C.PARTITIONS:
        mp = manifest[manifest.section == p_]
        vc = mp[f"reason_{s_}"].value_counts()
        for r_, n_ in vc.items():
            funnel.append((s_, p_, int(len(mp)), r_, int(n_)))
pd.DataFrame(funnel, columns=["sample", "partition", "parents_in_partition", "manifest_reason", "n"]).to_csv(
    OUT / "image_dataset_funnel.csv", index=False)

C.write_json(OUT / "verification" / "loader_metadata.json", loader_meta)
C.write_json(OUT / "verification" / "input_hashes.json", input_hashes)
C.write_json(OUT / "verification" / "frozen_script_hashes.json", frozen_hashes)
log("done; counts:")
print(counts.to_string())

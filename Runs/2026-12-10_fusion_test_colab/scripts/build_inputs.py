#!/usr/bin/env python3
"""Assemble frozen inputs; does not score or summarize held-out outcomes."""
from pathlib import Path
import hashlib, json, zipfile, io, shutil, tempfile
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[3]
D = Path(__file__).resolve().parents[1]
T = R / "Runs/2026-11-30_test_scoring_v1/outputs/test_run"
P = R / "Runs/2026-12-06_fusion_colab/outputs/20261206T122359350024Z"
C = (
    R
    / "Runs/2026-12-10_fusion_class_colab/outputs/colab_run_2026-12-10"
    / "fusion_class_outputs_20261210T102109270089Z.zip"
)
H1 = (
    R
    / "Models/round3_post_antigravity/image_probe_v2/2026-11-28_image_probe_v2__label_v3_2"
)
L = R / "Runs/2026-12-06_last_block_colab/week11_inputs.zip"
E = (
    R
    / "Runs/2026-12-06_last_block_colab/outputs/20261206T100444685357Z/frozen_fusion.npz"
)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


expected = {
    line.split()[1][2:]: line.split()[0]
    for line in (T / "FROZEN_TEST_SHA256.txt").read_text().splitlines()
}


def frozen(rel):
    p = T / rel
    assert rel in expected and sha(p) == expected[rel], rel
    return p


assert sha(C) == "e97490ed43727e15a204190fa9d610bab44e9a7581d9d3c02aa9d59c13c7e19e"
assert sha(E) == "639e03fe565b950f380444f9fdd8eab734a6432b5d9126fcb85c101d97486296"
features = [
    "mass",
    "temp",
    "l_bol",
    "t_bol",
    "lratio",
    "surf_dens",
    "l_bol_over_mass",
    "f70_1kpc",
    "f160_1kpc",
    "f250_1kpc",
    "f350_1kpc",
    "f500_1kpc",
    "color_70_250",
    "color_250_350",
]
with tempfile.TemporaryDirectory() as td:
    w = Path(td)
    (w / "models").mkdir()
    for task in ["presence", "binary_class", "mean_class"]:
        dst = w / "models" / task
        dst.mkdir()
        if task == "presence":
            for p in P.iterdir():
                if p.suffix in (".pt", ".npz") or p.name in (
                    "preprocessing.json",
                    "settings.json",
                ):
                    shutil.copy(p, dst / p.name)
        else:
            with zipfile.ZipFile(C) as z:
                for n in z.namelist():
                    if n.startswith("20261210T102109270089Z/" + task + "/") and (
                        n.endswith((".pt", ".npz"))
                        or n.endswith(("preprocessing.json", "settings.json"))
                    ):
                        (dst / Path(n).name).write_bytes(z.read(n))
        bundle = R / (
            "Runs/2026-12-06_fusion_colab/week11_fusion_inputs.zip"
            if task == "presence"
            else "Runs/2026-12-10_fusion_class_colab/week11_fusion_class_inputs.zip"
        )
        with zipfile.ZipFile(bundle) as z:
            (dst / "head.npz").write_bytes(
                z.read("head.npz" if task == "presence" else "head_" + task + ".npz")
            )
    # raw held-out data are copied, never inferred or scored here.
    for name in ["B_X_allsub.npy", "B_ellipse.npy", "B_index.csv", "B_labels.csv"]:
        shutil.copy(frozen("export/export_v3_2/b0/" + name), w / name)
    for task, source, ref in [
        (
            "presence",
            "r3_presence.csv",
            "preds_catalogue_r3/B__presence__full__p1-none__lgbm_logloss_optimal__native__s42.csv",
        ),
        (
            "binary_class",
            "r3_binary_class.csv",
            "preds_catalogue_r3/B__binary_class__full__p1-none__lgbm_frozen__native__s42.csv",
        ),
        (
            "mean_class",
            "r2_mean_class.csv",
            "preds_catalogue_r2/shared_B__mean_class__lightgbm.csv",
        ),
    ]:
        shutil.copy(
            frozen("s4_build/inputs/" + source), w / (task + "_test_features.csv")
        )
        shutil.copy(
            frozen("s4_catalogue_pt10/" + ref), w / (task + "_test_reference.csv")
        )
    # Reference for gating the held-out image path: the 1 Dec frozen image-only heads (ConvNeXt-Tiny field + target, allsub) and the
    # predictions that run already stored for every sample-B test clump. Both are hash-checked against the frozen records; nothing is
    # computed here. The notebook replays these heads on its own test embeddings and compares (see image_replay_gate).
    summary = json.loads(frozen("s3_image/image_scoring_summary.json").read_text())["models"]
    replay = w / "image_replay"
    replay.mkdir()
    meta = {}
    for task in ["presence", "binary_class", "mean_class"]:
        key = "B__b0__allsub__gray__convnext_tiny__none__field_target__none__" + task
        head = H1 / (key + ".npz")
        assert sha(head) == summary[key]["head_npz_sha256"], key
        preds = frozen("s3_image/preds_image_r3/" + key + ".csv")
        shutil.copy(head, replay / (task + "_head.npz"))
        shutil.copy(preds, replay / (task + "_predictions.csv"))
        meta[task] = {
            "key": key,
            "head": task + "_head.npz",
            "predictions": task + "_predictions.csv",
            "grid_index": summary[key]["selected_grid_index"],
            "n": summary[key]["n"],
            "head_npz_sha256": summary[key]["head_npz_sha256"],
            "predictions_sha256": sha(preds),
        }
    (replay / "meta.json").write_text(json.dumps(meta, indent=2))
    # Validation inputs, frozen predictions and saved representations.
    with zipfile.ZipFile(
        R / "Runs/2026-12-06_fusion_colab/week11_fusion_inputs.zip"
    ) as z:
        (w / "presence_validation_rows.csv").write_bytes(z.read("catalogue_rows.csv"))
    with zipfile.ZipFile(
        R / "Runs/2026-12-10_fusion_class_colab/week11_fusion_class_inputs.zip"
    ) as z:
        (w / "class_validation_rows.csv").write_bytes(z.read("class_rows.csv"))
    shutil.copy(
        P / "validation_predictions_and_row_losses.csv",
        w / "presence_validation_predictions.csv",
    )
    with zipfile.ZipFile(C) as z:
        for task in ["binary_class", "mean_class"]:
            (w / (task + "_validation_predictions.csv")).write_bytes(
                z.read(
                    "20261210T102109270089Z/"
                    + task
                    + "/validation_predictions_and_row_losses.csv"
                )
            )
    # Only the validation subset of frozen embeddings; sample 12 raw validation images/pool for extraction parity.
    z = np.load(E, allow_pickle=False)
    mask = z["partition"] == "validation"
    np.savez_compressed(
        w / "validation_embedding.npz",
        embedding=z["embedding"][mask],
        clump_id=z["clump_id"][mask],
    )
    with zipfile.ZipFile(L) as z:
        rows = pd.read_csv(z.open("rows.csv"))
        va = np.flatnonzero(rows.partition.eq("validation").to_numpy())
        selected = va[:12]
        for n in ["images.npy", "pool.npy"]:
            with z.open(n) as f:
                a = np.load(io.BytesIO(f.read()), allow_pickle=False)
            np.save(w / ("parity_" + n), a[selected])
            del a
        pd.DataFrame({"clump_id": rows.iloc[selected].clump_id.to_numpy()}).to_csv(
            w / "parity_ids.csv", index=False
        )
    valindex = (
        R / "Runs/2026-11-28_image_probe_v2/outputs/export_meta_v3_2/b0/B_index.csv"
    )
    shutil.copy(valindex, w / "validation_index.csv")
    for n in ["probe_torch_v2.py", "repr_plans.py", "probe_lib_v1.py"]:
        shutil.copy(R / "Runs/2026-11-28_image_probe_v2/scripts" / n, w / n)
    manifest = {
        str(p.relative_to(w)): sha(p) for p in sorted(w.rglob("*")) if p.is_file()
    }
    (w / "manifest.json").write_text(json.dumps(manifest, indent=2))
    with zipfile.ZipFile(
        D / "fusion_test_inputs.zip",
        "w",
        zipfile.ZIP_DEFLATED,
        compresslevel=4,
        allowZip64=True,
    ) as z:
        for p in sorted(w.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(w))
    print("Created companion archive:", sha(D / "fusion_test_inputs.zip"))
if __name__ == "__main__":
    pass

from pathlib import Path
import hashlib, json, zipfile, io
import pandas as pd, numpy as np

R = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sha = lambda b: hashlib.sha256(b).hexdigest()
s3 = R / "Runs/2026-12-09_catalogue_ablation_colab/catalogue_ablation_inputs.zip"
s2 = (
    R
    / "Runs/2026-12-09_catalogue_ablation_mean_class_colab/catalogue_mean_class_ablation_inputs.zip"
)
test = R / "Runs/2026-11-30_test_scoring_v1/outputs/test_run/s4_build/inputs"
ex = R / "Runs/2026-11-30_test_scoring_v1/outputs/test_run/export"
manifest = json.loads((test / "INPUTS_MANIFEST.json").read_text())
export_manifest = json.loads((ex / "export_manifest.json").read_text())
assert export_manifest["partition"] == "test"
assert manifest["partition"] == "test"
out = {}
sources = {
    str(p.relative_to(R)): sha(p.read_bytes())
    for p in [s2, s3, test / "INPUTS_MANIFEST.json"]
}
for task, zpath in [("presence", s3), ("binary_class", s3), ("mean_class", s2)]:
    with zipfile.ZipFile(zpath) as z:
        for suffix in (
            ["train", "validation", "train_cv_folds"]
            if task != "mean_class"
            else ["train", "validation"]
        ):
            out[f"data/{task}_{suffix}.csv"] = z.read(f"data/{task}_{suffix}.csv")
        receipt = json.loads(z.read("receipt.json"))
        for member, spec in receipt["files"].items():
            assert sha(z.read(member)) == spec["sha256"], member
        ref = (
            "round2_reference.json" if task == "mean_class" else "round3_reference.json"
        )
        out["reference/" + ref] = z.read("reference/" + ref)
    version = "v3_1" if task == "mean_class" else "v3_2"
    rnd = "r2" if task == "mean_class" else "r3"
    p = test / f"{rnd}_{task}.csv"
    raw = p.read_bytes()
    assert sha(raw) == manifest["files"][p.name]["sha256"]
    sources[str(p.relative_to(R))] = sha(raw)
    frame = pd.read_csv(
        io.BytesIO(raw),
        dtype={"clump_id": str, "component": str},
        float_precision="round_trip",
    )
    ep = ex / f"export_{version}/b0"
    paths = [ep / "B_index.csv", ep / "B_labels.csv"]
    for path in paths:
        assert (
            sha(path.read_bytes())
            == export_manifest["files"][str(path.relative_to(ex))]["sha256"]
        )
        sources[str(path.relative_to(R))] = sha(path.read_bytes())
    idx = pd.read_csv(paths[0], dtype={"clump_id": str})
    lab = pd.read_csv(paths[1], dtype={"clump_id": str})
    assert (
        idx.clump_id.is_unique and lab.clump_id.is_unique and frame.clump_id.is_unique
    )
    lab = lab[lab[task].notna()]
    shared = frame.merge(
        idx[["clump_id", "pmw_glon_deg", "pmw_glat_deg"]],
        on="clump_id",
        validate="one_to_one",
    ).merge(lab[["clump_id", task]], on="clump_id", validate="one_to_one")
    assert (
        len(shared) > 0
        and np.allclose(shared.y, shared[task], rtol=0, atol=1e-12)
        and shared[["pmw_glon_deg", "pmw_glat_deg"]].notna().all().all()
    )
    shared = shared.drop(columns=[task])
    out[f"data/{task}_test.csv"] = shared.to_csv(
        index=False, float_format="%.17g"
    ).encode()
    print(
        task,
        "train/test",
        len(pd.read_csv(io.BytesIO(out[f"data/{task}_train.csv"]))),
        len(shared),
    )
for name, path in {
    "dec9_classification_metrics.csv": R
    / "Runs/2026-12-09_catalogue_ablation_colab/outputs/colab_run_2026-12-09/unzipped/per_seed_metrics.csv",
    "dec9_mean_class_metrics.csv": R
    / "Runs/2026-12-09_catalogue_ablation_mean_class_colab/outputs/colab_run_2026-12-09/unzipped/per_seed_metrics.csv",
    "dec9_selected_c.csv": R
    / "Runs/2026-12-09_catalogue_ablation_colab/outputs/colab_run_2026-12-09/unzipped/linear_selected_C.csv",
}.items():
    out["reference/" + name] = path.read_bytes()
    sources[str(path.relative_to(R))] = sha(path.read_bytes())
for p in (HERE / "code").glob("*.py"):
    out["code/" + p.name] = p.read_bytes()
out["analysis.json"] = (HERE / "analysis.json").read_bytes()
receipt = {
    "sources_sha256": sources,
    "files_sha256": {k: sha(v) for k, v in sorted(out.items())},
    "cohort_rule": "Dec 1 catalogue rows intersect sample B export with non-null task label; labels and positions checked",
    "partition": "test",
    "real_predictions_computed_locally": False,
}
out["receipt.json"] = json.dumps(receipt, indent=2, sort_keys=True).encode()
with zipfile.ZipFile(
    HERE / "catalogue_ablation_test_inputs.zip", "w", compression=zipfile.ZIP_DEFLATED
) as z:
    for k, v in sorted(out.items()):
        zi = zipfile.ZipInfo(k, (2026, 12, 10, 0, 0, 0))
        zi.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(zi, v)
print(
    "zip sha256",
    sha((HERE / "catalogue_ablation_test_inputs.zip").read_bytes()),
    "receipt",
    sha(out["receipt.json"]),
)

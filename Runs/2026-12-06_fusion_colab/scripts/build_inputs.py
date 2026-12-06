from pathlib import Path
import zipfile, json, hashlib, io, shutil
import pandas as pd

root = Path.cwd()
out = root / "Runs/2026-12-06_fusion_colab"
prior = root / "Runs/2026-11-28_tabular_fair_comparison_v1/outputs"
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
with zipfile.ZipFile(root / "Runs/2026-12-06_last_block_colab/week11_inputs.zip") as z:
    rows = pd.read_csv(z.open("rows.csv"), float_precision="round_trip")
    head = z.read("head.npz")
    receipt = z.read("receipt.json")
parts = []
for part in ["train", "validation"]:
    d = pd.read_csv(
        prior / f"inputs_v3_2/catalogue_presence_{part}.csv",
        float_precision="round_trip",
    )
    d = d[["clump_id", "y"] + features]
    d["partition"] = part
    parts.append(d)
cat = pd.concat(parts)
rows = rows.merge(
    cat,
    on=["clump_id", "partition", "y"],
    validate="one_to_one",
    how="left",
    indicator=True,
)
assert (rows._merge == "both").all()
rows = rows.drop(columns="_merge")
pred = pd.read_csv(
    prior
    / "preds_v3_2/B__presence__full__p1-none__lgbm_logloss_optimal__native__s42.csv",
    float_precision="round_trip",
)
rows = rows.merge(
    pred[["clump_id", "probability_class_1"]],
    on="clump_id",
    how="left",
    validate="one_to_one",
)
assert rows.probability_class_1.notna().equals(rows.partition.eq("validation"))
rows.to_csv(out / "catalogue_rows.csv", index=False, float_format="%.17g")
(out / "head.npz").write_bytes(head)
(out / "receipt.json").write_bytes(receipt)
sources = [
    prior / "inputs_v3_2/catalogue_presence_train.csv",
    prior / "inputs_v3_2/catalogue_presence_validation.csv",
    prior / "inputs_v3_2/membership.csv",
    prior
    / "preds_v3_2/B__presence__full__p1-none__lgbm_logloss_optimal__native__s42.csv",
    root / "Runs/2026-12-06_last_block_colab/week11_inputs.zip",
]
manifest = {
    "source_sha256": {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sources
    },
    "features": features,
    "description": "Sample B shared train/validation; presence v3.2; LightGBM log-loss-selected seed 42. No test rows.",
}
(out / "provenance.json").write_text(json.dumps(manifest, indent=2))
with zipfile.ZipFile(out / "week11_fusion_inputs.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for name in ["catalogue_rows.csv", "head.npz", "receipt.json", "provenance.json"]:
        z.write(out / name, name)
print(
    "bundle",
    (out / "week11_fusion_inputs.zip").stat().st_size,
    hashlib.sha256((out / "week11_fusion_inputs.zip").read_bytes()).hexdigest(),
)

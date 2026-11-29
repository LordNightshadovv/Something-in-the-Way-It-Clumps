"""Map the frozen Astro x AI partitions to Maruccia-style class targets."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd


ASSEMBLY = Path("Runs/2026-11-21_model_ready_assembly_v2/outputs")
FROZEN_ASSEMBLY = Path("Runs/2026-11-15_model_ready_assembly_v1/outputs")
SPATIAL = Path("Runs/2026-11-15_spatial_datasets_v1/outputs")
MANIFEST_SHA256 = "93ab5cc9952fdafa8d4d4f95c4742b303f4da57126a0f0c1615628b63ad618de"

PHYSICAL = ("mass", "temp", "l_bol", "t_bol", "lratio", "surf_dens", "l_bol_over_mass")
HERSCHEL = ("f70", "f160", "f250", "f350", "f500")
BASE_FEATURES = PHYSICAL + tuple(f"{column}_1kpc" for column in HERSCHEL) + (
    "color_70_250", "color_250_350"
)
SELECTED_FEATURES = (
    "f160_1kpc", "f500_1kpc", "color_250_350", "lratio", "t_bol", "surf_dens"
)


def _verified_bytes(root: Path, relative_path: Path, expected: str) -> bytes:
    contents = (root / relative_path).read_bytes()
    if hashlib.sha256(contents).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {relative_path}")
    return contents


def load_split(
    root: Path,
    partition: str,
    cell: str,
    buffer: int,
    *,
    allow_test: bool = False,
    feature_set: str = "base",
    complete_physical: bool = True,
    task: str = "classification",
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series, dict]:
    """Return aligned features, labels, clump IDs, component IDs and provenance.

    The base feature set uses the mapped cold-clump subset of the paper's base PS.
    The selected feature set restricts this to the mapped overlap with Table 1.
    Missing photometry is retained for downstream train-fitted handling.
    Each eligible clump contributes one row regardless of its YSO count.
    """
    if partition not in {"train", "validation", "test"}:
        raise ValueError(f"Unknown partition {partition!r}")
    if partition == "test" and not allow_test:
        raise PermissionError("The frozen test partition requires explicit access")
    if cell not in {"A", "B", "C", "D"} or buffer not in {0, 1, 5}:
        raise ValueError("Expected cell A–D and buffer 0, 1 or 5 arcmin")
    if feature_set not in {"base", "selected"}:
        raise ValueError(f"Unknown predictor set {feature_set!r}")
    if task not in {"classification", "regression", "presence"}:
        raise ValueError(f"Unknown task {task!r}")

    root = Path(root)
    manifest_path = ASSEMBLY / "assembly_summary.json"
    manifest = json.loads(_verified_bytes(root, manifest_path, MANIFEST_SHA256))
    frozen_path = FROZEN_ASSEMBLY / "assembly_summary.json"
    frozen_sha = manifest["lineage"]["frozen_assembly_manifest_sha256"]
    frozen = json.loads(_verified_bytes(root, frozen_path, frozen_sha))
    stem = f"{partition}_buffer_{buffer}arcmin"
    hashes = {str(manifest_path): MANIFEST_SHA256, str(frozen_path): frozen_sha}
    assembly_files = {key: ASSEMBLY / f"{key}_{stem}.csv" for key in ("X", "y", "ids")}
    hashes.update({
        str(path): manifest["output_sha256"][path.name] for path in assembly_files.values()
    })
    split_path = SPATIAL / f"{stem}.csv"
    hashes[str(split_path)] = frozen["fingerprinted_context_sha256"][str(split_path)]

    def read(path: Path, **kwargs) -> pd.DataFrame:
        contents = _verified_bytes(root, path, hashes[str(path)])
        return pd.read_csv(io.BytesIO(contents), **kwargs)

    id_type = {"clump_id": "string"}
    inputs = read(assembly_files["X"])
    labels = read(assembly_files["y"], dtype=id_type)
    index = read(assembly_files["ids"], dtype=id_type)
    spatial = read(
        split_path,
        usecols=[
            "clump_id", "elia_glon", "elia_glat", "elia__dist", "spatial_section",
            "shared_entity_component_id", "shared_identity_crosses_sections",
        ],
        dtype={**id_type, "shared_entity_component_id": "string"},
    )
    if (
        manifest["status"] != "passed"
        or len(index) != manifest["rows_by_partition"][stem]["rows"]
        or tuple(inputs.columns) != tuple(manifest["feature_columns"])
        or len(inputs) != len(index)
        or index.clump_id.isna().any()
        or not index.clump_id.is_unique
        or not index.parent_order.is_unique
        or not index.clump_id.equals(labels.clump_id)
        or not index.clump_id.equals(spatial.clump_id)
    ):
        raise ValueError(f"Frozen assembly alignment or schema mismatch for {stem}")
    if (
        not spatial.spatial_section.eq(partition).all()
        or spatial.shared_entity_component_id.isna().any()
        or not spatial.shared_identity_crosses_sections.eq(False).all()
    ):
        raise ValueError(f"Invalid frozen spatial component assignments for {stem}")

    prefix = f"cell_{cell}__"
    binary = labels[prefix + "binary_class"]
    mean_class = labels[prefix + "mean_class"]
    binary_eligible = labels[prefix + "eligible_binary_class"]
    mean_eligible = labels[prefix + "eligible_mean_class_regression"]
    if (
        not pd.api.types.is_bool_dtype(binary_eligible)
        or not pd.api.types.is_bool_dtype(mean_eligible)
        or not binary_eligible.equals(binary.notna())
        or not mean_eligible.equals(mean_class.notna())
        or not binary_eligible.equals(mean_eligible)
        or not mean_class[mean_eligible].between(1, 2).all()
        or not binary[binary_eligible].eq(mean_class[mean_eligible].gt(1.5).astype("int8")).all()
    ):
        raise ValueError(f"Unexpected binary label/mask relationship for cell {cell} in {stem}")
    if task == "presence":
        target = labels[prefix + "has_detected_yso"]
        eligible = labels[prefix + "eligible_presence"]
        if (not pd.api.types.is_bool_dtype(eligible) or not eligible.equals(target.notna())
                or not target[eligible].isin([0, 1]).all()):
            raise ValueError(f"Invalid presence labels or mask in {stem}")
        target_name, target_dtype, eligibility_key = "has_detected_yso", "int8", "presence_eligible"
    elif task == "classification":
        target, eligible = binary, binary_eligible
        target_name, target_dtype, eligibility_key = "binary_class", "int8", "binary_eligible"
    else:
        target, eligible = mean_class, mean_eligible
        target_name, target_dtype, eligibility_key = "mean_class", "float64", "mean_class_eligible"

    # Coordinates and distance come from Elia. Distance is used only to scale flux.
    sky = spatial.elia_glon.between(10, 60) & spatial.elia_glat.abs().le(1)
    physical = inputs[list(PHYSICAL)]
    physical_available = physical.notna().all(axis=1)
    keep = eligible & sky
    if complete_physical:
        keep &= physical_available

    distance = spatial.elia__dist.where(np.isfinite(spatial.elia__dist) & spatial.elia__dist.gt(0))
    flux = inputs[list(HERSCHEL)]
    scaled_flux = flux.mul(distance.pow(2), axis=0).add_suffix("_1kpc")
    log_flux = np.log10(flux)
    colors = pd.DataFrame({
        "color_70_250": -2.5 * (log_flux.f70 - log_flux.f250),
        "color_250_350": -2.5 * (log_flux.f250 - log_flux.f350),
    })
    columns = BASE_FEATURES if feature_set == "base" else SELECTED_FEATURES
    X = pd.concat([physical, scaled_flux, colors], axis=1).loc[keep, list(columns)]
    X = X.reset_index(drop=True)
    y = target[keep].astype(target_dtype).reset_index(drop=True).rename(target_name)
    ids = index.clump_id[keep].reset_index(drop=True)
    groups = spatial.shared_entity_component_id[keep].reset_index(drop=True)
    metadata = {
        "partition": partition,
        "cell": cell,
        "buffer_arcmin": buffer,
        "task": task,
        "target": target_name,
        "feature_set": feature_set,
        "complete_physical": complete_physical,
        "input_sha256": hashes,
        "partition_rows": len(index),
        f"{eligibility_key}_rows": int(eligible.sum()),
        f"{eligibility_key}_in_sky_region_rows": int((eligible & sky).sum()),
        f"{eligibility_key}_in_sky_region_complete_physical_rows": int(
            (eligible & sky & physical_available).sum()
        ),
        "rows": len(X),
        "components": int(groups.nunique()),
        "invalid_distance_rows_in_sample": int(distance[keep].isna().sum()),
        "missing_by_feature": {column: int(count) for column, count in X.isna().sum().items()},
    }
    if task != "regression":
        metadata["class_counts"] = {int(label): int(count) for label, count in y.value_counts().items()}
    else:
        metadata["mean_class_summary"] = {
            "minimum": float(y.min()) if len(y) else None,
            "maximum": float(y.max()) if len(y) else None,
            "mean": float(y.mean()) if len(y) else None,
            "fractional_rows": int(y.between(1, 2, inclusive="neither").sum()),
        }
    return X, y, ids, groups, metadata

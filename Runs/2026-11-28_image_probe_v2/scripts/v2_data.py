#!/usr/bin/env python3
"""Train / validation data access of the image probe v2 (Mac side).  Mirrors ``model_input_v2.load_inputs`` for ids, rows and
labels, and adds the two grouping columns the bootstrap and the field-recognition gate need.

TEST DISCIPLINE.  Every path builder refuses any partition other than ``train`` / ``validation`` (``PartitionLocked``).
Files that hold rows of all sections (``arrays/index.csv``, ``cutout_manifest.csv``) are read in chunks and the rows of the
held-out section are DROPPED AT READ TIME (``read_nontest``); they hold geometry and build flags only, never labels.  No
label file, ids file or per-partition table of the held-out section is ever named in this module.

Columns used
  * ``arrays/index.csv``      clump_id, row, section, pmw_glon_deg, pmw_glat_deg           (rows of train/validation only)
  * ``catalogue_inputs/S/ids_{part}_buffer_{b}arcmin.csv``  clump_id                    (the loader's rows, in order)
  * ``<label root>/S/y_{part}_buffer_{b}arcmin.csv``        cell-D labels and eligibility (the three tasks).  The label root is the one
                              of the ``label_version`` of ``configs/rerun_config.json`` (v3.2: ``Runs/2026-11-29_image_catalogue_inputs_v3_2``;
                              v3.1: ``Runs/2026-11-27_image_cutouts_v2``); every label file is checked against the receipt of the version
                              before it is read (``v2_labels``, fail closed).  ``catalogue_inputs/S/ids_*`` stays in the dataset run (byte-identical)
  * ``splits/S/{part}_buffer_{b}arcmin.csv``  shared_entity_component_id, spatial_section  (cluster id of the bootstrap)
  * ``cutout_manifest.csv``   field_lon_{band}   (source Hi-GAL tile = ``field_lon_250``; agreement across bands recorded)
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v2_upstream as UP   # noqa: E402
import v2_labels as LB     # noqa: E402

PARTS: Tuple[str, ...] = ("train", "validation")
BUFFERS = (0, 1, 5)
SAMPLES = ("A", "B")
BANDS = (70, 160, 250, 350, 500)

# task -> (cell-D label column suffix, eligibility column suffix); identical to ``model_input_v2.TASKS``
TASKS = {
    "presence": ("has_detected_yso", "eligible_presence"),
    "binary_class": ("binary_class", "eligible_binary_class"),
    "mean_class": ("mean_class", "eligible_mean_class_regression"),
}
CELL = "D"
TILE_BAND = 250


class PartitionLocked(RuntimeError):
    """A partition other than train / validation was requested."""


def guard_part(part: str) -> str:
    if part not in PARTS:
        raise PartitionLocked(f"partition {part!r} is not available to this run (train and validation only)")
    return part


@dataclass
class DataSource:
    """Location of the dataset run (``Runs/2026-11-27_image_cutouts_v2``: arrays, manifest, splits, constants, ids files) and of the
    label files (``labels``: default = the ``label_version`` of ``configs/rerun_config.json``, v3.2 in round 3)."""
    run: Path = UP.DATA_RUN
    labels: Optional[LB.LabelSource] = None

    @property
    def label_source(self) -> LB.LabelSource:
        if self.labels is None:
            self.labels = LB.LabelSource.from_config()
        return self.labels

    @property
    def label_version(self) -> str:
        return self.label_source.version

    @property
    def out(self) -> Path:
        return Path(self.run) / "outputs"

    @property
    def arrays(self) -> Path:
        return self.out / "arrays"

    def ids_path(self, sample: str, buffer: int, part: str) -> Path:
        return self.out / "catalogue_inputs" / sample / f"ids_{guard_part(part)}_buffer_{int(buffer)}arcmin.csv"

    def y_path(self, sample: str, buffer: int, part: str) -> Path:
        """The label file of the label version (NOT ``<run>/outputs/catalogue_inputs``, which holds the v3.1 labels)."""
        return self.label_source.y_path(sample, buffer, guard_part(part))

    def split_path(self, sample: str, buffer: int, part: str) -> Path:
        return self.out / "splits" / sample / f"{guard_part(part)}_buffer_{int(buffer)}arcmin.csv"

    @property
    def manifest_path(self) -> Path:
        return self.out / "cutout_manifest.csv"

    @property
    def constants_path(self) -> Path:
        return self.out / "normalization_constants.json"


def read_nontest(path, usecols, section_col: str = "section", chunksize: int = 20000, **kw) -> pd.DataFrame:
    """Read a table that spans all sections in chunks and keep ONLY the train / validation rows (the others are discarded
    chunk by chunk and never accumulated)."""
    usecols = list(dict.fromkeys(list(usecols) + [section_col]))
    keep = []
    for ch in pd.read_csv(path, usecols=usecols, chunksize=chunksize, **kw):
        keep.append(ch[ch[section_col].isin(PARTS)])
    return pd.concat(keep, ignore_index=True)


def read_index(src: DataSource) -> pd.DataFrame:
    return read_nontest(src.arrays / "index.csv", ["clump_id", "row", "pmw_glon_deg", "pmw_glat_deg"])


def load_ids_rows(src: DataSource, sample: str, buffer: int, part: str,
                  index: Optional[pd.DataFrame] = None) -> Tuple[np.ndarray, np.ndarray]:
    """ids (in the order of the ids file) and array rows of the clumps of one sample / buffer / partition (the loader's rule)."""
    if sample not in SAMPLES:
        raise ValueError(f"sample must be one of {SAMPLES}")
    if int(buffer) not in BUFFERS:
        raise ValueError("buffer must be 0, 1 or 5 (arcmin)")
    ids = pd.read_csv(src.ids_path(sample, buffer, part), usecols=["clump_id"]).clump_id.to_numpy(np.int64)
    index = read_index(src) if index is None else index
    ix = index.set_index("clump_id")
    missing = [int(c) for c in ids if int(c) not in ix.index]
    if missing:
        raise ValueError(f"{len(missing)} clumps of the requested partition are not in the train/validation index")
    if (ix.loc[ids, "section"].to_numpy() != part).any():
        raise ValueError("a clump of the requested partition has a different section in the index")
    return ids, ix.loc[ids, "row"].to_numpy(np.int64)


def load_labels(src: DataSource, sample: str, buffer: int, part: str, ids: np.ndarray) -> pd.DataFrame:
    """Cell-D label, eligibility of the three tasks for the clumps ``ids`` of one partition (alignment checked)."""
    cols = ["clump_id"]
    for col, mask in TASKS.values():
        cols += [f"cell_{CELL}__{col}", f"cell_{CELL}__{mask}"]
    src.label_source.verify_y_file(sample, buffer, part)                       # fail closed: the file must be the one of the label version
    y = pd.read_csv(src.y_path(sample, buffer, part), usecols=cols)
    if not np.array_equal(y.clump_id.to_numpy(np.int64), np.asarray(ids, dtype=np.int64)):
        raise ValueError("label rows do not follow the ids file")
    out = pd.DataFrame({"clump_id": y.clump_id.to_numpy(np.int64)})
    for task, (col, mask) in TASKS.items():
        out[task] = y[f"cell_{CELL}__{col}"].to_numpy(float)
        out[f"eligible_{task}"] = y[f"cell_{CELL}__{mask}"].astype(bool).to_numpy()
    src.label_source.verify_counts(sample, buffer, part, int(out["eligible_presence"].sum()))
    return out


def load_split_meta(src: DataSource, sample: str, buffer: int, part: str, ids: np.ndarray) -> pd.DataFrame:
    """shared_entity_component_id (cluster of the bootstrap) of the clumps ``ids`` of one partition."""
    s = pd.read_csv(src.split_path(sample, buffer, part),
                    usecols=["clump_id", "shared_entity_component_id", "spatial_section"])
    if not np.array_equal(s.clump_id.to_numpy(np.int64), np.asarray(ids, dtype=np.int64)):
        raise ValueError("split-file rows do not follow the ids file")
    if not (s.spatial_section == part).all():
        raise ValueError("a clump of the split file has a different spatial section")
    return pd.DataFrame({"clump_id": s.clump_id.to_numpy(np.int64),
                         "cluster_id": s.shared_entity_component_id.to_numpy(np.int64)})


def load_tiles(src: DataSource, ids: np.ndarray) -> pd.DataFrame:
    """Source Hi-GAL tile of each clump (``field_lon_250``) and whether all five bands came from the same tile."""
    cols = ["clump_id"] + [f"field_lon_{b}" for b in BANDS]
    man = read_nontest(src.manifest_path, cols, float_precision="round_trip").set_index("clump_id")
    ids = np.asarray(ids, dtype=np.int64)
    if not np.isin(ids, man.index.to_numpy()).all():
        raise ValueError("clumps missing from the manifest")
    m = man.loc[ids]
    fl = m[[f"field_lon_{b}" for b in BANDS]].to_numpy(float)
    return pd.DataFrame({"clump_id": ids, "tile": m[f"field_lon_{TILE_BAND}"].to_numpy(float),
                         "tile_bands_agree": (fl == fl[:, [BANDS.index(TILE_BAND)]]).all(axis=1)})


def load_sample_table(src: DataSource, sample: str, buffer: int, index: Optional[pd.DataFrame] = None,
                      with_labels: bool = True) -> pd.DataFrame:
    """One table for train rows followed by validation rows (the export order): clump_id, partition, array_row, glon, glat,
    cluster_id, tile, tile_bands_agree, plus labels / eligibility of the three tasks."""
    index = read_index(src) if index is None else index
    ix = index.set_index("clump_id")
    parts = []
    for part in PARTS:
        ids, rows = load_ids_rows(src, sample, buffer, part, index)
        lab = load_labels(src, sample, buffer, part, ids) if with_labels else pd.DataFrame({"clump_id": ids})
        meta = load_split_meta(src, sample, buffer, part, ids)
        tab = lab.copy()
        tab.insert(1, "partition", part)
        tab.insert(2, "array_row", rows)
        tab.insert(3, "pmw_glon_deg", ix.loc[ids, "pmw_glon_deg"].to_numpy())
        tab.insert(4, "pmw_glat_deg", ix.loc[ids, "pmw_glat_deg"].to_numpy())
        tab.insert(5, "cluster_id", meta.cluster_id.to_numpy())
        parts.append(tab)
    t = pd.concat(parts, ignore_index=True)
    tiles = load_tiles(src, t.clump_id.to_numpy())
    t["tile"] = tiles.tile.to_numpy()
    t["tile_bands_agree"] = tiles.tile_bands_agree.to_numpy()
    if t.clump_id.duplicated().any():
        raise ValueError("duplicate clump ids")
    return t


def load_background(src: DataSource) -> Tuple[np.ndarray, np.ndarray]:
    """(background (N,5) float32, scatter float64 (N,5)).  Indexed by array row; callers take train/validation rows only.

    The scatter (BKGSIG) is read from the float64 manifest columns of the train/validation rows, exactly as
    ``fit_normalization.py`` does, and returned in an (N,5) array with NaN for rows that were not read."""
    bkg = np.load(src.arrays / "background.npy")
    cols = ["clump_id", "row"] + [f"bkg_sig_{b}" for b in BANDS]
    man = read_nontest(src.manifest_path, cols, float_precision="round_trip")
    sig = np.full(bkg.shape, np.nan, dtype=np.float64)
    sig[man.row.to_numpy(np.int64)] = np.stack([man[f"bkg_sig_{b}"].to_numpy(float) for b in BANDS], axis=1)
    return bkg, sig

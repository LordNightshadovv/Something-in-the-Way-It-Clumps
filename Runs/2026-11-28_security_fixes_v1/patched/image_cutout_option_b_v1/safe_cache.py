"""Pickle-free per-band checkpoint format for ``rule_b_all.py`` (remediation S1; new file).

The original script cached each band's candidate table (a DataFrame with one string column) and the per-parent
"missing everywhere" count with ``pickle.dump`` / ``pickle.load`` under ``--work-dir`` (``cand_b{band}.pkl``) and
called ``pickle.load`` BEFORE comparing the stored ``tag``.  Here a checkpoint is an ``.npz`` read with
``np.load(..., allow_pickle=False)``:

* ``tag_json``  - the tag dict as a JSON string (0-d ``<U`` array);
* ``columns``   - candidate-table column names (``<U``);
* ``col__<name>`` - one numeric or ``<U`` array per column (strings are ``<U``, never ``object``);
* ``union``     - the per-parent integer vector.

``load_band_checkpoint`` reads ONLY ``tag_json`` first and returns ``None`` on a mismatch without touching the data members.
Legacy ``.pkl`` caches are never opened.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Optional, Tuple

import numpy as np
import pandas as pd

FORMAT = "rule_b_band_checkpoint_v1"


def _column_array(series: pd.Series) -> np.ndarray:
    a = series.to_numpy()
    if a.dtype.kind in "biuf":
        return a
    return np.asarray(series.astype(str).tolist(), dtype="U") if len(series) else np.asarray([], dtype="U1")


def save_band_checkpoint(path, tag: Mapping, cand: pd.DataFrame, union: np.ndarray) -> None:
    """Atomically write ``path`` (``.npz``): never an object array, so it always loads with ``allow_pickle=False``."""
    path = Path(path)
    arrays = {f"col__{c}": _column_array(cand[c]) for c in cand.columns}
    payload = dict(format=np.asarray(FORMAT), tag_json=np.asarray(json.dumps(dict(tag), sort_keys=True)),
                   columns=np.asarray(list(cand.columns), dtype="U"), union=np.asarray(union), **arrays)
    bad = [k for k, v in payload.items() if v.dtype.hasobject]
    if bad:
        raise TypeError(f"object arrays are not allowed in a checkpoint: {bad}")
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **payload)
    tmp.replace(path)


def load_band_checkpoint(path, tag: Mapping) -> Optional[Tuple[pd.DataFrame, np.ndarray]]:
    """(candidate table, union vector) if ``path`` exists and was written for ``tag``; else ``None`` (recompute).

    The tag is compared before any data member is read.  Anything unreadable without pickle raises or returns ``None``;
    pickle is never enabled.
    """
    path = Path(path)
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            if "tag_json" not in z.files or "format" not in z.files or str(z["format"]) != FORMAT:
                return None
            if json.loads(str(z["tag_json"])) != json.loads(json.dumps(dict(tag), sort_keys=True)):
                return None
            columns = [str(c) for c in z["columns"]]
            cand = pd.DataFrame({c: z[f"col__{c}"] for c in columns}, columns=columns)
            return cand, z["union"]
    except (ValueError, OSError, KeyError, json.JSONDecodeError):
        return None

"""Pickle-free .npz helpers (remediation S1; new file, not a copy of any frozen script).

* ``ids_as_u32``: clump ids as fixed-width unicode (``<U32``), never ``object``, with an explicit length assertion.
* ``save_npz_safe``: ``np.savez`` that refuses any object-dtype array (an object array in an .npz is a pickle).
* ``load_npz_safe``: ``np.load(..., allow_pickle=False)`` of the requested keys; raises on an object-dtype member.
* ``load_legacy_object_npz_verified``: for legacy files written before this fix (``clump_id`` stored as ``dtype=object``):
  the file's bytes are read ONCE, their SHA-256 is checked against a pinned value, and the pickled member is deserialised from
  those very bytes (``io.BytesIO``), never from a second open of the path (no time-of-check / time-of-use gap: replacing the
  file after the check cannot change what is unpickled).  A mismatch or an unpinned file raises and nothing is unpickled.

Pure numpy / hashlib; importable on the Mac and on pt10.
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional

import numpy as np

ID_DTYPE = "U32"
ID_MAXLEN = 32


class UnpinnedLegacyFile(RuntimeError):
    """A legacy object-dtype .npz has no pinned SHA-256: it is not deserialised."""


class LegacyHashMismatch(RuntimeError):
    """A legacy object-dtype .npz does not match its pinned SHA-256: it is not deserialised."""


def sha256_file(path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def ids_as_u32(ids: Iterable) -> np.ndarray:
    """Clump ids -> fixed-width unicode ``<U32``.  Raises ValueError if any id is longer than 32 characters."""
    strings = [str(i) for i in ids]
    longest = max((len(s) for s in strings), default=0)
    if longest > ID_MAXLEN:
        raise ValueError(f"clump id of {longest} characters exceeds the {ID_MAXLEN}-character limit of dtype {ID_DTYPE}")
    return np.asarray(strings, dtype=ID_DTYPE)


def save_npz_safe(path, **arrays) -> None:
    """``np.savez`` that refuses object-dtype arrays (they would be stored as pickles)."""
    bad = [k for k, v in arrays.items() if np.asarray(v).dtype.hasobject]
    if bad:
        raise TypeError(f"object-dtype arrays are not allowed in a pickle-free npz: {bad}")
    np.savez(path, **{k: np.asarray(v) for k, v in arrays.items()})


def load_npz_safe(path, keys: Optional[Iterable[str]] = None) -> Dict[str, np.ndarray]:
    """Load ``keys`` (default: every member) with ``allow_pickle=False``.  An object-dtype member raises ValueError."""
    with np.load(path, allow_pickle=False) as z:
        wanted = list(z.files) if keys is None else list(keys)
        return {k: z[k] for k in wanted}


def load_legacy_object_npz_verified(path, pinned_sha256: Mapping[str, str], keys: Optional[Iterable[str]] = None
                                    ) -> Dict[str, np.ndarray]:
    """Load a legacy .npz that holds object arrays, after verifying its full SHA-256 against ``pinned_sha256``.

    The file is read once: the digest is taken over the bytes that are then unpickled (``io.BytesIO``), so a replacement of the
    file between the check and the load cannot change what is deserialised (no TOCTOU).  Legacy repeats files are small
    (a few hundred kB); holding them in memory is fine.

    ``pinned_sha256`` maps the file NAME (``Path(path).name``) to the expected 64-hex digest.  Object-dtype members are
    returned as ``<U32`` arrays (the pickle is read only after the hash matched; use :func:`ids_as_u32` semantics).
    """
    path = Path(path)
    expected = pinned_sha256.get(path.name)
    if expected is None:
        raise UnpinnedLegacyFile(f"{path.name} has no pinned SHA-256; refusing allow_pickle=True")
    data = path.read_bytes()                              # the ONLY read of the file: the hash and the unpickling use these bytes
    observed = sha256_bytes(data)
    if observed != expected:
        raise LegacyHashMismatch(f"{path.name}: SHA-256 {observed} != pinned {expected}; refusing allow_pickle=True")
    out: Dict[str, np.ndarray] = {}
    with np.load(io.BytesIO(data), allow_pickle=True) as z:     # safe only because THESE bytes were verified above
        for k in (list(z.files) if keys is None else list(keys)):
            a = z[k]
            out[k] = ids_as_u32(a.tolist()) if a.dtype.hasobject else a
    return out


def save_repeats_npz(path, clump_id, y, probability_class_1) -> None:
    """The repeats file of ``02b_presence_gpu_repeats.py``: ``clump_id`` as ``<U32`` (was ``dtype=object``), numeric ``y`` and
    ``probability_class_1`` (repeats x rows).  Raises if an id is longer than 32 characters or any array has object dtype."""
    save_npz_safe(path, clump_id=ids_as_u32(clump_id), y=np.asarray(y), probability_class_1=np.asarray(probability_class_1))

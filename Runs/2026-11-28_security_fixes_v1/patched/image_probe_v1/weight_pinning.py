"""Torch-free pinning and path-containment logic for ``fetch_weights.py`` (remediation S2; new file).

The pinned digests are the full 256-bit SHA-256 of the two official torchvision ``IMAGENET1K_V1`` checkpoints.  They equal the
digests recorded when the weights were fetched (Runs/2026-11-27_image_probe_v1/outputs/weights_hashes.json); the unit tests
cross-check this file against that record.  The embedded 8-hex-character filename prefix is NOT trusted as a check by itself:
an attacker only has to match 32 bits for it.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Mapping, Optional

PINNED_SHA256: Mapping[str, str] = {
    "resnet18-f37072fd.pth": "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec",
    "convnext_tiny-983f1562.pth": "983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d",
}
OFFICIAL_PREFIX = "https://download.pytorch.org/models/"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class WeightHashMismatch(RuntimeError):
    """The file's full SHA-256 differs from the pinned digest."""


class UnpinnedWeightFile(RuntimeError):
    """No pinned digest exists for this file name."""


class TorchHomeOutsideWork(RuntimeError):
    """TORCH_HOME is not inside the work directory."""


def sha256_file(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def embedded_prefix(file_name: str) -> str:
    m = re.search(r"-([a-f0-9]+)\.", file_name)
    if not m:
        raise ValueError(f"no embedded hash prefix in {file_name!r}")
    return m.group(1)


def check_pin_table(pins: Mapping[str, str]) -> None:
    """Every pin is a 64-hex digest that starts with the prefix embedded in its file name."""
    for name, digest in pins.items():
        if not _HEX64.match(digest):
            raise ValueError(f"{name}: pinned digest is not 64 lowercase hex characters")
        if not digest.startswith(embedded_prefix(name)):
            raise ValueError(f"{name}: pinned digest does not start with the filename prefix")


def verify_full_sha256(path, pins: Mapping[str, str] = PINNED_SHA256) -> str:
    """Return the file's SHA-256 if it equals the full 64-hex pinned digest for ``Path(path).name``; raise otherwise.

    A file whose digest merely starts with the 8-character filename prefix is rejected.
    """
    path = Path(path)
    expected = pins.get(path.name)
    if expected is None:
        raise UnpinnedWeightFile(f"no pinned SHA-256 for {path.name}")
    observed = sha256_file(path)
    if observed != expected:
        raise WeightHashMismatch(f"{path.name}: SHA-256 {observed} != pinned {expected}")
    return observed


def check_torch_home(torch_home, work: Path) -> Path:
    """Resolve ``torch_home`` and require it to lie inside ``work`` (path containment, not a string prefix).

    ``/w/work-evil`` passes ``str(...).startswith("/w/work")`` but is not inside ``/w/work``; ``Path.is_relative_to`` says no.
    """
    resolved = Path(torch_home).resolve()
    if not resolved.is_relative_to(Path(work).resolve()):
        raise TorchHomeOutsideWork(f"TORCH_HOME {resolved} must be inside the work directory {Path(work).resolve()}")
    return resolved

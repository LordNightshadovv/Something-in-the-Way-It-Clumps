#!/usr/bin/env python3
"""PATCHED COPY (remediation S2, 2026-11-28) of Runs/2026-11-27_image_probe_v1/scripts/fetch_weights.py.

Differences from the original (the original is SHA-256 recorded in that run's outputs/provenance.json and is NOT edited):
  * The downloaded file is verified against the pinned FULL 64-hex SHA-256 (``weight_pinning.PINNED_SHA256``), not only against
    the 8-hex-character prefix embedded in the file name.  The prefix check of ``torch.hub`` is kept as an additional early check
    (``download_url_to_file(..., hash_prefix=...)``), but the decision is the full-digest comparison, done BEFORE the state dict is
    deserialised (download, hash, then ``torch.load(..., weights_only=True)``).
  * The TORCH_HOME containment check uses ``Path.is_relative_to`` (``weight_pinning.check_torch_home``) instead of
    ``str(TORCH_HOME).startswith(str(WORK.resolve()))``, which accepted the sibling ``<work>-evil``.
  * torch / torchvision are imported inside ``main()``, so the pure logic (and this module) imports without them.
  * Nothing else changed: same two official URLs, same weights_hashes.json record, same exit codes.

Original docstring:
Download the ResNet-18 and ConvNeXt-Tiny ImageNet-1k weights from the official PyTorch URLs (torchvision's own
URLs) on pt10, verify each against the hash prefix torchvision embeds in the file name (torch.hub check_hash), and
record the full SHA-256.  No mirror, no other source: on any failure the script exits non-zero and prints the error.

Run with TORCH_HOME set to the work directory so the files land under $TORCH_HOME/hub/checkpoints.
"""
import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

from weight_pinning import (OFFICIAL_PREFIX, PINNED_SHA256, WeightHashMismatch, check_pin_table, check_torch_home,   # noqa: E402
                            embedded_prefix, sha256_file, verify_full_sha256)

WORK = Path(os.environ.get("PROBE_WORK", Path.home() / "astro-probe-20261127"))


def fetch_one(name: str, url: str, checkpoint_dir: Path, download, load_state_dict, pins=PINNED_SHA256) -> dict:
    """Download ``url`` into ``checkpoint_dir`` with ``download(url, dst)``, verify the FULL pinned digest, then load.

    ``download`` and ``load_state_dict`` are injected (torch.hub functions in ``main``; stubs in the tests).  The state dict
    is deserialised only after the digest matched.  Raises ``WeightHashMismatch`` (file kept for inspection) otherwise.
    """
    if not url.startswith(OFFICIAL_PREFIX):
        raise AssertionError(f"unexpected non-official URL {url}")
    fname = Path(url).name
    prefix = embedded_prefix(fname)
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = checkpoint_dir / fname
    t0 = time.time()
    if not path.exists():
        download(url, path)
    full = verify_full_sha256(path, pins)               # raises on a prefix-only match
    sd = load_state_dict(path)
    return {"url": url, "file": str(path), "file_name": fname, "embedded_hash_prefix": prefix, "sha256": full,
            "pinned_sha256": pins[fname], "full_digest_matches_pin": True, "prefix_matches": full.startswith(prefix),
            "bytes": path.stat().st_size, "n_tensors_in_state_dict": len(sd), "seconds_download_and_load": round(time.time() - t0, 2)}


def main() -> int:
    import torch
    import torchvision
    from torch.hub import download_url_to_file
    from torchvision.models import ConvNeXt_Tiny_Weights, ResNet18_Weights

    check_pin_table(PINNED_SHA256)
    torch_home = check_torch_home(os.environ["TORCH_HOME"], WORK)       # is_relative_to, not startswith
    out = WORK / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    weights = {"resnet18": ResNet18_Weights.IMAGENET1K_V1, "convnext_tiny": ConvNeXt_Tiny_Weights.IMAGENET1K_V1}
    rows = {}
    for name, w in weights.items():
        try:
            row = fetch_one(name, w.url, torch_home / "hub" / "checkpoints",
                            download=lambda url, dst: download_url_to_file(url, str(dst), hash_prefix=embedded_prefix(Path(url).name), progress=False),
                            load_state_dict=lambda p: torch.load(str(p), map_location="cpu", weights_only=True))
        except WeightHashMismatch as e:
            print("HASH MISMATCH", name, e)
            (out / "weights_hashes.json").write_text(json.dumps(rows, indent=2))
            return 2
        row["weights_enum"] = str(w)
        rows[name] = row
        print(name, row["file_name"], row["sha256"], "full_digest_ok=", row["full_digest_matches_pin"], row["bytes"], "bytes", flush=True)
    rows["_env"] = {"torch": torch.__version__, "torchvision": torchvision.__version__,
                    "fetched_at": time.strftime("%Y-%m-%d %H:%M:%S %z")}
    (out / "weights_hashes.json").write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

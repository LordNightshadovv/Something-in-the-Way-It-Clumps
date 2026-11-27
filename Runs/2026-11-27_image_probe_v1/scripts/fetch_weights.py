#!/usr/bin/env python3
"""Download the ResNet-18 and ConvNeXt-Tiny ImageNet-1k weights from the official PyTorch URLs (torchvision's own
URLs) on pt10, verify each against the hash prefix torchvision embeds in the file name (torch.hub check_hash), and
record the full SHA-256.  No mirror, no other source: on any failure the script exits non-zero and prints the error.

Run with TORCH_HOME set to the work directory so the files land under $TORCH_HOME/hub/checkpoints.
"""
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import torch
import torchvision
from torch.hub import load_state_dict_from_url
from torchvision.models import ConvNeXt_Tiny_Weights, ResNet18_Weights

WORK = Path(os.environ.get("PROBE_WORK", Path.home() / "astro-probe-20261127"))
TORCH_HOME = Path(os.environ["TORCH_HOME"]).resolve()
assert str(TORCH_HOME).startswith(str(WORK.resolve())), "TORCH_HOME must be inside the work directory"
OUT = WORK / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

WEIGHTS = {
    "resnet18": ResNet18_Weights.IMAGENET1K_V1,
    "convnext_tiny": ConvNeXt_Tiny_Weights.IMAGENET1K_V1,
}
OFFICIAL_PREFIX = "https://download.pytorch.org/models/"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    rows = {}
    for name, w in WEIGHTS.items():
        url = w.url
        assert url.startswith(OFFICIAL_PREFIX), f"unexpected non-official URL {url}"
        fname = Path(url).name
        prefix = re.search(r"-([a-f0-9]*)\.", fname).group(1)
        t0 = time.time()
        # check_hash=True makes torch.hub verify the sha256 prefix of the downloaded file against the file name
        sd = load_state_dict_from_url(url, model_dir=str(TORCH_HOME / "hub" / "checkpoints"), progress=False,
                                      check_hash=True, map_location="cpu", weights_only=True)
        dt = time.time() - t0
        path = TORCH_HOME / "hub" / "checkpoints" / fname
        full = sha256_file(path)
        ok = full.startswith(prefix)
        rows[name] = {"url": url, "file": str(path), "file_name": fname, "embedded_hash_prefix": prefix,
                      "sha256": full, "prefix_matches": ok, "bytes": path.stat().st_size,
                      "n_tensors_in_state_dict": len(sd), "seconds_download_and_load": round(dt, 2),
                      "weights_enum": str(w)}
        print(name, fname, full, "prefix_ok=", ok, path.stat().st_size, "bytes", f"{dt:.1f}s", flush=True)
        if not ok:
            print("HASH MISMATCH", name)
            (OUT / "weights_hashes.json").write_text(json.dumps(rows, indent=2))
            return 2
    rows["_env"] = {"torch": torch.__version__, "torchvision": torchvision.__version__,
                    "fetched_at": time.strftime("%Y-%m-%d %H:%M:%S %z")}
    (OUT / "weights_hashes.json").write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

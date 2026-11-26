"""Download the TabPFN v2 classifier/regressor checkpoints and verify them against the official hashes.

No Hugging Face account is used: the user token cache is bypassed (HF_HOME is redirected to a
scratch folder and implicit tokens are disabled), so a gated/private repo would fail with 401/403
instead of silently using someone else's credentials. HF_ENDPOINT is taken from the environment
(pt10 cannot reach huggingface.co directly; its owner configures https://hf-mirror.com in
~/.bashrc). Whatever the endpoint, the SHA-256 must equal the official Hugging Face LFS object id
recorded in common.CHECKPOINTS, otherwise the file is rejected.

    TABPFN_V2_CKPT_DIR=~/astro-tabpfn-20261126/checkpoints \
    HF_ENDPOINT=https://hf-mirror.com python Runs/2026-11-26_tabpfn_v2/scripts/fetch_checkpoints.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

os.environ.setdefault("HF_HOME", str(common.checkpoint_dir().parent / "hf_home_unused_no_token"))
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ.pop("HF_TOKEN", None)
os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)


def main() -> None:
    from huggingface_hub import hf_hub_download
    from tabpfn.model_loading import ModelSource

    # The explicit filenames must be exactly what tabpfn selects for ModelVersion.V2.
    assert ModelSource.get_classifier_v2().default_filename == common.CHECKPOINTS["classification"]["file"]
    assert ModelSource.get_regressor_v2().default_filename == common.CHECKPOINTS["regression"]["file"]

    target = common.checkpoint_dir()
    target.mkdir(parents=True, exist_ok=True)
    report = {"endpoint": os.environ.get("HF_ENDPOINT", "https://huggingface.co"), "files": {}}
    for task in ("classification", "regression"):
        spec = common.CHECKPOINTS[task]
        path = common.checkpoint_path(task)
        started = time.time()
        if not path.is_file():
            hf_hub_download(repo_id=spec["repo"], filename=spec["file"], local_dir=target)
        info = common.verify_checkpoint(task)  # raises on hash mismatch
        info.update({
            "repo": spec["repo"], "file": spec["file"],
            "official_sha256": spec["official_sha256"], "official_size": spec["official_size"],
            "size_matches_official": info["size"] == spec["official_size"],
            "seconds": round(time.time() - started, 1),
        })
        report["files"][spec["file"]] = info
        print(json.dumps(info))
    common.save_json(Path(os.environ.get("CHECKPOINT_REPORT", target / "checkpoint_report.json")), report)


if __name__ == "__main__":
    main()

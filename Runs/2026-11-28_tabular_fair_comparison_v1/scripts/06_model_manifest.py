#!/usr/bin/env python3
"""Stage 6 (Mac): rewrite `manifest.csv` (SHA-256 and size of every file) of a directory of saved models.

`02_fit_tabular.py` refreshes the manifest of its model directory at the end of every invocation; after the LightGBM models of pt10
have been copied back next to the forests and linear models of the Mac, run this once so that one manifest lists everything.
Also verifies that every `<stem>.json` sidecar names the same `label_version` and that the files it lists exist with the recorded
SHA-256 (exit status 1 otherwise).  Only reads and hashes; nothing is loaded or unpickled.

Run:  python -B scripts/06_model_manifest.py DIR [--label-version v3.2]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import tfc_common as C
import tfc_labels as LV
import tfc_modelio as MIO


def check_sidecars(models_dir: Path, version: str) -> list:
    problems = []
    for jp in sorted(models_dir.glob("*.json")):
        meta = json.loads(jp.read_text())
        if meta.get("label_version") != version:
            problems.append(f"{jp.name}: label_version {meta.get('label_version')!r}, expected {version!r}")
        for name, sha in meta.get("model_files_sha256", {}).items():
            f = models_dir / name
            if not f.exists():
                problems.append(f"{jp.name}: lists {name}, which is missing")
            elif C.sha256_file(f) != sha:
                problems.append(f"{jp.name}: {name} has a different SHA-256 than recorded")
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models_dir", type=Path)
    ap.add_argument("--label-version", choices=list(LV.LABEL_VERSIONS), default=LV.DEFAULT_LABEL_VERSION)
    a = ap.parse_args()
    problems = check_sidecars(a.models_dir, LV.set_active(a.label_version))
    path = MIO.write_manifest(a.models_dir)
    n = len(MIO.read_manifest(a.models_dir))
    total = sum(p.stat().st_size for p in a.models_dir.rglob("*") if p.is_file())
    print(f"wrote {path}: {n} files, {total / 1e6:.1f} MB; problems: {problems or 'none'}")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()

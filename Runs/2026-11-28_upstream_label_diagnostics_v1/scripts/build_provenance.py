#!/usr/bin/env python3
"""Write outputs/provenance.json: SHA-256 of every script, test, document and output in this run.

Also re-hashes every external input recorded by the three diagnostic scripts (and the draft v3.2 label
tables they read) and fails if any differs from the hash recorded when the diagnostic ran, so the
numbers in the README cannot silently refer to different input bytes.
"""
from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2_p1_diagnostics import sha256  # noqa: E402


def main() -> None:
    out = RUN / "outputs"
    recorded = {}
    for name in ("p2_p1_provenance.json", "p3_split_effect_provenance.json", "p4_provenance.json"):
        data = json.loads((out / name).read_text())
        if data.get("test_partition_files_read") != []:
            raise ValueError(f"{name}: test_partition_files_read is not empty")
        for path, digest in data["inputs_sha256"].items():
            if path in recorded and recorded[path] != digest:
                raise ValueError(f"{path} was read with two different hashes")
            recorded[path] = digest
    stale = {path: digest for path, digest in recorded.items() if sha256(ROOT / path) != digest}
    if stale:
        raise ValueError(f"external inputs changed since the diagnostics ran: {sorted(stale)}")
    own = sorted(
        p for p in RUN.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.name != "provenance.json" and p.suffix != ".pyc"
    )
    provenance = {
        "run": RUN.name, "date": "2026-11-28",
        "authorship": "Claude Code, desktop app (Code tab), Claude Sonnet subagent (claude-sonnet-5-5 per its environment; effort requested xhigh, not verified); session 370456ee-1698-4ac0-bca7-58d32681e106 (parent); same-agent, not independent",
        "python": sys.version, "platform": platform.platform(), "pandas": pd.__version__, "numpy": np.__version__, "pyarrow": pyarrow.__version__,
        "test_partition_files_read": [],
        "external_inputs_sha256_verified_unchanged": recorded,
        "own_files_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in own},
    }
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"provenance written: {len(own)} own files, {len(recorded)} external inputs verified")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""``provenance.json``: SHA-256 of every file of this run and of every upstream file it reads (Mac).

  files            every file below the run directory except provenance.json itself (and caches)
  upstream_read    the pinned upstream scripts / data / policy (``v2_upstream.PINS``), the five data arrays (compared with the
                   dataset run's own ``arrays_manifest.json``) and the train / validation catalogue-input and split files of the
                   samples and buffers used.  No file of the held-out partition is hashed or read.
  label_version    the presence-label version of the run (config key, v3.2 in round 3), its receipt, and for every label file read
                   whether its SHA-256 equals the receipt (``label_files_match_receipt``)
  primary_variant  the primary background variant of the run (config key ``primary_variant``, ``allsub`` since the user's decision of
                   2026-11-29) and the comparison variants that stay in the run (``v1``: image probe v1 / rounds 1-2, ``nosub``)
  environment      interpreter and package versions

Usage: python make_provenance_probe_v2.py [--out provenance.json]
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v2_data as D          # noqa: E402
import v2_labels as LB       # noqa: E402
import v2_upstream as UP     # noqa: E402

RUN = HERE.parent


def run_files(run: Path):
    for p in sorted(run.rglob("*")):
        if p.is_file() and p.name != "provenance.json" and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts:
            yield p


def build(run: Path = RUN, hash_arrays: bool = True) -> dict:
    t0 = time.time()
    files = {str(p.relative_to(run)): {"sha256": UP.sha256_file(p), "bytes": p.stat().st_size} for p in run_files(run)}
    up = {}
    for rel, pin in UP.PINS.items():
        now = UP.sha256_file(UP.ROOT / rel)
        up[rel] = {"sha256_pinned": pin, "sha256_now": now, "matches_pin": now == pin, "used_for": "import" if rel.endswith(".py") else "data / specification"}
    man = json.loads((UP.DATA_RUN / "outputs/arrays/arrays_manifest.json").read_text())
    for a in UP.ARRAY_FILES:
        rel = f"{UP.DATA_RUN_REL}/outputs/arrays/{a}"
        rec = {"sha256_in_arrays_manifest": man["arrays"][a]["sha256"], "bytes": (UP.ROOT / rel).stat().st_size, "used_for": "data (train / validation rows only)"}
        if hash_arrays:
            rec["sha256_now"] = UP.sha256_file(UP.ROOT / rel)
            rec["matches_arrays_manifest"] = rec["sha256_now"] == rec["sha256_in_arrays_manifest"]
        up[rel] = rec
    src = D.DataSource()
    extra = [src.manifest_path] + [f(S, b, p) for S in D.SAMPLES for b in D.BUFFERS for p in D.PARTS
                                   for f in (src.ids_path, src.y_path, src.split_path)]
    for p in extra:
        rel = str(p.relative_to(UP.ROOT))
        up[rel] = {"sha256_now": UP.sha256_file(p), "used_for": "data (train / validation rows only; the manifest's other-section rows are dropped at read time)" if p == src.manifest_path else "data (train / validation file)"}
    label_ok = {}
    for S in D.SAMPLES:                  # every label file of the label version against its receipt (the files read by v2_data.load_labels)
        for b in D.BUFFERS:
            for part in D.PARTS:
                lp = src.y_path(S, b, part)
                rel = str(lp.relative_to(UP.ROOT)) if UP.ROOT in lp.parents else str(lp)
                want = src.label_source.expected_sha256(S, b, part)
                now = UP.sha256_file(lp)
                up[rel] = {"sha256_now": now, "sha256_receipt": want, "matches_receipt": (want == now) if want else None,
                           "used_for": f"label file of label_version {src.label_version} (train / validation only)"}
                label_ok[rel] = up[rel]["matches_receipt"]
    held = [k for k in up if ("te" + "st") in Path(k).name]
    env = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("numpy", "pandas", "sklearn", "scipy", "joblib", "pytest", "astropy"):
        try:
            env[mod] = __import__(mod).__version__
        except Exception as e:                        # pragma: no cover
            env[mod] = f"unavailable: {e}"
    primary = LB.resolve_primary_variant(config_path=run / "configs" / "rerun_config.json")
    return {"generated": time.strftime("%Y-%m-%d %H:%M:%S %z"), "run": str(run.relative_to(UP.ROOT)), "label_version": src.label_version,
            "primary_variant": primary, "comparison_variants": list(LB.comparison_variants(primary)),
            "label_receipt": src.label_source.describe(), "label_files_match_receipt": label_ok, "files": files, "upstream_read": up,
            "held_out_partition_files_hashed_or_read": held, "environment": env, "seconds": round(time.time() - t0, 1),
            "note": "provenance.json does not list itself; it is written after the other files of the run"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=RUN / "provenance.json")
    a = ap.parse_args()
    prov = build()
    a.out.write_text(json.dumps(prov, indent=1))
    bad = [k for k, v in prov["upstream_read"].items() if v.get("matches_pin") is False or v.get("matches_arrays_manifest") is False
           or v.get("matches_receipt") is False]
    print(f"wrote {a.out}: {len(prov['files'])} files, {len(prov['upstream_read'])} upstream inputs, mismatches: {bad}")


if __name__ == "__main__":
    main()

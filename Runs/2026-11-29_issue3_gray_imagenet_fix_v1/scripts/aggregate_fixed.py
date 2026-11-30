#!/usr/bin/env python3
"""Aggregate the round-3 fits with the patched ResNet-18 refits swapped in (Mac, light).

Builds a merged fits directory (symlinks to the 1,080 frozen round-3 fit files, replaced by the refit files of ``--fix-fits`` where they
exist; the frozen directory is only read) and runs the ORIGINAL ``aggregate_v2.aggregate`` on it (same selection, bootstrap, seeds and
paired differences), writing to ``--out`` (never to the frozen run's outputs).  Prints the keys that were replaced.

Usage: python -I aggregate_fixed.py --fix-fits fits_clip10 --out outputs/aggregate_clip10 [--merged-dir DIR] [--tag _x]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
RUN = HERE.parent
ORIG_RUN = RUN.parent / "2026-11-28_image_probe_v2"
sys.path.insert(0, str(ORIG_RUN / "scripts"))


def merge(orig_fits: Path, fix_fits: list, merged: Path) -> list:
    if merged.exists():
        shutil.rmtree(merged)
    merged.mkdir(parents=True)
    for f in sorted(orig_fits.glob("*.json")) + sorted(orig_fits.glob("*.npz")):
        (merged / f.name).symlink_to(f.resolve())
    replaced = []
    for d in fix_fits:
        for f in sorted(Path(d).glob("*.json")):
            if f.name.startswith("_") or not f.with_suffix(".npz").exists():
                continue
            if not (merged / f.name).is_symlink():
                raise SystemExit(f"{f.name}: no such frozen fit to replace")
            for suf in (".json", ".npz"):
                (merged / (f.stem + suf)).unlink()
                shutil.copy2(f.with_suffix(suf), merged / (f.stem + suf))
            replaced.append(f.stem)
    return replaced


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--orig-fits", type=Path, default=ORIG_RUN / "outputs" / "fits")
    ap.add_argument("--fix-fits", type=Path, nargs="*", default=[])
    ap.add_argument("--export", type=Path, default=ORIG_RUN / "outputs" / "export_meta_v3_2")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--merged-dir", type=Path, required=True, help="scratch directory for the merged fits (rebuilt)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--block-deg", type=float, default=0.5)
    a = ap.parse_args()
    if a.out.resolve() == (ORIG_RUN / "outputs").resolve():
        raise SystemExit("refusing to write into the frozen run's outputs")
    import aggregate_v2 as AG          # noqa: E402
    import v2_labels as LB             # noqa: E402
    replaced = merge(a.orig_fits, a.fix_fits, a.merged_dir)
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    version = LB.resolve_label_version(explicit=None)
    primary = LB.resolve_primary_variant()
    summary = AG.aggregate(a.merged_dir, a.export, a.out, a.n_boot, a.block_deg, False, "", version, primary)
    (a.out / "replaced_fits.json").write_text(json.dumps({"n_replaced": len(replaced), "keys": replaced, "fix_fits": [str(p) for p in a.fix_fits]}, indent=1))
    print(f"replaced {len(replaced)} fits; aggregated in {time.time() - t0:.0f}s; label_version {version}; primary {primary}")


if __name__ == "__main__":
    main()

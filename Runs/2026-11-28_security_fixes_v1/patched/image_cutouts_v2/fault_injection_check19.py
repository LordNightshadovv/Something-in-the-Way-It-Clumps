#!/usr/bin/env python3
"""Fault injection for check #19 (S4): a header that lies about map-edge pixels in a self-consistent way.

Takes real train/validation cutouts that option B excludes only because of map-edge pixels (INCL_B False, reason ``map_edge``), writes
copies to a temporary directory, rewrites the copies' header cards so that they are internally consistent AND wrong
(NEDGE = 0, NINTER = NINVALID, INCL_B = True, SAMPLE = B, REASNB = included) and runs ``check_one`` of
  (1) the ORIGINAL run_checks_v2.py (check #19 trusts NEDGE), and
  (2) the PATCHED run_checks_v2.py (independent derivation).
Expected: the original passes ``inclusion_rederived`` for the lying copy, the patched copy fails it.  The real cutouts and the frozen
outputs are only read; the copies live in a temporary directory that is deleted at the end.  Train/validation clumps only.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

sys.dont_write_bytecode = True
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
ORIG_SCRIPTS = ROOT / "Runs" / "2026-11-27_image_cutouts_v2" / "scripts"
IMG_OUT = ROOT / "Runs" / "2026-11-27_image_cutouts_v2" / "outputs"
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(ORIG_SCRIPTS))

import pandas as pd
from astropy.io import fits


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", type=Path, default=HERE.parents[1] / "outputs" / "check19_cache",
                    help="valid_<tile>.npz source-validity caches (default: outputs/check19_cache of this run; see check19_cache.py)")
    ap.add_argument("--out-json", type=Path, default=HERE.parents[1] / "outputs" / "check19_fault_injection.json")
    ap.add_argument("--n", type=int, default=3)
    args = ap.parse_args(argv)
    if args.out_json.exists():
        raise SystemExit(f"refusing to overwrite {args.out_json}")
    man = pd.read_csv(IMG_OUT / "cutout_manifest.csv")
    pick = man[man.section.isin(["train", "validation"]) & man.section_support_pass & ~man.incl_B & man.incl_C
               & man.reason_B.str.contains("map_edge") & ~man.reason_B.str.contains("hole")].head(args.n)
    original = load("orig_run_checks_v2", ORIG_SCRIPTS / "run_checks_v2.py")
    patched = load("patched_run_checks_v2", HERE / "run_checks_v2.py")
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "outputs"
        (out / "cutouts").mkdir(parents=True)
        shutil.copy(IMG_OUT / "cutout_manifest.csv", out / "cutout_manifest.csv")
        for cid in pick.clump_id.astype(int):
            src = IMG_OUT / "cutouts" / f"clump_{cid:05d}.fits"
            dst = out / "cutouts" / src.name
            shutil.copy(src, dst)
            with fits.open(dst, mode="update", checksum=False) as hd:
                changed = {}
                for b in (70, 160, 250, 350, 500):
                    h = hd[f"B{b}"].header
                    if h["NEDGE"] > 0:
                        changed[b] = [int(h["NEDGE"]), int(h["NINTER"])]
                        h["NINTER"] = int(h["NEDGE"]) + int(h["NINTER"])
                        h["NEDGE"] = 0
                p = hd[0].header
                p["INCL_B"], p["SAMPLE"], p["REASNB"] = True, "B", "included"
            row = {"clump_id": cid, "cards_rewritten_band_edge_interior_before": changed}
            for label, mod in (("original", original), ("patched", patched)):
                mod._init(str(args.cache_dir), str(out))
                (_, res), = mod._check_chunk([cid])
                row[f"{label}_inclusion_rederived_passes"] = bool(res["ok"].get("inclusion_rederived"))
                row[f"{label}_message"] = res["why"].get("inclusion_rederived", "")
            results.append(row)
    out_doc = {"description": __doc__, "clumps": results,
               "original_passes_all_lying_copies": all(r["original_inclusion_rederived_passes"] for r in results),
               "patched_fails_all_lying_copies": all(not r["patched_inclusion_rederived_passes"] for r in results)}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out_doc, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out_doc.items() if k != "description"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

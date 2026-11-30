#!/usr/bin/env python3
"""Refit the ResNet-18 probe configurations of image probe v2 (round 3) with the patched standardisation (pt10 CPU, restartable).

Imports the ORIGINAL scripts of ``Runs/2026-11-28_image_probe_v2/scripts`` by path (``--orig-scripts``; on pt10 the SHA-256-verified copy
in ``~/astro-probe-20261128/scripts``), installs ``robust_std`` and runs the original ``fit_probe_v2.run_all``: same specs, same labels
(the export is verified against the v3.2 receipts), same penalty grid, same fit, same selection and scoring code; only the
standardisation differs.  The inputs (export, features) are read from ``--work`` (read-only); the fits go to ``--out-fits`` (a NEW
directory, never ``<work>/fits``).  No head is saved (the frozen ``Models/`` directory is not touched).  Train and validation only.

Usage (pt10):  python -I refit_resnet18.py --work ~/astro-probe-20261128 --orig-scripts ~/astro-probe-20261128/scripts \
                   --out-fits ~/astro-probe-20261128-issue3/fits_clip10 --tasks binary_class mean_class --jobs 4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, default=Path.home() / "astro-probe-20261128")
    ap.add_argument("--orig-scripts", type=Path, default=Path.home() / "astro-probe-20261128/scripts")
    ap.add_argument("--config", type=Path, default=None, help="default: <orig-scripts>/../configs/rerun_config.json")
    ap.add_argument("--out-fits", type=Path, required=True)
    ap.add_argument("--nets", nargs="+", default=["resnet18"])
    ap.add_argument("--tasks", nargs="+", default=["binary_class", "mean_class"])
    ap.add_argument("--only", nargs="*", default=None, help="restrict to configurations whose key contains one of these strings")
    ap.add_argument("--clip", type=float, default=10.0, help="z winsorising constant (0 = off)")
    ap.add_argument("--floor-rel", type=float, default=0.0, help="sd floor as a fraction of the median sd (0 = off)")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--max-iter", type=int, default=1000)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, str(a.orig_scripts))
    import fit_probe_v2 as FP          # noqa: E402  (the original; pulls in v2_lib, v2_labels, ...)
    import v2_lib as V                 # noqa: E402
    import v2_labels as LB             # noqa: E402
    import robust_std as RS            # noqa: E402

    cfg = V.load_config(a.config or (a.orig_scripts.parent / "configs" / "rerun_config.json"))
    version = LB.resolve_label_version(cfg, None)
    primary = LB.resolve_primary_variant(cfg)
    specs = [s for s in V.enumerate_specs(cfg) if s.family == "cnn" and s.net in a.nets and s.task in a.tasks]
    if a.only:
        specs = [s for s in specs if any(t in s.key() for t in a.only)]
    clip = a.clip if a.clip > 0 else None
    floor = a.floor_rel if a.floor_rel > 0 else None
    print(time.strftime("%H:%M:%S"), f"label_version {version}; {len(specs)} configurations; clip={clip} floor_rel={floor}; out {a.out_fits}", flush=True)
    if a.dry_run:
        for s in specs[:20]:
            print(s.key())
        return
    if a.out_fits.resolve() == (a.work / "fits").resolve():
        raise SystemExit("refusing to write into the work directory's own fits/ (the round-3 fits are frozen)")
    RS.install(V, clip=clip, floor_rel=floor)
    ws = FP.Workspace(a.work, version, primary)
    ws.fits = a.out_fits                                   # the only redirection: where the fits are written
    a.out_fits.mkdir(parents=True, exist_ok=True)
    (a.out_fits / "_patch.json").write_text(json.dumps({"clip": clip, "floor_rel": floor, "label_version": version, "n_specs": len(specs),
                                                         "orig_scripts": str(a.orig_scripts)}, indent=1))
    t0 = time.time()
    FP.run_all(ws, specs, a.jobs, a.max_iter, a.tol, saver=None)
    print(time.strftime("%H:%M:%S"), f"all done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

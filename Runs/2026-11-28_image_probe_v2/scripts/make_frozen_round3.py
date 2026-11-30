#!/usr/bin/env python3
"""``FROZEN_round3.json``: the freeze record of the round-3 image probe v2 (train and validation only; Mac).

Written on 2026-11-29 by the Claude Sonnet subagent that ran the round-3 training (README, "Round 3 training run").

It records, with SHA-256 and sizes, everything the round-3 numbers rest on: the code (scripts, tests, configuration; and whether the copies
that ran on pt10 equal them), the export manifest, the pinned ImageNet weight files, the feature manifest (the features themselves, 14.9 GB,
stay on pt10), the extraction summary and checks, every fit (``outputs/fits``), the saved heads (their ``manifest.csv``), every aggregation
output, the external-hook prediction files, the test logs and ``provenance.json``.  It states that the freeze happened BEFORE any test
scoring and that test scoring is not approved: no step of this run opened a held-out file.

Order of work: README / PLAN / Models README written -> Mac tests -> ``make_provenance_probe_v2.py`` -> THIS script.  Nothing in the run
directory may be edited afterwards without a dated entry (a changed hash below is a changed freeze).  The record cannot contain its own hash.

Usage: python make_frozen_round3.py [--out FROZEN_round3.json] [--pt10-code-hashes outputs/pt10_logs/logs/code_sha256_pt10.txt]
       python make_frozen_round3.py --verify [--out FROZEN_round3.json]     # recompute every hash of an existing record from the disk; exit 1 on any difference
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v2_labels as LB      # noqa: E402  (the one reader of the config keys label_version / primary_variant)

RUN = HERE.parent
ROOT = RUN.parents[1]
HEADS_REL = "Models/round3_post_antigravity/image_probe_v2/2026-11-28_image_probe_v2__label_v3_2"
V1_WEIGHTS = ROOT / "Runs/2026-11-27_image_probe_v1/outputs/weights_hashes.json"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def rec(p: Path) -> dict:
    return {"sha256": sha(p), "bytes": p.stat().st_size}


def listing(files) -> dict:
    return {str(p.relative_to(RUN)): rec(p) for p in sorted(files) if p.is_file()}


def dir_digest(d: Path, pattern: str = "*") -> dict:
    """Count, bytes and the SHA-256 of the sorted '<sha256>  <relative path>' lines of every file (the lines are written next to the record)."""
    files = sorted(p for p in d.glob(pattern) if p.is_file())
    lines = [f"{sha(p)}  {p.relative_to(d).as_posix()}" for p in files]
    return {"n_files": len(files), "bytes": int(sum(p.stat().st_size for p in files)),
            "sha256_of_sorted_sha256sum_listing": hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest(), "_lines": lines}


def verify(path: Path) -> int:
    """Every ``{"sha256": ..., "bytes": ...}`` record of the freeze record and every digest of a directory listing is recomputed from the disk."""
    doc = json.loads(path.read_text())
    bad, n = [], 0
    for sect in ("aggregate_outputs", "external_hook", "pt10_logs", "documents"):
        for rel, r in doc[sect].items():
            n += 1
            p = RUN / rel
            if not p.is_file() or sha(p) != r["sha256"] or p.stat().st_size != r["bytes"]:
                bad.append(rel)
    for rel, h in doc["code_on_mac"].items():
        n += 1
        if sha(RUN / rel) != h:
            bad.append(rel)
    single = [("tests", "mac", RUN / "outputs/tests.log"), ("tests", "pt10_tests_gpu", RUN / "outputs/pt10_logs/tests_gpu.log"),
              ("export", "mac_sha256_list", RUN / "outputs/export_meta_v3_2/export_sha256_mac.txt"),
              ("export", "pt10_sha256_list", RUN / "outputs/export_meta_v3_2/export_sha256_pt10.txt"),
              ("features", "manifest", RUN / "outputs/pt10_logs/features_manifest_v2.csv"),
              ("features", "extraction_summary", RUN / "outputs/pt10_logs/extraction_summary_v2.json"),
              ("features", "extraction_checks", RUN / "outputs/pt10_logs/extraction_checks_v2.json"),
              ("saved_heads", "manifest", ROOT / HEADS_REL / "manifest.csv"), ("saved_heads", "saving_json", ROOT / HEADS_REL / "saving.json")]
    for sect, key, p in single:
        n += 1
        if sha(p) != doc[sect][key]["sha256"]:
            bad.append(str(p))
    for sect, d in (("fits", RUN / "outputs/fits"), ("saved_heads", ROOT / HEADS_REL)):
        dd = dir_digest(d)
        n += 1
        if dd["sha256_of_sorted_sha256sum_listing"] != doc[sect]["sha256_of_sorted_sha256sum_listing"] or dd["n_files"] != doc[sect]["n_files"]:
            bad.append(f"{sect} directory digest")
    n += 1
    if sha(ROOT / "Models/round3_post_antigravity/image_probe_v2/README.md") != doc["models_readme"]["sha256"]:
        bad.append("Models README")
    print(f"verified {n} hashes of {path.name}; differences: {bad or 'none'}")
    return 1 if bad else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=RUN / "FROZEN_round3.json")
    ap.add_argument("--pt10-code-hashes", type=Path, default=RUN / "outputs/pt10_logs/logs/code_sha256_pt10.txt")
    ap.add_argument("--verify", action="store_true", help="recompute every hash of the existing record from the disk")
    a = ap.parse_args()
    if a.verify:
        sys.exit(verify(a.out))
    label_version = LB.resolve_label_version()
    primary_variant = LB.resolve_primary_variant()
    out = RUN / "outputs"
    pt10_hashes = {}
    for line in a.pt10_code_hashes.read_text().splitlines():
        h, _, name = line.partition("  ")
        if h and name:
            pt10_hashes[name.strip()] = h
    mac_code = {str(p.relative_to(RUN)): sha(p) for p in sorted(list((RUN / "scripts").glob("*.py")) + list((RUN / "tests_gpu").glob("*.py")) + [RUN / "configs/rerun_config.json"])}
    code_diff = {k: {"mac": mac_code[k], "pt10": pt10_hashes[k]} for k in pt10_hashes if k in mac_code and mac_code[k] != pt10_hashes[k]}
    fits = dir_digest(out / "fits")
    fits_lines = fits.pop("_lines")
    (out / "fits_sha256.txt").write_text("\n".join(fits_lines) + "\n")
    heads_dir = ROOT / HEADS_REL
    heads = dir_digest(heads_dir)
    heads_lines = heads.pop("_lines")
    weights = json.loads(V1_WEIGHTS.read_text())
    agg = [out / n for n in ("results_validation_v2.csv", "paired_differences_v2.csv", "side_by_side_norm.csv", "grid_results_v2.csv", "edge_flags_v2.csv",
                             "results_tables_v2.md", "aggregate_summary_v2.json", "results_validation_v2_v1grid.csv", "aggregate_summary_v2_v1grid.json",
                             "reproduction_check_vs_v1_v1grid.json", "field_recognition_gate.json", "field_recognition_gate.md",
                             "normalization_constants_v2.json")]
    agg += sorted(out.glob("val_predictions_v2_*.csv"))
    ext = sorted((out / "external_hook").glob("*"))
    pt10 = sorted(p for p in (out / "pt10_logs").rglob("*") if p.is_file())
    doc = {
        "frozen_at_local": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "frozen_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "date": "2026-11-29",
        "statement": "FROZEN BEFORE ANY TEST SCORING.  Test scoring is NOT approved: no step of this run opened, copied, loaded or scored a held-out file, "
                     "and none may do so before a separate dated freeze and the user's explicit authorisation.  Train and validation only.",
        "test_partition_opened": False,
        "run": "Runs/2026-11-28_image_probe_v2", "round": 3,
        "label_version": label_version, "primary_variant": primary_variant, "variants": ["allsub (primary)", "v1", "nosub"],
        "n_configurations": 540, "n_extraction_jobs": 44,
        "authorship": "Training run (extraction, fits, aggregation, packaging) executed on 2026-11-29 by a Claude Sonnet subagent (claude-sonnet-5-5 as stated in "
                      "its environment; effort requested xhigh, not verified), supervised by the Claude Code primary assistant (claude-opus-5-5), session "
                      "0e292da3-fc25-47b4-8541-9c6bec4d61b9; the user approved training (train and validation only) on 2026-11-29.  Same-agent implementation and run: "
                      "NOT an independent check.",
        "code_on_mac": mac_code,
        "code_on_pt10": {"hash_list": str(a.pt10_code_hashes.relative_to(RUN)), "n_files": len(pt10_hashes), "files_differing_from_mac": code_diff,
                         "note": "scripts / configs / tests_gpu rsynced to ~/astro-probe-20261128 before the run; the check scripts added later (check_extraction_v2.py, verify_heads_v2.py) were copied the same way"},
        "tests": {"mac": rec(out / "tests.log"), "pt10_tests_gpu": rec(out / "pt10_logs/tests_gpu.log")},
        "export": {"manifest_sha256": sha(out / "export_meta_v3_2/export_manifest.json"), "mac_sha256_list": rec(out / "export_meta_v3_2/export_sha256_mac.txt"),
                   "pt10_sha256_list": rec(out / "export_meta_v3_2/export_sha256_pt10.txt"), "pt10_reverified_2026_11_29": rec(out / "pt10_logs/logs/export_verify_20261129.log"),
                   "location": "pt10:~/astro-probe-20261128/export (8,570,256,070 bytes, 36 files); Mac scratch directory of the 2026-11-29 session"},
        "backbone_weights": {k: {"sha256": v["sha256"], "bytes": v["bytes"], "url": v["url"]} for k, v in weights.items() if not k.startswith("_")},
        "features": {"location": "pt10:~/astro-probe-20261128/features (NOT copied to the Mac or to git)",
                     "manifest": rec(out / "pt10_logs/features_manifest_v2.csv"), "extraction_summary": rec(out / "pt10_logs/extraction_summary_v2.json"),
                     "extraction_checks": rec(out / "pt10_logs/extraction_checks_v2.json"), "extract_log": rec(out / "pt10_logs/logs/extract_20261129.log"), "fit_log": rec(out / "pt10_logs/logs/fit_20261129.log")},
        "fits": {"directory": "Runs/2026-11-28_image_probe_v2/outputs/fits", "listing_file": "outputs/fits_sha256.txt", **fits},
        "saved_heads": {"directory": HEADS_REL, "manifest": rec(heads_dir / "manifest.csv"), "saving_json": rec(heads_dir / "saving.json"), **heads,
                        "heads_verification": rec(out / "pt10_logs/heads_verification_v2.json")},
        "aggregate_outputs": listing(agg),
        "external_hook": listing(ext),
        "pt10_logs": listing(pt10),
        "documents": listing([RUN / "README.md", out / "PLAN.md", RUN / "provenance.json", RUN / "USER_INSPECTION.md"]),
        "models_readme": rec(ROOT / "Models/round3_post_antigravity/image_probe_v2/README.md"),
    }
    a.out.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {a.out}: sha256 {sha(a.out)}; {len(mac_code)} code files, {fits['n_files']} fit files, {heads['n_files']} head files")
    if code_diff:
        print("WARNING: pt10 code differs from the Mac copies:", sorted(code_diff))


if __name__ == "__main__":
    main()

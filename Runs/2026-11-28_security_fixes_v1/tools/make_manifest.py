#!/usr/bin/env python3
"""Write ``provenance.json`` and ``MANIFEST.sha256`` of this run, or verify them against the disk (Mac, light, stdlib only).

``provenance.json``  SHA-256 of every file of this run (except the two manifests themselves), the re-hashed ORIGINAL scripts that
                     the patched copies replace, the files this run created or changed under ``Runs/2026-11-21_cell_D_neural/``,
                     the source-validity cache behind the check #19 evidence (SHA-256 and size of every ``valid_*.npz`` copied into
                     ``outputs/check19_cache/``, from its ``CACHE_MANIFEST.json``), and the environment.
``MANIFEST.sha256``  the same hashes of run files and outside files in ``sha256sum`` form (paths relative to the project root).

Usage (project root = the directory that contains ``Runs/``)::

    python3 -B Runs/2026-11-28_security_fixes_v1/tools/make_manifest.py            # write both files
    python3 -B Runs/2026-11-28_security_fixes_v1/tools/make_manifest.py --verify   # re-hash everything listed; exit 1 on any difference
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
RUN_REL = "Runs/2026-11-28_security_fixes_v1"
CELL = ROOT / "Runs/2026-11-21_cell_D_neural"
CELL_FILES = ("README.md", "FROZEN.json", "evaluate.py", "extended_validation_metrics.py", "metrics_extended_validation.csv")
ORIGINALS = (   # the unmodified frozen scripts the patched copies replace (re-hashed each time)
    "Runs/2026-11-27_catalogue_rerun_shared_v1/scripts/02b_presence_gpu_repeats.py", "Runs/2026-11-27_catalogue_rerun_shared_v1/scripts/04_reproduction_check.py",
    "Runs/2026-11-27_catalogue_rerun_shared_v1/scripts/08_provenance.py", "Runs/2026-11-25_image_cutout_option_b_v1/scripts/rule_b_all.py",
    "Runs/2026-11-27_image_probe_v1/scripts/fetch_weights.py", "Runs/2026-11-27_image_probe_v1/scripts/capture_environment.py",
    "Runs/2026-11-26_tabpfn_v2/scripts/common.py", "Runs/2026-11-27_image_cutouts_v2/scripts/run_checks_v2.py",
    "Runs/2026-11-27_image_cutouts_v2/scripts/catalogue_assembly.py")
SELF_LISTED = ("MANIFEST.sha256", "provenance.json")
K_FILES = "files_created_in_this_run_dir_sha256 (all files except MANIFEST.sha256 and provenance.json)"
K_OUTSIDE = "files_created_or_changed_outside_this_run_dir_sha256"
K_ORIG = "original_scripts_unmodified_sha256 (re-hashed at manifest time; each equals the hash printed in README.md)"
REVISIONS = [
    {"date": "2026-11-28", "by": "Claude Sonnet subagent (initial version)", "what": "initial run, 71 tests"},
    {"date": "2026-11-28", "by": "second Claude Sonnet subagent (fix pass)",
     "what": "strict p > 0.5 accuracy in the patched 04; single read for hash and unpickling in safe_npz (TOCTOU); check #19 source-validity cache "
             "copied into outputs/check19_cache with SHA-256 and size of every file recorded here; tools/make_manifest.py added; README and "
             "tests.log updated"}]


def sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def run_files() -> dict:
    """{path relative to the project root: sha256} of every file below the run directory (bytecode and OS litter excluded)."""
    out = {}
    for p in sorted(RUN.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts and p.name != ".DS_Store":
            out[f"{RUN_REL}/{p.relative_to(RUN)}"] = sha(p)
    return out


def build() -> tuple:
    files = {k: v for k, v in run_files().items() if k[len(RUN_REL) + 1:] not in SELF_LISTED}
    fz = json.loads((CELL / "FROZEN.json").read_text())
    outside = {f"Runs/2026-11-21_cell_D_neural/{n}": sha(CELL / n) for n in CELL_FILES}
    cache = json.loads((RUN / "outputs/check19_cache/CACHE_MANIFEST.json").read_text())
    prov = {"written": time.strftime("%Y-%m-%d %H:%M:%S %z"), "run": RUN_REL,
            "session": "370456ee-1698-4ac0-bca7-58d32681e106 (parent; from the scratchpad path)",
            "authoring": "Claude Code, Claude Sonnet subagent (claude-sonnet-5-5 per subagent environment); see README.md",
            "revisions": REVISIONS,
            K_ORIG: {rel: sha(ROOT / rel) for rel in ORIGINALS},
            "cell_D_neural_original_evaluate_py_sha256": fz["post_change"]["evaluate.py"]["original_sha256"],
            K_FILES: files, K_OUTSIDE: outside,
            "check19_source_validity_cache": {
                "what": cache["what"], "directory_in_this_run": f"{RUN_REL}/outputs/check19_cache",
                "source_directory_at_time_of_use": cache["source_directory_at_time_of_use"], "note": cache["note"],
                "n_files": cache["n_files"], "total_bytes": cache["total_bytes"],
                "n_opened_by_run_check19_trainval": cache["n_opened_by_run_check19_trainval"],
                "ext8_files_in_source_not_copied_and_not_read_by_this_run": cache["ext8_files_in_source_not_copied_and_not_read_by_this_run"],
                "files": {k: {"sha256": v["sha256"], "bytes": v["bytes"], "opened_by_run_check19_trainval": v["opened_by_run_check19_trainval"]}
                          for k, v in cache["files"].items()}},
            "environment": {"python": sys.version, "platform": platform.platform()},
            "not_in_this_file": "its own hash; MANIFEST.sha256 hash"}
    manifest = "\n".join(f"{d}  {p}" for p, d in {**files, **outside}.items()) + "\n"
    return prov, manifest


def verify() -> int:
    prov = json.loads((RUN / "provenance.json").read_text())
    bad, n = [], 0
    for section in (K_FILES, K_OUTSIDE, K_ORIG):
        for rel, digest in prov[section].items():
            n += 1
            p = ROOT / rel
            if not p.is_file() or sha(p) != digest:
                bad.append((section.split(" ")[0], rel))
    for rel, rec in prov["check19_source_validity_cache"]["files"].items():
        n += 1
        p = RUN / "outputs/check19_cache" / rel
        if not p.is_file() or sha(p) != rec["sha256"] or p.stat().st_size != rec["bytes"]:
            bad.append(("check19_cache", rel))
    for line in (RUN / "MANIFEST.sha256").read_text().splitlines():
        n += 1
        digest, rel = line.split("  ", 1)
        p = ROOT / rel
        if not p.is_file() or sha(p) != digest:
            bad.append(("MANIFEST.sha256", rel))
    on_disk = set(run_files()) - {f"{RUN_REL}/{name}" for name in SELF_LISTED}
    unlisted = sorted(on_disk - set(prov[K_FILES]))
    extra = sorted(set(prov[K_FILES]) - on_disk)
    print(f"checked {n} hash entries; mismatching or missing: {len(bad)}; files on disk not listed: {len(unlisted)}; listed but absent: {len(extra)}")
    for b in bad[:20] + [("unlisted", u) for u in unlisted[:20]] + [("absent", e) for e in extra[:20]]:
        print("  ", *b)
    return 0 if not (bad or unlisted or extra) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    if a.verify:
        return verify()
    prov, manifest = build()
    (RUN / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    (RUN / "MANIFEST.sha256").write_text(manifest)
    print(f"wrote provenance.json and MANIFEST.sha256: {len(prov[K_FILES])} run files, {len(prov[K_OUTSIDE])} outside files, "
          f"{prov['check19_source_validity_cache']['n_files']} cache files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

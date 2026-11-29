#!/usr/bin/env python3
"""Stage 3 of the round-2 save-run (Mac, light): assemble the save-run's manifests, check every saved file against its recorded SHA-256,
and (only with --write-frozen) write Models/round2_shared_clumps_2026-11-27/FROZEN.json, which `Models/tools/build_registry.py
--round2-saved` reads to register the models as storage git / release-2026-11-29 and status validation_only.

Default is a DRY RUN: nothing is written to Models/.  The registry itself is never touched by this script.

What it checks
  * both manifests exist, report no failed check (a 'reported' status, e.g. the presence LightGBM on CUDA, is not a failure; 'MISMATCH' is);
  * every file named by a manifest is present under the models root with the recorded SHA-256 and size, and there is no unexpected file;
  * the counts are the expected ones (18 catalogue models, 48 + 18 + 24 probe models, and the 18 `refit_probe_own` aliases = 126 registry rows);
  * the save-run recorded test_partition_opened = false and only the partitions train and validation;
  * every .npz opens with allow_pickle=False.

Outputs: <run>/outputs/SAVE_MANIFEST.json (always), FROZEN.json in the models root (--write-frozen), the .gitignore lines the files above
5 MiB need (printed; add them before running build_registry.py: it refuses a big file that is not git-ignored).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np

import r2s_common as C

BIG_BYTES = 5 * 1024 * 1024
EXPECTED = {"catalogue": 18, "probe_v1": 48, "catrerun_refit_shared": 18, "catrerun_combo": 24, "catrerun_refit_probe_own_alias": 18}
GROUP_DIR = {"v1": "v1_selected", "shared": "catrerun_refit_shared", "combo": "catrerun_combos"}


def file_rec(path: Path, base: Path, role: str) -> dict:
    return {"role": role, "sha256": C.sha256_file(path), "bytes": path.stat().st_size, "rel": path.relative_to(base).as_posix()}


def build_entries(cat_manifest: dict, probe_manifest: dict, repo_root: Path, models_root: Path) -> tuple[dict, list]:
    """Returns ({registry model_id: entry}, [problems])."""
    problems, entries = [], {}
    cat_dir, probe_dir = models_root / "catalogue", models_root / "image_probe_v1"

    for mid, m in cat_manifest["models"].items():
        stem = m["stem"]
        files = {}
        for role, key in (("model_joblib", "joblib"), ("model_lightgbm_text", "lightgbm_text")):
            if key in m["files"]:
                f = cat_dir / m["files"][key]["name"]
                if not f.is_file():
                    problems.append(f"missing {f}")
                    continue
                rec = file_rec(f, repo_root, role)
                if rec["sha256"] != m["files"][key]["sha256"]:
                    problems.append(f"{f.name}: SHA-256 differs from the catalogue manifest")
                files[rec.pop("rel")] = rec
        side = cat_dir / f"{stem}.json"
        if not side.is_file():
            problems.append(f"missing {side}")
            continue
        sd = json.loads(side.read_text())
        rec = file_rec(side, repo_root, "sidecar_json")
        files[rec.pop("rel")] = rec
        main_rel = (cat_dir / m["files"]["joblib"]["name"]).relative_to(repo_root).as_posix()
        v = sd["verification_vs_round2"]
        note = (f"Files: {m['files']['joblib']['name']}" + (f", native LightGBM text {m['files']['lightgbm_text']['name']}" if "lightgbm_text" in m["files"] else "")
                + f", sidecar {stem}.json. Validation predictions vs the saved round-2 predictions: {v['status']}, max abs diff {v.get('max_abs_diff', float('nan')):.3g} "
                  f"(policy {v.get('policy')}).")
        if sd["family"] == "lightgbm" and sd["task"] == "presence":
            sp = v.get("round2_spread", {})
            note += (" The CUDA build is not bit-reproducible (identical round-2 fits differed by up to 0.12), so this model is one more draw from "
                     "round 2's spread, not round 2's first fit" + (f" (refit validation log loss {sp['refit_log_loss']:.4f}; round-2 repeats "
                                                                      f"{sp['round2_repeats_log_loss']['mean']:.4f} +- {sp['round2_repeats_log_loss']['sd']:.4f})." if sp else "."))
        entries[mid] = {"kind": "catalogue", "models_path": main_rel, "files": files, "alias_of": None,
                        "verification": {"status": v["status"], "policy": v.get("policy"), "max_abs_diff": v.get("max_abs_diff")},
                        "registry_note": note}

    for stem, m in probe_manifest["models"].items():
        group = m["group"]
        d = probe_dir / GROUP_DIR[group]
        npz, js = d / m["file"]["name"], d / f"{stem}.json"
        if not npz.is_file() or not js.is_file():
            problems.append(f"missing probe files for {stem}")
            continue
        r_npz, r_js = file_rec(npz, repo_root, "model_npz"), file_rec(js, repo_root, "sidecar_json")
        if r_npz["sha256"] != m["file"]["sha256"]:
            problems.append(f"{npz.name}: SHA-256 differs from the probe manifest")
        try:
            with np.load(npz, allow_pickle=False) as z:
                if not {"coef", "intercept", "mu", "sd"} <= set(z.files):
                    problems.append(f"{npz.name}: keys {z.files}")
        except Exception as e:                                    # pragma: no cover
            problems.append(f"{npz.name} does not open with allow_pickle=False: {e!r}")
        sd = json.loads(js.read_text())
        v = sd["verification_vs_round2"]
        files = {r_npz.pop("rel"): r_npz, r_js.pop("rel"): r_js}
        main_rel = (d / m["file"]["name"]).relative_to(repo_root).as_posix()
        note = (f"npz {npz.name} (keys coef, intercept, mu, sd, penalty, sk_param, n_train, ...); penalty {sd['penalty']:g}, n_train {sd['n_train']}, "
                f"{sd['n_features']} features; max abs diff vs the saved round-2 validation prediction {v['max_abs_diff']:.3g} ({v['status']}).")
        verif = {"status": v["status"], "policy": v.get("policy"), "max_abs_diff": v["max_abs_diff"]}
        if group == "v1":
            entries[f"r2_probe_v1_{stem}"] = {"kind": "probe_v1", "models_path": main_rel, "files": files, "alias_of": None,
                                              "verification": verif, "registry_note": note}
            for alias in m.get("also_registered_as", []):
                entries[f"r2_catrerun_{alias}"] = {
                    "kind": "catrerun_refit_probe_own_alias", "models_path": main_rel, "files": files, "alias_of": f"r2_probe_v1_{stem}",
                    "verification": verif,
                    "registry_note": (f"This catalogue re-run pipeline check (the probe's own training clumps, selected penalty) is the same fit as "
                                      f"r2_probe_v1_{stem}; the file is shared. " + note)}
        else:
            kind = "catrerun_refit_shared" if group == "shared" else "catrerun_combo"
            entries[f"r2_catrerun_{stem}"] = {"kind": kind, "models_path": main_rel, "files": files, "alias_of": None,
                                              "verification": verif, "registry_note": note}
    return entries, problems


def status_problems(entries: dict, allow_partial: bool) -> list:
    """Every model must have been compared with its saved round-2 prediction ('ok', or 'reported' for the non-reproducible CUDA presence
    LightGBM and for a different scikit-learn stack); a missing reference ('no_reference': the run had no --ref-preds) or a MISMATCH blocks the freeze."""
    out = []
    for mid, e in entries.items():
        st = e["verification"]["status"]
        if st == "MISMATCH" or (st == "no_reference" and not allow_partial) or st not in ("ok", "reported", "no_reference"):
            out.append(f"{mid}: verification status {st!r}")
    return out


def gitignore_lines(entries: dict) -> list:
    out = set()
    for e in entries.values():
        for rel, rec in e["files"].items():
            if rec["bytes"] > BIG_BYTES:
                out.add("/" + rel)
    return sorted(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-root", default=str(C.ROOT), help="repository root (default: this checkout); paths in FROZEN.json are relative to it")
    ap.add_argument("--catalogue-manifest", default=str(C.RUN / "outputs" / "catalogue_manifest.json"))
    ap.add_argument("--probe-manifest", default=str(C.RUN / "outputs" / "probe_manifest.json"))
    ap.add_argument("--save-manifest", default=str(C.RUN / "outputs" / "SAVE_MANIFEST.json"))
    ap.add_argument("--write-frozen", action="store_true", help="write FROZEN.json into the models root (the freeze; default: dry run)")
    ap.add_argument("--overwrite", action="store_true", help="allow replacing an existing FROZEN.json (a deliberate redo only)")
    ap.add_argument("--allow-partial", action="store_true",
                    help="SMOKE / TEST ONLY: accept fewer models than the 126 registry rows; FROZEN.json then carries partial = true")
    a = ap.parse_args(argv)

    repo = Path(a.repo_root).resolve()
    models_root = repo / C.ROUND2_MODELS_REL
    cat = json.loads(Path(a.catalogue_manifest).read_text())
    prb = json.loads(Path(a.probe_manifest).read_text())
    problems = []
    for name, m in (("catalogue", cat), ("probe", prb)):
        if m.get("any_check_failed"):
            problems.append(f"the {name} manifest reports failed checks")
        if m.get("test_partition_opened") is not False or sorted(m.get("partitions_used", [])) != ["train", "validation"]:
            problems.append(f"the {name} manifest does not record train/validation only")
        if m.get("labels_version") != "v3.1":
            problems.append(f"the {name} manifest labels_version is {m.get('labels_version')!r}, expected 'v3.1'")
    entries, p2 = build_entries(cat, prb, repo, models_root)
    problems += p2
    problems += status_problems(entries, a.allow_partial)
    kinds = {}
    for e in entries.values():
        kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
    if kinds != EXPECTED and not a.allow_partial:
        problems.append(f"counts {kinds} differ from the expected {EXPECTED} (a partial run cannot be frozen)")
    # no unexpected files under the models root
    known = {rel for e in entries.values() for rel in e["files"]}
    for sub in ("catalogue", "image_probe_v1"):
        for f in sorted((models_root / sub).rglob("*")):
            if f.is_file() and f.name not in ("README.md", ".DS_Store") and f.relative_to(repo).as_posix() not in known:
                problems.append(f"unexpected file under the models root: {f.relative_to(repo)}")
    statuses = {}
    for e in entries.values():
        statuses[e["verification"]["status"]] = statuses.get(e["verification"]["status"], 0) + 1
    summary = {"n_registry_rows": len(entries), "kinds": kinds, "verification_statuses": statuses, "problems": problems,
               "max_abs_diff_by_kind": {k: max((e["verification"]["max_abs_diff"] or 0.0) for e in entries.values() if e["kind"] == k)
                                        for k in kinds},
               "gitignore_lines_needed": gitignore_lines(entries)}
    print(json.dumps(summary, indent=1))
    ok = not problems
    out = {"run": C.RUN_NAME, "created": time.strftime("%Y-%m-%d %H:%M:%S %z"), "ok": ok, **summary,
           "manifests": {"catalogue": Path(a.catalogue_manifest).name, "probe": Path(a.probe_manifest).name}}
    C.write_json(a.save_manifest, out)
    if not ok:
        print("NOT FROZEN: fix the problems above", file=sys.stderr)
        return 1
    frozen = {"round": 2, "name": "round2_shared_clumps_2026-11-27", "created": time.strftime("%Y-%m-%d %H:%M:%S %z"),
              "labels_version": "v3.1", "test_partition_opened": False, "partitions_used": ["train", "validation"],
              "partial": bool(a.allow_partial and kinds != EXPECTED), "save_run": "Runs/2026-11-29_round2_save_v1", "protocol": "Models/ROUNDS.md section 5 (save, then freeze)",
              "statement": ("These are refits with the frozen round-2 settings (no tuning, no label change), saved before any held-out partition was copied "
                            "to a scoring machine.  The presence LightGBM models were trained on a CUDA build that is not bit-reproducible: they are "
                            "one more draw from round 2's spread, not round 2's first fits.  Hashes below are the freeze: a later change to any file is a bug."),
              "environments": {"catalogue": cat["environment"], "probe": prb["environment"]},
              "code_sha256": {**{k: v for k, v in cat["code_sha256"].items()}, **{k: v for k, v in prb["code_sha256"].items()}},
              "inputs_sha256": {**cat.get("inputs_sha256", {}), **prb.get("inputs_sha256", {}), **prb.get("feature_files_sha256", {})},
              "n_models": len(entries), "kinds": kinds, "verification_statuses": statuses, "models": entries}
    target = models_root / "FROZEN.json"
    if not a.write_frozen:
        print(f"DRY RUN: would write {target} ({len(entries)} models). Add --write-frozen to freeze.")
        print("Add to .gitignore before build_registry.py:\n" + "\n".join(summary["gitignore_lines_needed"]))
        return 0
    if target.exists() and not a.overwrite:
        print(f"{target} exists; refusing to overwrite (use --overwrite for a deliberate redo)", file=sys.stderr)
        return 1
    C.write_json(target, frozen)
    print(f"wrote {target}")
    print("Next: add these lines to .gitignore (files above 5 MiB), then")
    print("  python3 Models/tools/build_registry.py --round2-saved        # verify + rewrite registry.csv")
    print("\n".join(summary["gitignore_lines_needed"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())

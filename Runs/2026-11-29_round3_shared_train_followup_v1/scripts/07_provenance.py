#!/usr/bin/env python3
"""Write ``provenance.json`` of the shared-train follow-up: SHA-256 of the code, inputs and outputs, the environments, the time of the refit.

Reads only files of this run, the frozen runs' scripts / prediction files (hashes), the membership and the export meta (train / validation index and
label files).  No held-out file exists in any of these lists (``held_out_partition_files_hashed_or_read`` is empty).  Refuses to overwrite.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import st_lib as S

RUN = S.RUN
REPO = S.REPO


def rel(p: Path) -> str:
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)


def listing_digest(files) -> dict:
    lines = [f"{S.sha256_file(p)}  {rel(p)}" for p in sorted(files)]
    return {"n_files": len(lines), "sha256_of_sorted_sha256sum_listing": hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest()}


def main() -> None:
    out = RUN / "provenance.json"
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    import numpy
    import pandas
    import sklearn
    receipt = json.loads((RUN / "outputs/cohort/cohort_receipt.json").read_text())
    heads = sorted(p for p in (REPO / "Models/round3_post_antigravity/image_probe_v2_shared_train").glob("*") if p.is_dir())[-1]
    prov = {
        "run": rel(RUN), "date": "2026-11-29", "label_version": S.LABEL_VERSION, "primary_variant": S.PRIMARY_VARIANT,
        "authorship": "Claude Sonnet subagent (claude-sonnet-5-5 as stated in its environment; effort requested xhigh, not verified), supervised by the Claude Code "
                      "primary assistant (claude-opus-5-5), session 0e292da3-fc25-47b4-8541-9c6bec4d61b9; user decisions: refit the primary image probes on "
                      "shared-train within 30 minutes; bootstrap now, user reviews later",
        "scope": "train and validation only; validation numbers; test scoring not approved and not done",
        "held_out_partition_files_hashed_or_read": [],
        "refit": {k: receipt[k] for k in ("fit", "wall_seconds_fit", "n_configurations", "finished", "membership_sha256", "cohort_rows_sha256", "frozen_scripts_sha256")},
        "environments": {"mac": {"python": platform.python_version(), "numpy": numpy.__version__, "pandas": pandas.__version__, "scikit_learn": sklearn.__version__},
                         "pt10_refit": {"python": "venv ~/astro-probe-20261127/venv", "scikit_learn": "1.5.2", "numpy": "1.26.4", "scipy": "1.14.1", "pandas": "2.2.3",
                                        "joblib": "1.4.2", "threads": "OPENBLAS/MKL/OMP_NUM_THREADS=2, joblib loky 12 workers, 32 cores, shared with another job"}},
        "code_sha256": {rel(p): S.sha256_file(p) for p in sorted((RUN / "scripts").glob("*.py")) + sorted((RUN / "tests").glob("*.py"))},
        "frozen_code_imported_sha256": {rel(p): S.sha256_file(p) for p in sorted(S.PROBE_RUN.glob("scripts/*.py")) if p.name in
                                        ("fit_probe_v2.py", "v2_lib.py", "v2_heads.py", "v2_labels.py", "v2_metrics.py", "probe_lib_v1.py", "repr_plans.py", "make_external_predictions_v2.py")}
        | {rel(p): S.sha256_file(p) for p in sorted(S.TAB_RUN.glob("scripts/*.py")) if p.name in ("03_aggregate.py", "tfc_cohort.py", "tfc_compare.py", "tfc_common.py", "tfc_metrics.py", "tfc_labels.py")},
        "inputs_sha256": {
            "shared_membership_v3_2.csv": S.sha256_file(S.MEMBERSHIP),
            "frozen_catalogue_predictions_preds_v3_2": listing_digest(S.TAB_RUN.glob("outputs/preds_v3_2/*")),
            "frozen_tabular_bundle_inputs_v3_2": listing_digest(S.TAB_RUN.glob("outputs/inputs_v3_2/*")),
            "frozen_own_train_external_hook": listing_digest(S.PROBE_RUN.glob("outputs/external_hook/*")),
            "frozen_own_train_validation_predictions_b0": listing_digest(S.PROBE_RUN.glob("outputs/val_predictions_v2_*_b0_*.csv")),
            "round2_catalogue_mean_class_predictions": listing_digest(S.CAT_RERUN.glob("outputs/predictions/*mean_class*")),
            "export_meta_b0_index_and_labels": {p.name: S.sha256_file(p) for p in sorted(S.EXPORT_META.glob("b0/*.csv"))},
            "pt10_features_manifest": "b49a07dc8b9264ae2626bd377354c96f8ddf2f2819d7b21bb2e3d07f8d8883a4 (Runs/2026-11-28_image_probe_v2/outputs/pt10_logs/features_manifest_v2.csv; features stay on pt10)",
        },
        "outputs_sha256": {
            "fits": listing_digest((RUN / "outputs/fits").glob("*")),
            "saved_heads_dir": rel(heads), "saved_heads": listing_digest(p for p in heads.iterdir() if p.is_file()),
            "saved_heads_manifest_csv_sha256": S.sha256_file(heads / "manifest.csv"),
            "external_hook_shared_train": listing_digest((RUN / "outputs/external_hook_shared_train").glob("*")),
            "tabular_aggregation_shared_vs_own_train": listing_digest((RUN / "outputs/results_v3_2_shared_vs_own_train").glob("*")),
            "bootstrap": listing_digest((RUN / "outputs/bootstrap").glob("*")),
            "refit_results_shared_train.csv": S.sha256_file(RUN / "outputs/refit_results_shared_train.csv"),
            "like_for_like_tables.md": S.sha256_file(RUN / "outputs/like_for_like_tables.md"),
            "heads_verification_shared_train.json": S.sha256_file(RUN / "outputs/heads_verification_shared_train.json"),
            "pt10_logs": listing_digest((RUN / "outputs/pt10_logs").glob("*")),
        },
        "frozen_runs_not_modified": "make_frozen_round3.py --verify of the image probe run and the dry run of freeze_round3.py of the tabular run both verify against their "
                                    "freeze records (tests/test_followup.py::test_frozen_runs_still_verify_against_their_freeze_records); nothing is written to either run",
        "written": time.strftime("%Y-%m-%d %H:%M:%S %z"),
    }
    out.write_text(json.dumps(prov, indent=1) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()

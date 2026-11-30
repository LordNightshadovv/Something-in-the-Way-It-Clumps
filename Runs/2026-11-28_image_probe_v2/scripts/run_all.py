#!/usr/bin/env python3
"""Driver of image probe v2: explicit steps, the exact commands of the later rerun, and ``outputs/PLAN.md``.

    python run_all.py --list                          # the steps and their commands
    python run_all.py --write-plan                    # (re)write outputs/PLAN.md from configs/rerun_config.json
    python run_all.py --step norm --execute           # run one step in this process' machine (see 'where')
    python run_all.py --step extract --execute        # refuses without torch + CUDA (that step belongs on pt10)

Steps (``where``): norm, gate, export (Mac); sync_to_pt10, sync_from_pt10 (manual; never executed by this script: they copy
data between machines and need the user's authorisation); extract, tests_gpu, fit (pt10); aggregate, aggregate_v1grid,
provenance (Mac).  Train and validation only: nothing in the pipeline can open a held-out partition (see ``tests/``).
The driver never contacts another machine; it only starts local commands.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
sys.path.insert(0, str(HERE))
import v2_lib as V     # noqa: E402
import v2_labels as LB  # noqa: E402
import v2_heads as HD   # noqa: E402

PT10_WORK = "~/astro-probe-20261128"
PT10_PY = "~/astro-probe-20261127/venv/bin/python"
V1_RESULTS = "../2026-11-27_image_probe_v1/outputs/results_validation.csv"
EXPORT_STATUS = "DONE 2026-11-29 for label_version v3.2 (outputs/export_meta_v3_2/); the 2026-11-28 dry run (v3.1 labels) is outputs/export_dry_run/"
SYNC_STATUS = "DONE 2026-11-29: export copied to pt10 and hash-verified (the user authorised it; re-verified before the run: 36 files, manifest SHA-256 14d0cdc8...6a43); scripts, configs and tests_gpu rsynced the same day (SHA-256 list of the pt10 copies: outputs/pt10_logs/logs/code_sha256_pt10.txt)"


def steps(export: str = "$EXPORT", fits: str = "$FITS") -> List[dict]:
    py = "python3"
    return [
        {"id": "norm", "where": "Mac", "status": "DONE 2026-11-28 (outputs/normalization_constants_v2.json, z_bkg_report.*)",
         "cmds": [f"nice -n 10 {py} scripts/build_normalization.py --out outputs"],
         "outputs": ["outputs/normalization_constants_v2.json", "outputs/z_bkg_report.json", "outputs/z_bkg_report.csv", "outputs/z_bkg_table.md"],
         "note": "training-only constants of v1, allsub and nosub (samples A, B; buffers 0, 1, 5); the v1 constants reproduce the dataset run's file exactly; z_bkg of train vs validation"},
        {"id": "gate", "where": "Mac", "status": "DONE 2026-11-28 (sample B, buffer 0; 20 permutations; outputs/field_recognition_gate.*)",
         "cmds": [f"nice -n 10 {py} scripts/field_recognition_gate.py --out outputs --n-perm 20 --jobs 3"],
         "outputs": ["outputs/field_recognition_gate.json", "outputs/field_recognition_gate.md"],
         "note": "policy section 9 field-recognition check on train + validation summaries, all variants (v1, allsub, nosub); about 9 to 12 min on the Mac (three variants, 20 permutations each); add --samples B A for sample A"},
        {"id": "export", "where": "Mac", "status": EXPORT_STATUS,
         "cmds": [f"nice -n 10 {py} scripts/build_export_v2.py --out {export}      # label_version from configs/rerun_config.json (v3.2); pairs B:0 A:0 B:1 B:5, variants v1 + allsub + nosub; writes about 9 GB, keep 12 GB free",
                  f"nice -n 10 {py} scripts/build_export_v2.py --out outputs/export_dry_run --dry-run --label-version v3.1      # the 2026-11-28 dry run (round-2 labels)"],
         "outputs": [f"{export}/b{{0,1,5}}/{{S}}_X_{{v1,allsub,nosub}}.npy", f"{export}/b*/..._{{ellipse,index,labels,brightness_v1,brightness_allsub,brightness_nosub}}", f"{export}/export_manifest.json"],
         "note": "the labels come from the label files of the config's label_version (v3.2: Runs/2026-11-29_image_catalogue_inputs_v3_2; each file is checked against its receipt, and the written {S}_labels.csv against the pinned hash; --label-version v3.1 rebuilds the round-2 export); verifies the v1 arrays bit for bit against the original loader on train and validation, and that no clump with l >= 47 and no held-out clump is exported"},
        {"id": "sync_to_pt10", "where": "manual (needs the user's authorisation)", "status": SYNC_STATUS,
         "cmds": [f"rsync -a --stats {export}/ pt10:{PT10_WORK}/export/",
                  f"rsync -a scripts configs tests_gpu pt10:{PT10_WORK}/",
                  f"# compare: shasum -a 256 on both sides against export_manifest.json['files_written']"],
         "outputs": [f"pt10:{PT10_WORK}/export, pt10:{PT10_WORK}/scripts, pt10:{PT10_WORK}/tests_gpu"], "note": "the weights, venv and torch_home of image probe v1 stay in ~/astro-probe-20261127 (PROBE_WEIGHTS_JSON)"},
        {"id": "extract", "where": "pt10 (GPU)", "status": "DONE 2026-11-29 (user-approved, train and validation only): 44 jobs in 1,555 s (25.9 min), 96 feature files, 14.92 GB; params_unchanged in 44 of 44 jobs (outputs/pt10_logs/extraction_summary_v2.json)",
         "cmds": [f"cd {PT10_WORK} && PROBE_WORK_V2=$PWD {PT10_PY} -I scripts/extract_features_v2.py --config configs/rerun_config.json"],
         "outputs": [f"{PT10_WORK}/features/b{{buffer}}/{{S}}_{{variant}}_{{rep}}_{{net}}_{{ln}}_{{field,target}}.npy", f"{PT10_WORK}/outputs/extraction_summary_v2.json"],
         "note": "44 jobs, restartable (shards of 1,000 clumps); frozen weights hash-checked against the pinned full SHA-256 and unchanged after each job"},
        {"id": "check_extraction", "where": "pt10", "status": "DONE 2026-11-29: ok (96 feature files finite float32 of the expected shapes, SHA-256 equal to the summary; v1-variant features bit-identical to image probe v1's, 8 of 8 SHA-256; a second extraction of 4 jobs bit-identical)",
         "cmds": [f"cd {PT10_WORK} && PROBE_WORK_V2=$PWD {PT10_PY} -I scripts/check_extraction_v2.py --work $PWD --v1-summary ~/astro-probe-20261127/outputs/extraction_summary.json --rerun-summary rerun_determinism/outputs/extraction_summary_v2.json",
                  f"# the second extraction: mkdir -p rerun_determinism && ln -s $PWD/export rerun_determinism/export && PROBE_WORK_V2=$PWD/rerun_determinism {PT10_PY} -I scripts/extract_features_v2.py --config configs/rerun_config.json --samples B --buffers 0 --variants allsub --reps gray rgb2 --nets resnet18 convnext_tiny"],
         "outputs": [f"{PT10_WORK}/outputs/extraction_checks_v2.json", f"{PT10_WORK}/outputs/features_manifest_v2.csv"],
         "note": "added 2026-11-29: the extraction checks of the plan (params unchanged, SHA-256 of every feature file, the features manifest recorded in the repository because the features stay on pt10) and the determinism evidence"},
        {"id": "tests_gpu", "where": "pt10", "status": "DONE 2026-11-29: 24 passed in 6.98 s (outputs/pt10_logs/tests_gpu.log)",
         "cmds": [f"cd {PT10_WORK} && mkdir -p outputs && {PT10_PY} -I -m pytest tests_gpu -p no:cacheprovider -q 2>&1 | tee outputs/tests_gpu.log"],
         "outputs": [f"{PT10_WORK}/outputs/tests_gpu.log"], "note": "torch-dependent tests (random-initialised torchvision networks); not part of the Mac test count"},
        {"id": "fit", "where": "pt10 (CPU)", "status": "DONE 2026-11-29 (user-approved): 540 configurations in 13,187 s (3.66 h) with --jobs 8, exit 0; 68 configurations have at least one non-converged penalty (397 of 10,380 grid fits, all at penalty <= 1e-3); outputs/pt10_logs/logs/fit_20261129.log",
         "cmds": [f"cd {PT10_WORK} && mkdir -p tmp && OMP_NUM_THREADS=2 JOBLIB_TEMP_FOLDER=$PWD/tmp PROBE_WORK_V2=$PWD {PT10_PY} -I scripts/fit_probe_v2.py --config configs/rerun_config.json --jobs 8 --run-id 2026-11-28_image_probe_v2__label_v3_2      # --run-id: on pt10 the default id would be taken from the work directory's name"],
         "outputs": [f"{PT10_WORK}/fits/*.json|npz (one pair per configuration; {{key}} = Spec.key())",
                     f"{PT10_WORK}/Models/round3_post_antigravity/image_probe_v2/<run-id>/*.npz|json, manifest.csv, saving.json (the saved heads)"],
         "note": "540 configurations; controls are tiny, CNN configurations dominate; restartable.  The fit refuses an export whose labels are not those of label_version (manifest + pinned hash) and writes the version into every fit.  Every fitted head is saved (allow_pickle-free npz + json, manifest.csv with SHA-256; the frozen CNN backbones are external and are not); --save-heads auto|all|selected, see 'Saved models' above"},
        {"id": "verify_heads", "where": "pt10", "status": "DONE 2026-11-29: 540 heads, 10,380 penalty heads reproduce the fits' stored validation predictions (max abs difference 2.3e-13; standardisation exact)",
         "cmds": [f"cd {PT10_WORK} && PROBE_WORK_V2=$PWD {PT10_PY} -I scripts/verify_heads_v2.py --heads {HD.MODELS_REL.as_posix()}/<run-id>"],
         "outputs": [f"{PT10_WORK}/outputs/heads_verification_v2.json"], "note": "added 2026-11-29: reload every saved head (np.load without pickle) and apply it to the validation rows of the features it was fitted on"},
        {"id": "sync_from_pt10", "where": "manual", "status": "DONE 2026-11-29: fits (1,080 files), logs and the 540 saved heads copied and verified by SHA-256 against lists computed on pt10 (0 differences); manifest.csv rewritten on the Mac equals pt10's",
         "cmds": [f"rsync -a pt10:{PT10_WORK}/fits/ {fits}/", f"rsync -a --exclude rerun_determinism --exclude tmp pt10:{PT10_WORK}/outputs/ outputs/pt10_logs/", f"rsync -a pt10:{PT10_WORK}/logs/ outputs/pt10_logs/logs/",
                  f"mkdir -p \"$ROOT/{HD.MODELS_REL.as_posix()}\" && rsync -a --exclude manifest.csv pt10:{PT10_WORK}/{HD.MODELS_REL.as_posix()}/ \"$ROOT/{HD.MODELS_REL.as_posix()}/\"",
                  f"{py} scripts/v2_heads.py --manifest \"$ROOT/{HD.MODELS_REL.as_posix()}/<run-id>\"      # rewrite manifest.csv (SHA-256 of every file) after the copy"],
         "outputs": [fits, f"$ROOT/{HD.MODELS_REL.as_posix()}/<run-id>/"], "note": "the features stay on pt10; the fits and the saved heads come back (ROOT = the project directory)"},
        {"id": "aggregate", "where": "Mac", "status": "DONE 2026-11-29 (38 s; EXPORT = outputs/export_meta_v3_2 suffices: the aggregation reads only the index and labels files and the manifest): 732 result rows, 3,892 paired rows, 41 edge selections (4 CNN); max stored-vs-recomputed discrepancy 4.4e-16",
         "cmds": [f"nice -n 10 {py} scripts/aggregate_v2.py --fits {fits} --export {export} --out outputs"],
         "outputs": ["outputs/results_validation_v2.csv", "outputs/paired_differences_v2.csv", "outputs/side_by_side_norm.csv", "outputs/grid_results_v2.csv",
                     "outputs/edge_flags_v2.csv", "outputs/results_tables_v2.md", "outputs/aggregate_summary_v2.json", "outputs/val_predictions_v2_*.csv"],
         "note": "selection on validation (ridge clipped to [1, 2] primary, unclipped also reported), iid / cluster / tile / block intervals, paired differences; the config's primary background variant (allsub) is marked (is_primary_variant, 'primary' in results_tables_v2.md, aggregate_summary_v2.json) and the variant differences are oriented primary minus comparison; nothing is selected or scored differently"},
        {"id": "aggregate_v1grid", "where": "Mac", "status": "DONE 2026-11-29: 24 binary-class / mean-class results of image probe v1 reproduced, max |difference| of the main metric 1.0e-10, same selected penalties",
         "cmds": [f"nice -n 10 {py} scripts/aggregate_v2.py --fits {fits} --export {export} --out outputs --tag _v1grid --v1-grid-only --compare-v1 {V1_RESULTS}"],
         "outputs": ["outputs/reproduction_check_vs_v1_v1grid.json"], "note": "restricts the grid to v1's 13 values: the v1-normalisation, gray, no-area, buffer-0 configurations must reproduce image_probe_v1's results.  Under label_version v3.2 only binary class and mean class are compared (their labels are those of round 2); v1's presence results were fitted on v3.1 labels and need a --label-version v3.1 export and fit to be reproduced"},
        {"id": "external_predictions", "where": "Mac", "status": "DONE 2026-11-29: B / A x presence / binary class on exactly the shared validation clumps (1,809 / 1,790 / 436 / 428); the tabular pipeline's hook accepted all 72 columns",
         "cmds": [f"{py} scripts/make_external_predictions_v2.py"],
         "outputs": ["outputs/external_hook/image_probe_v2__{B,A}_{presence,binary_class}_validation.csv", "outputs/external_hook/external_hook_manifest.json"],
         "note": "added 2026-11-29: per-clump validation probabilities of the buffer-0 gray ln=none area=none configurations of the three variants (CNN and brightness controls) in the format of the tabular `03_aggregate.py --external` hook; the manifest lists the exact `--external` arguments"},
        {"id": "provenance", "where": "Mac", "status": "DONE 2026-11-29 (rerun after the outputs existed; the last file written before the freeze)",
         "cmds": [f"{py} scripts/make_provenance_probe_v2.py"], "outputs": ["provenance.json"], "note": "SHA-256 of every file of this run and every upstream file read"},
        {"id": "frozen", "where": "Mac", "status": "DONE 2026-11-29 (written last; test scoring NOT approved)",
         "cmds": [f"{py} scripts/make_frozen_round3.py", f"{py} scripts/make_frozen_round3.py --verify"], "outputs": ["FROZEN_round3.json", "outputs/fits_sha256.txt"],
         "note": "added 2026-11-29: SHA-256 of the code (and of its copy on pt10), export manifest, weight files, features manifest, extraction summary, every fit, the saved heads, every aggregation output, the external-hook files, the logs, README, plan and provenance; states that the freeze precedes any test scoring"},
    ]


def exec_args(step_id: str, export: str, fits: str) -> List[str]:
    """Argument list (no shell) of the steps this script may start locally."""
    py = sys.executable
    for v, name in ((export, "--export"), (fits, "--fits")):
        if step_id in ("export", "aggregate", "aggregate_v1grid") and v.startswith("$"):
            raise SystemExit(f"pass {name} with a real path")
    table = {
        "norm": [py, "scripts/build_normalization.py", "--out", "outputs"],
        "gate": [py, "scripts/field_recognition_gate.py", "--out", "outputs", "--n-perm", "20", "--jobs", "3"],
        "export": [py, "scripts/build_export_v2.py", "--out", export],
        "extract": [py, "-I", "scripts/extract_features_v2.py", "--config", "configs/rerun_config.json"],
        "tests_gpu": [py, "-I", "-m", "pytest", "tests_gpu", "-p", "no:cacheprovider", "-q"],
        "fit": [py, "-I", "scripts/fit_probe_v2.py", "--config", "configs/rerun_config.json", "--jobs", "8"],
        "aggregate": [py, "scripts/aggregate_v2.py", "--fits", fits, "--export", export, "--out", "outputs"],
        "aggregate_v1grid": [py, "scripts/aggregate_v2.py", "--fits", fits, "--export", export, "--out", "outputs", "--tag", "_v1grid",
                             "--v1-grid-only", "--compare-v1", V1_RESULTS],
        "provenance": [py, "scripts/make_provenance_probe_v2.py"],
    }
    if step_id not in table:
        raise SystemExit(f"step {step_id!r} is not started by this script")
    return table[step_id]


N_ROWS = {("B", 0): 14035, ("A", 0): 13954, ("B", 1): 14019, ("B", 5): 13965}      # train + validation clumps of the export (dry-run manifest)
DIM = {"resnet18": 512, "convnext_tiny": 768}


def feature_gb(cfg: dict) -> float:
    """Size of all feature files (field + target, float32) of the config."""
    import repr_plans as RP
    tot = 0.0
    for j in V.extraction_jobs(V.enumerate_specs(cfg)):
        n = N_ROWS.get((j["sample"], j["buffer"]), 14100)
        tot += n * RP.n_images(j["rep"]) * DIM[j["net"]] * 4 * 2 * len(j["ln_modes"])
    return tot / 1e9


def export_gb() -> float:
    """Size of the full export: all normalised-array variants per (sample, buffer) pair plus ellipse and brightness arrays."""
    import v2_norm as N
    nv = len(N.VARIANT_ORDER)
    return sum(n * 5 * 2500 * 4 * nv + n * 2500 + nv * n * 20 * 8 for n in N_ROWS.values()) / 1e9


def tier_counts(cfg: dict) -> List[dict]:
    rows = []
    for t in cfg["tiers"]:
        sp = V.enumerate_specs(cfg, [t])
        rows.append({"tier": t, "configurations": len(sp), "cnn": sum(s.family == "cnn" for s in sp),
                     "controls": sum(s.family == "control" for s in sp), "extraction_jobs": len(V.extraction_jobs(sp))})
    allsp = V.enumerate_specs(cfg)
    rows.append({"tier": "ALL (union)", "configurations": len(allsp), "cnn": sum(s.family == "cnn" for s in allsp),
                 "controls": sum(s.family == "control" for s in allsp), "extraction_jobs": len(V.extraction_jobs(allsp))})
    return rows


def expected_tables(primary: str) -> List[tuple]:
    """The tables the aggregation writes (name, where, content); the background-variant entry is worded for the config's primary variant."""
    comps = LB.comparison_variants(primary)
    diffs = ", ".join([f"{primary} - {c}" for c in comps] + [f"{b} - {a}" for i, a in enumerate(comps) for b in comps[i + 1:]])
    return [
        (f"Side-by-side primary ({primary}) vs comparison variants (M1)",
         "outputs/side_by_side_norm.csv; results_tables_v2.md (last section); paired_differences_v2.csv, comparison = norm_*",
         f"paired differences ({diffs}; primary minus comparison first, then among the comparison variants) of the main validation metric for every architecture / feature set / area / task, with iid, cluster, tile and block intervals and the is_primary_variant flag; how much of image_probe_v1's skill came from the diffuse SPIRE or PACS background level"),
        ("Ridge clipping (M3a)", "paired_differences_v2.csv, comparison = ridge_clipped_minus_unclipped; results_validation_v2.csv rows mode = clipped / unclipped",
         "mean_class RMSE with selection and scoring on predictions clipped to [1, 2] vs unclipped, per network / sample; n_clipped_val; effect on the ResNet-18 / ConvNeXt-Tiny ranking vs the controls"),
        ("Extended grid and edge flags (M3b)", "edge_flags_v2.csv; grid_results_v2.csv; columns selected_penalty, at_grid_edge, edge_side, selected_unregularised",
         "every selection at an edge of the grid (1e-7 or 1e2, or the unregularised option) is listed; brightness-only controls are no longer limited by the grid"),
        ("Area control (M3c)", "paired_differences_v2.csv, comparison = area_logN_minus_none / area_logN_free_minus_none / vs_brightness_only_field / vs_brightness_only_field_same_area / vs_area_only",
         "CNN features + log N_ellipse vs without; the ellipse-free brightness-only control (field totals and peaks only) and the log N-only control"),
        ("LayerNorm ablation (M3d)", "paired_differences_v2.csv, comparison = ln_pooled_minus_none / ln_map_minus_none", "ConvNeXt-Tiny features after classifier[0] (pooled-vector order and per-cell order) vs v1's pre-LayerNorm features"),
        ("Representation ablation (M3d)", "paired_differences_v2.csv, comparison = rep_gray_clip_minus_gray, rep_gray_imagenet_minus_gray, rep_rgb2_minus_gray, rep_rgb2_clip_minus_gray, rep_rgb2_imagenet_minus_gray",
         "ImageNet-range clipping / scaling and two-image RGB stacking vs the unclipped band-by-band [z, z, z] input"),
        ("Cluster / tile / block intervals (M5)", "results_validation_v2.csv: {metric}_lo|hi and {main}_lo|hi_{iid,cluster,tile,block}; summary groups.n_groups in aggregate_summary_v2.json",
         "cluster bootstrap over shared_entity_component_id is primary; iid (v1) shown for comparison; tile and sky-block bootstraps as stress tests (few groups: wide)"),
        ("Buffer sensitivity (M5)", "paired_differences_v2.csv, comparison = buffer_1_minus_0 / buffer_5_minus_0", "validation clumps identical; only the training set (clumps within the buffer of the section boundary removed) and the constants change"),
        ("Reproduction of v1", "reproduction_check_vs_v1_v1grid.json", "v1 normalisation, gray, no area, buffer 0, v1 grid only: max |difference| of the main metric to image_probe_v1's results_validation.csv (expected < 1e-4: scikit-learn / BLAS versions differ)"),
    ]


# Authorship block of outputs/PLAN.md (AGENTS.md: immediately below the title; same fields and order as README.md).
# The plan is generated, so the block lives here: editing outputs/PLAN.md by hand would be overwritten by --write-plan.
PLAN_AUTHORSHIP = [
    "Authoring agent/tool: Claude Code, desktop app (Code tab), Claude Sonnet subagent spawned by the primary assistant (the subagent that wrote this run's `README.md` and `scripts/run_all.py`, which generates this file).",
    "Model / reasoning effort: claude-sonnet-5-5 (as stated in the subagent's environment) / requested xhigh by the supervisor; the effective setting was not verified.",
    "Date: 2026-11-28.",
    "Source chat/session: 370456ee-1698-4ac0-bca7-58d32681e106 (parent session).",
    "Contributors and roles: original author of the generator and of the plan text: the Claude Sonnet subagent above. The authorship block (this block) was added to the generator by a second Claude Sonnet subagent of the same parent session (claude-sonnet-5-5 as stated in its environment; reasoning effort not stated to it: unknown) in a fix pass on 2026-11-28, together with the strict `p > 0.5` metrics module (`scripts/v2_metrics.py`). Supervisor: the primary assistant of the parent session (model identifier not stated to the subagents: unknown); it wrote both task briefs. Specification: `Reviews/2026-11-28_antigravity_claude_fix_prompt.md`, Phase 2.",
    "Independence: generated from the run's own configuration by the run's own code; NOT an independent check; no one has reviewed this plan.",
    "Attribution evidence: current session and spawn briefs; write records of this session. `Reviews/AUTHORSHIP.md` was NOT updated (these tasks may not edit `Reviews/`); the supervisor should add the index entry if this file is to be indexed.",
    "Revision history: 2026-11-28, Claude Sonnet subagent: initial version (generated). 2026-11-28, second Claude Sonnet subagent (fix pass): authorship block added to the generator; plan text otherwise unchanged. 2026-11-28, Antigravity (session 5916cdc6-4e1b-4583-b79a-1dac6cea9f1e): added nosub (all-unsubtracted) variant to core/buffer tiers and fixed pt10 sync/venv/tmp commands. 2026-11-29, Claude Sonnet subagent (claude-sonnet-5-5 as stated in its environment; effort requested xhigh, not verified), supervised by the Claude Code primary assistant (claude-opus-5-5), session 0e292da3-fc25-47b4-8541-9c6bec4d61b9: label_version switch (v3.2 default) and the export step status; saved-heads section, fit / sync commands for model saving, reproduction-check note; plan regenerated with `scripts/run_all.py --write-plan`. 2026-11-29 (later), Claude Sonnet subagent (claude-sonnet-5-5 as stated in its environment; effort requested xhigh, not verified), supervised by the Claude Code primary assistant (claude-opus-5-5), session 0e292da3-fc25-47b4-8541-9c6bec4d61b9: allsub marked primary; nosub kept (user decision); section \"Primary background variant\", the side-by-side entry of the expected tables and the aggregate note reworded; plan regenerated with `scripts/run_all.py --write-plan`. 2026-11-29 (training run), Claude Sonnet subagent (claude-sonnet-5-5 as stated in its environment; effort requested xhigh, not verified), supervised by the Claude Code primary assistant (claude-opus-5-5), session 0e292da3-fc25-47b4-8541-9c6bec4d61b9: round-3 training run (train and validation only): step statuses updated with the results of the run, steps check_extraction, verify_heads, external_predictions and frozen added, fit command with --run-id; plan regenerated with `scripts/run_all.py --write-plan`.",
]


DECIDED_PRIMARY = "allsub"
VARIANT_ROLES = {"v1": "BKGVAL subtracted at 70 + 160 um only: the treatment of image probe v1 and of rounds 1-2, kept as the link to those rounds",
                 "allsub": "BKGVAL subtracted in all five bands",
                 "nosub": "no band background-subtracted (all stored values before arcsinh and z)"}


def primary_section(cfg: dict) -> str:
    """The primary background variant: the user's decision of 2026-11-29 and what it does and does not change."""
    primary = LB.resolve_primary_variant(cfg)
    comps = LB.comparison_variants(primary)
    roles = "; ".join(f"`{v}` ({'primary' if v == primary else 'comparison'}): {VARIANT_ROLES[v]}" for v in (primary,) + comps)
    s = ("## Primary background variant\n\n"
         f"**`primary_variant` = `{primary}`** (key of `configs/rerun_config.json`; read only by `v2_labels.resolve_primary_variant`, which refuses a missing key, a value that is not "
         "a variant, and a variant that a tier with variants does not list).  "
         "**Decision of the user, 2026-11-29:** background subtraction in all five bands (`allsub`) is the chosen treatment and the PRIMARY variant of this run.  "
         "`v1` (70 + 160 um only) stays as the link to image probe v1 and rounds 1-2, and `nosub` (no band subtracted) stays as a comparison the user chose to keep "
         "(confirmed).  Nothing is removed: "
         f"{len(V.enumerate_specs(cfg))} configurations, {len(V.extraction_jobs(V.enumerate_specs(cfg)))} extraction jobs, the export at `outputs/export_meta_v3_2/` and every pinned hash are unchanged.\n\n"
         f"Roles: {roles}.\n\n"
         "What the primary variant changes: only labels and orientation.  The fits (`primary_variant`, `is_primary_variant` in every fit json), the saved heads' sidecars, `aggregate_summary_v2.json` and "
         "`provenance.json` record it; `results_validation_v2.csv`, `paired_differences_v2.csv` and `side_by_side_norm.csv` carry `is_primary_variant`; `results_tables_v2.md` lists the primary "
         "variant first in every configuration and labels it `primary`; the variant differences are oriented primary minus comparison variant: "
         + ", ".join(f"`{c}`" for _, _, c in LB.norm_comparisons(primary)) + " (the first variant minus the second; the last one is among the comparison variants).  "
         "No extraction, fit, selection, score or interval depends on it.\n")
    if primary != DECIDED_PRIMARY:
        s += f"\n**The config's `primary_variant` (`{primary}`) differs from the decision of record of 2026-11-29 (`{DECIDED_PRIMARY}`): update this record.**\n"
    return s


def heads_section(cfg: dict) -> str:
    """Saved models: what is saved, the estimated size of the full plan and the mode chosen."""
    saving = cfg.get("model_saving", {})
    d = HD.choose_mode(saving.get("mode", "auto"), V.enumerate_specs(cfg), float(saving.get("all_heads_max_gb", 2.0)))
    return ("### Saved models\n\n"
            f"Every fitted probe head is saved by `fit_probe_v2.py` (`scripts/v2_heads.py`): per configuration one allow_pickle-free `.npz` (coefficients, intercepts, standardisation, penalties, classes) and a json sidecar "
            f"(configuration, `label_version`, training rows, SHA-256 of the inputs), plus `manifest.csv` (SHA-256 per file) and `saving.json`, in `<work>/Models/round3_post_antigravity/image_probe_v2/<run-id>/` "
            "(rsync into the repository's `Models/`).  The frozen CNN backbones (ImageNet weights) are external and hash-pinned: not saved.  "
            f"Estimated size for the {d['n_configurations']} configurations of this plan: **{d['estimated_gb_all']:.2f} GB with every penalty saved** (float64), {d['estimated_gb_selected']:.2f} GB with only the penalties the aggregation can select; "
            f"mode `{d['requested']}` -> `{d['mode']}` (`all` unless the estimate exceeds {d['all_heads_max_gb']:g} GB, then `selected`; the grid scores of every penalty are always kept in `fits/`; `--save-heads all|selected` forces a mode).\n")


def render_plan(cfg: dict, export: str = "$EXPORT", fits: str = "$FITS") -> str:
    L: List[str] = []
    L.append("# PLAN: the later rerun of image probe v2 (train and validation only)\n")
    L += PLAN_AUTHORSHIP
    L.append("")
    L.append("Generated by `scripts/run_all.py --write-plan` from `configs/rerun_config.json`.  Status: the 2026-11-28 session ran the Mac steps marked DONE / DRY RUN; the 2026-11-29 session built the full export with the v3.2 labels and, authorised by the user, copied it to pt10 (hash-verified); "
             "after the user's approval of training on 2026-11-29 (train and validation only) the same day's training run executed extraction, the GPU tests, the 540 fits, the aggregation, the reproduction check against v1, the provenance and the freeze (`FROZEN_round3.json`): see the step statuses below and the README, section \"Round 3 training run\".  "
             "**No held-out data was read by any step, and none may be scored before a separate dated freeze and the user's explicit authorisation: test scoring is not approved.**\n")
    L.append("Set `EXPORT` (scratch directory with at least 12 GB free; the 2026-11-29 export is in the Mac session scratch directory, see the README) and `FITS` (where the fits are copied back) and `ROOT` (the project directory) before the Mac commands.  All commands run from the run directory `Runs/2026-11-28_image_probe_v2/`; use `nice -n 10` and `OMP_NUM_THREADS=2` on the Mac.\n")
    L.append("## Configuration matrix\n")
    L.append("| tier | configurations (x 3 tasks included) | CNN | controls | extraction jobs |\n|---|---:|---:|---:|---:|")
    for r in tier_counts(cfg):
        L.append(f"| {r['tier']} | {r['configurations']} | {r['cnn']} | {r['controls']} | {r['extraction_jobs']} |")
    L.append("\nTiers share extraction jobs (one forward pass serves every ConvNeXt LayerNorm mode of a job), so the union has fewer jobs than the sum.  A configuration is (sample, buffer, variant, representation, network, LayerNorm mode, feature set, area option, task); controls are brightness-only (ellipse + field), brightness-only (field only, ellipse-free) and log N only, each with the v1, allsub, or nosub background rule.\n")
    L.append(f"Estimated sizes: export {export_gb():.1f} GB (on the Mac and again on pt10); features {feature_gb(cfg):.1f} GB on pt10 (float32, field + target, all LayerNorm modes); fits a few hundred MB.\n")
    L.append(primary_section(cfg))
    version = LB.resolve_label_version(cfg)
    L.append("## Label version and saved models\n")
    L.append(f"**`label_version` = `{version}`** (key of `configs/rerun_config.json`, the only switch; `v3.2` = presence policy v3.2, round 3; `v3.1` = round 2 labels, kept for comparison and reproduction; `--label-version` of the stage scripts overrides it).  "
             f"It selects the label files (`{LB.RECEIPTS[version]['root_rel']}/{{A,B}}/y_*`; arrays, manifest, splits and ids stay in `Runs/2026-11-27_image_cutouts_v2`).  Fail closed: every label file read is checked against its receipt (`scripts/v2_labels.py`), "
             "the export manifest records the version, `fit_probe_v2.py` and `aggregate_v2.py` check the export's `{S}_labels.csv` against the manifest and the pinned hash (works on pt10), and a fit of another version is refused by the aggregation.  "
             "Sample B, buffer 0, train presence-eligible clumps: v3.2 10,863, v3.1 10,835.\n")
    L.append(heads_section(cfg))
    L.append("## Steps and exact commands\n")
    for s in steps(export, fits):
        L.append(f"### `{s['id']}` ({s['where']}): {s['status']}\n")
        L.append("```bash")
        L += s["cmds"]
        L.append("```")
        L.append(f"Outputs: {', '.join('`' + o + '`' for o in s['outputs'])}.  {s['note']}.\n")
    L.append("## Expected tables\n")
    L.append("| table | where | content |\n|---|---|---|")
    for name, where, content in expected_tables(LB.resolve_primary_variant(cfg)):
        L.append(f"| {name} | `{where}` | {content} |")
    L.append("\n## Checks before any number is quoted\n")
    L.append("1. Mac `tests/`: all pass, none skipped (`outputs/tests.log`).  pt10 `tests_gpu/`: all pass (`outputs/tests_gpu.log` on pt10).")
    L.append("2. `export_manifest.json`: `loader_parity_v1` true for train and validation of every (sample, buffer); `n_clumps_l_ge_47_in_export` = 0; SHA-256 of the copied export equal on both machines.")
    L.append("3. `extraction_summary_v2.json`: `params_unchanged` true for every job.")
    L.append("4. `aggregate_summary_v2.json`: `max_abs_discrepancy_stored_vs_recomputed` below 1e-9; `reproduction_check_vs_v1_v1grid.json` max difference below 1e-4.")
    L.append("5. Every selection at a grid edge is read from `edge_flags_v2.csv` before a comparison is interpreted; so is every non-converged penalty (`n_nonconverged_in_grid`, `selected_converged`).")
    L.append("6. `FROZEN_round3.json` is written last and `scripts/make_frozen_round3.py --verify` recomputes every hash it lists.\n")
    L.append("## Not in this plan\n")
    L.append("Test scoring; refitting on train + validation; the catalogue (tabular) comparison (Phase 3 of the remediation prompt); other networks or pooling; end-to-end CNN training.\n")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=RUN / "configs/rerun_config.json")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--write-plan", action="store_true")
    ap.add_argument("--step", default=None)
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--export", default="$EXPORT")
    ap.add_argument("--fits", default="$FITS")
    a = ap.parse_args()
    cfg = V.load_config(a.config)
    if a.write_plan:
        (RUN / "outputs").mkdir(exist_ok=True)
        (RUN / "outputs/PLAN.md").write_text(render_plan(cfg, a.export, a.fits))
        print("wrote outputs/PLAN.md")
    if a.list or (not a.step and not a.write_plan):
        for s in steps(a.export, a.fits):
            print(f"[{s['id']}] ({s['where']}) {s['status']}")
            for c in s["cmds"]:
                print("    " + c)
    if a.step:
        st = {s["id"]: s for s in steps(a.export, a.fits)}[a.step]
        if st["where"].startswith("manual"):
            print("manual step (never executed by this script):")
            print("\n".join(st["cmds"]))
            return
        if not a.execute:
            print("dry run (add --execute to run):")
            print("\n".join(st["cmds"]))
            return
        if a.step in ("extract", "tests_gpu"):
            try:
                import torch
                assert torch.cuda.is_available()
            except Exception as e:
                raise SystemExit(f"step {a.step!r} needs torch with CUDA (pt10): {e!r}")
        args = exec_args(a.step, a.export, a.fits)
        print("running:", " ".join(args))
        subprocess.run(args, check=True, cwd=RUN)      # argument list, no shell: paths with spaces or '&' are safe


if __name__ == "__main__":
    main()

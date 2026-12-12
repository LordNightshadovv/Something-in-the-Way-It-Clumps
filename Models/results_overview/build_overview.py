#!/usr/bin/env python3
"""Build the results overview of the trained Astro x AI models.

Writes, next to this file:
    results_overview.csv   one row per plotted or tabulated number, each with its source file and key
    results_overview.pdf   all pages: Part 1 (test results: charts, then their tables), then Part 2 (validation-only results)
    results_overview.png   the cover: a copy of the first page ("test_headline_model_scores.png")
    <split>_<content>.png  every page at 200 dpi, named by split and content (see PAGES and TABLE_SPECS below); the
                           build deletes stale page*.png and stale <split>_*.png files it no longer writes
    cross_check_report.txt consistency checks between source files and the review tables

Rules this script follows
  * Every number comes from a source file listed in SRC and is read here. No result value is typed in.
  * Only metric and summary files are read. Per-clump prediction files, partition files and any "*_test.csv"
    are refused by `read_csv` / `read_json` (see DENY).
  * The figures are drawn only from results_overview.csv, which is written first and read back.
  * Every expected source file and every expected row must exist, or the script stops (assertions).
  * Standard library, numpy, pandas and matplotlib only.

Usage (from anywhere):
    python3 -B Models/results_overview/build_overview.py [--date YYYY-MM-DD]

Written 2026-12-09 by a Claude Sonnet subagent (claude-sonnet-5-5 as stated in its environment; effort requested
xhigh, not verified), supervised by the Claude Code primary assistant (claude-opus-5-5). See README.md.
Revised 2026-12-09 by the same subagent: added the presence / binary-class catalogue ablation (two chart pages).
Revised 2026-12-10 by the same subagent (supervised by the Claude Code primary assistant): descriptive image names, TEST /
VALIDATION ONLY badge on every page, test-first page order, cross-page references by page title. No number and no row of
results_overview.csv changed.
Revised 2026-12-10 (later) by the same subagent: added the catalogue ablation on the TEST partition (post-test, exploratory;
Runs/2026-12-10_catalogue_ablation_test_colab): one chart page and two table pages at the end of Part 1, 66 new CSV rows,
new cross-checks. No existing number and no existing row of results_overview.csv changed (existing pages only renumbered).
Revised 2026-12-12 by a Claude Sonnet subagent (claude-sonnet-5-5 as stated in its environment; effort not verified), supervised by the
Claude Code primary assistant (claude-opus-5-5): added the held-out evaluation of the frozen image + catalogue fusion heads
(post-test, exploratory; Runs/2026-12-10_fusion_test_colab, run of 12 Dec): one chart page and two table pages after the test-ablation
pages in Part 1, new CSV rows (sections `8_*`), new cross-checks. No existing number and no existing row of results_overview.csv changed.
Revised 2026-12-12 (later) by the same subagent: added a DERIVED training-mean constant RMSE for the 648-clump mean-class test cohort
(RMSE / sqrt(1 - R2 against the constant) of the test-ablation LightGBM, seed 42), drawn on the fusion chart and shown on the fusion and
test-ablation table pages (one new CSV row in each of sections `7_test_ablation_levels` and `8_fusion_test_levels`, role `constant_derived`),
with new cross-checks. No existing number and no existing row of results_overview.csv changed.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import re
import shutil
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # Models/results_overview/ -> repository root
CSV_PATH = HERE / "results_overview.csv"
PDF_PATH = HERE / "results_overview.pdf"
CHECK_PATH = HERE / "cross_check_report.txt"
IMAGE_NAME = re.compile(r"^(?:page\d+|(?:test|validation)_[a-z0-9_]+)\.png$")  # image names this build writes (now or in an earlier version)

# --------------------------------------------------------------------------------------------------------------
# Source files (repo-relative). Everything the script reads is listed here.
# --------------------------------------------------------------------------------------------------------------
T_DIR = "Runs/2026-11-30_test_scoring_v1/outputs/test_run/s5_metrics"
V_DIR = "Runs/2026-11-30_test_scoring_v1/outputs/dryrun_validation/05_metrics_bootstrap"
LB1 = "Runs/2026-12-06_last_block_colab/outputs/20261206T100444685357Z"
LB2 = "Runs/2026-12-06_last_block_colab/outputs/20261207T084448262765Z"
FUS = "Runs/2026-12-06_fusion_colab/outputs/20261206T122359350024Z"
ABL = "Runs/2026-12-09_catalogue_ablation_mean_class_colab/outputs/colab_run_2026-12-09/unzipped"
ABL2_DIR = "Runs/2026-12-09_catalogue_ablation_colab"
ABL2 = f"{ABL2_DIR}/outputs/colab_run_2026-12-09/unzipped"
ABT_DIR = "Runs/2026-12-10_catalogue_ablation_test_colab"
ABT = f"{ABT_DIR}/outputs/colab_run_2026-12-10/unzipped"  # test-partition ablation outputs (never test_predictions.csv.gz)
FUT_DIR = "Runs/2026-12-10_fusion_test_colab"
FUT = f"{FUT_DIR}/outputs/20261212T053131898179Z"  # held-out run of the fusion heads, 12 Dec (never *_predictions.csv)
FCL = "Runs/2026-12-10_fusion_class_colab/outputs/colab_run_2026-12-10/unzipped/20261210T102109270089Z"  # 10 Dec class-task fusion (validation scores only)

SRC = {
    # round 1 (test)
    "r1_trees_json": "Runs/2026-11-21_week9_maruccia/cell_D_frozen_test_v1/metrics.json",
    "r1_neural_csv": "Runs/2026-11-21_cell_D_neural/metrics.csv",
    "r1_hand_csv": "Runs/2026-11-21_handwritten_nn/outputs/heldout_scores.csv",
    "r1_tabpfn_csv": "Runs/2026-11-26_tabpfn_v2/outputs/metrics.csv",
    "r1_tabpfn_ci": "Runs/2026-11-26_tabpfn_v2/outputs/bootstrap/metric_ci.csv",
    "r1_tabpfn_wide": "Runs/2026-11-26_tabpfn_v2/outputs/comparison_wide.csv",
    "r1_handwritten_results_md": "Runs/2026-11-21_handwritten_nn/RESULTS.md",
    # rounds 2+3 (test, 1 Dec 2026)
    "t_metrics": f"{T_DIR}/metrics_by_model.csv",
    "t_paired": f"{T_DIR}/paired_differences.csv",
    "t_bootstrap": f"{T_DIR}/bootstrap_summary.json",
    "t_review_md": "Reviews/2026-12-01_claude_round2_round3_test_results.md",
    "t_plan": "Policies/round2_round3_test_plan_v1.json",
    # validation dry run of the same scoring pipeline (validation partition only)
    "v_metrics": f"{V_DIR}/metrics_by_model.csv",
    "v_paired": f"{V_DIR}/paired_differences.csv",
    # Week 11 (validation only)
    "lb1_scores": f"{LB1}/validation_scores.csv",
    "lb1_paired": f"{LB1}/paired_validation_log_loss.csv",
    "lb1_settings": f"{LB1}/settings.json",
    "lb2_scores": f"{LB2}/validation_scores.csv",
    "lb2_paired": f"{LB2}/paired_validation_log_loss.csv",
    "lb2_settings": f"{LB2}/settings.json",
    "fus_scores": f"{FUS}/validation_scores.csv",
    "fus_mlp_mean": f"{FUS}/mlp_mean_seed_scores.csv",
    "fus_paired": f"{FUS}/paired_cluster_bootstrap.csv",
    "fus_settings": f"{FUS}/settings.json",
    # catalogue ablation, mean class (validation only)
    "abl_verdict": f"{ABL}/verdict_mean_class.csv",
    "abl_gate": f"{ABL}/reproduction_gate.csv",
    "abl_const": f"{ABL}/constant_baseline.csv",
    "abl_paired": f"{ABL}/paired_differences.csv",
    "abl_agg": f"{ABL}/aggregated_metrics.csv",
    # catalogue ablation, presence and binary class (validation only; plan revision 4)
    "abl2_verdict": f"{ABL2}/verdict_presence.csv",
    "abl2_gate": f"{ABL2}/reproduction_gate.csv",
    "abl2_const": f"{ABL2}/constant_baseline.csv",
    "abl2_paired": f"{ABL2}/paired_differences.csv",
    "abl2_agg": f"{ABL2}/aggregated_metrics.csv",
    "abl2_run_record": f"{ABL2}/run_record.json",
    "abl2_plan_json": f"{ABL2}/plan.json",
    "abl2_plan_md": f"{ABL2_DIR}/outputs/colab_run_2026-12-09/PLAN_as_run_revision4.md",  # as-run copy (revision 4, from commit b1dc02d4); only its SHA-256 is read
    # catalogue ablation on the TEST partition (post-test, exploratory; 10 Dec). test_predictions.csv.gz is never read (see DENY).
    "abt_complete": f"{ABT}/COMPLETE.json",
    "abt_analysis": f"{ABT}/analysis.json",  # read for the analysis settings and for its SHA-256
    "abt_receipt": f"{ABT}/receipt.json",  # read for partition and for its SHA-256
    "abt_agg": f"{ABT}/aggregated_metrics.csv",
    "abt_paired": f"{ABT}/paired_differences.csv",
    "abt_verdict": f"{ABT}/group_verdicts.csv",
    "abt_gate": f"{ABT}/validation_reproduction_gate.csv",
    "abt_reload": f"{ABT}/reload_check.csv",
    "abt_fitmeta": f"{ABT}/fit_metadata.csv",  # feature lists of the fits (cross-check against plan.json)
    "abt_readme": f"{ABT_DIR}/README.md",  # prose of the run package; read only for a cross-check of the cohort counts
    "abt_metrics_code": f"{ABT_DIR}/code/abl_metrics_mc.py",  # mean-class metric definitions; read only to check the definition of r2_vs_constant the derived constant relies on
    # image + catalogue fusion heads on the TEST partition (post-test, exploratory; 12 Dec). *_predictions.csv is never read (see DENY).
    "fut_settings": f"{FUT}/settings.json",
    "fut_presence_scores": f"{FUT}/test/presence_scores.csv",
    "fut_presence_seeds": f"{FUT}/test/presence_seed_summary.csv",
    "fut_presence_paired": f"{FUT}/test/presence_paired_skyblock.csv",
    "fut_binary_class_scores": f"{FUT}/test/binary_class_scores.csv",
    "fut_binary_class_seeds": f"{FUT}/test/binary_class_seed_summary.csv",
    "fut_binary_class_paired": f"{FUT}/test/binary_class_paired_skyblock.csv",
    "fut_mean_class_scores": f"{FUT}/test/mean_class_scores.csv",
    "fut_mean_class_seeds": f"{FUT}/test/mean_class_seed_summary.csv",
    "fut_mean_class_paired": f"{FUT}/test/mean_class_paired_skyblock.csv",
    "fut_readme": f"{FUT_DIR}/README.md",  # prose of the run package; read only for cross-checks (cohort, seeds, draws, block size, replay limit)
    # read only for cross-checks, never plotted: the validation scores of the same run, and the original validation scores of the same heads
    "fut_presence_val": f"{FUT}/validation/presence_scores.csv",
    "fut_binary_class_val": f"{FUT}/validation/binary_class_scores.csv",
    "fut_mean_class_val": f"{FUT}/validation/mean_class_scores.csv",
    "fcl_binary_scores": f"{FCL}/binary_class/validation_scores.csv",
    "fcl_binary_mlp_mean": f"{FCL}/binary_class/mlp_mean_seed_scores.csv",
    "fcl_mean_scores": f"{FCL}/mean_class/validation_scores.csv",
    "fcl_mean_mlp_mean": f"{FCL}/mean_class/mlp_mean_seed_scores.csv",
}

# Anything that looks like per-clump test data, held-out partition data or a prediction file is refused.
DENY = re.compile(
    r"(_test|_heldout)\.csv$|/preds|predictions|/export/|/s3_image/|/s4_|x_test|y_test|ids_test|test_buffer|\.npz$|\.npy$|\.pt$",
    re.I,
)

# --------------------------------------------------------------------------------------------------------------
# Model families: fixed order, fixed colours (colour follows the entity). The 9th family is grey with a diamond.
# --------------------------------------------------------------------------------------------------------------
INK = "#191919"
MUTED = "#666666"
GRID = "#e4e4e4"
SPINE = "#c8c8c8"
FAMILIES = [
    ("LightGBM", "#257de0", "o"),
    ("Random forest", "#f47230", "o"),
    ("TabPFN v2", "#00b894", "o"),
    ("Catalogue neural net", "#f2a600", "o"),
    ("Hand-written net", "#ee7fac", "o"),
    ("Linear (logistic / L2)", "#008a17", "o"),
    ("ConvNeXt-Tiny allsub probe", "#6a4ce2", "o"),
    ("ResNet-18 allsub probe", "#ec4647", "o"),
    ("Brightness control", "#8a8a8a", "D"),
]
FAM_ORDER = [f[0] for f in FAMILIES]
FAM_STYLE = {f[0]: (f[1], f[2]) for f in FAMILIES}
FAM_SHORT = {
    "LightGBM": "LightGBM",
    "Random forest": "Random forest",
    "TabPFN v2": "TabPFN v2",
    "Catalogue neural net": "Catalogue neural net",
    "Hand-written net": "Hand-written net",
    "Linear (logistic / L2)": "Linear (logistic / L2)",
    "ConvNeXt-Tiny allsub probe": "ConvNeXt allsub probe",
    "ResNet-18 allsub probe": "ResNet-18 allsub probe",
    "Brightness control": "Brightness control",
}
CONST_NAME = "Constant (base rate)"

EV_R1 = "round 1 test, cell D buffer 0"
EV_B = "rounds 2+3 test, sample B"
EV_A = "rounds 2+3 test, sample A"

COLUMNS = ["section", "evaluation_set", "split", "task", "metric", "model", "sample", "value", "ci_lo", "ci_hi",
           "source_file", "source_key", "note", "n_rows", "cohort", "role"]

# --------------------------------------------------------------------------------------------------------------
# Reading helpers (the only way the script touches the repository)
# --------------------------------------------------------------------------------------------------------------
CHECKS = []  # (ok, name, detail)
INFO = []  # (name, detail): informational differences, listed in the report but not counted as checks or mismatches


def check(ok, name, detail=""):
    CHECKS.append((bool(ok), name, detail))
    return bool(ok)


def info(name, detail=""):
    INFO.append((name, detail))


def _path(key):
    rel = SRC[key]
    assert not DENY.search(rel), f"refusing to read a denied path: {rel}"
    p = ROOT / rel
    assert p.exists(), f"expected source file is missing: {rel}"
    return p


def read_csv(key, **kw):
    return pd.read_csv(_path(key), **kw)


def read_json(key):
    return json.loads(_path(key).read_text(encoding="utf-8"))


def read_text(key):
    return _path(key).read_text(encoding="utf-8")


def sha256_of(key):
    return hashlib.sha256(_path(key).read_bytes()).hexdigest()


def one(df, **conds):
    """Exactly one row of df matching all conditions."""
    q = df
    for k, v in conds.items():
        q = q[q[k] == v]
    assert len(q) == 1, f"expected exactly 1 row for {conds}, found {len(q)}"
    return q.iloc[0]


def close(a, b, tol=1e-8):
    return abs(float(a) - float(b)) <= tol


def isnum(x):
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def add(rows, section, evalset, split, task, metric, model, sample, value, lo, hi, src, key, note="", n=None,
        cohort="", role="model"):
    rows.append(dict(section=section, evaluation_set=evalset, split=split, task=task, metric=metric, model=model,
                     sample=sample, value=float(value) if isnum(value) else np.nan,
                     ci_lo=float(lo) if isnum(lo) else np.nan, ci_hi=float(hi) if isnum(hi) else np.nan,
                     source_file=SRC[src] if src in SRC else src, source_key=key, note=note,
                     n_rows=int(n) if isnum(n) else np.nan, cohort=cohort, role=role))


# --------------------------------------------------------------------------------------------------------------
# Round 1 (test): cell D, buffer 0
# --------------------------------------------------------------------------------------------------------------
R1_TASKS = [  # (csv task, source task name in the round-1 files, main metric)
    ("presence", "presence", "log_loss"),
    ("binary_class", "classification", "log_loss"),
    ("mean_class", "regression", "rmse"),
]
R1_MODELS = [  # (family, id in the TabPFN bootstrap / comparison files)
    ("LightGBM", "lightgbm"),
    ("Random forest", "random_forest"),
    ("TabPFN v2", "tabpfn_v2"),
    ("Catalogue neural net", "neural"),
    ("Hand-written net", "handwritten_final"),
    ("Linear (logistic / L2)", "linear"),
]
NEURAL_SEEDS = ["neural_42", "neural_17", "neural_103"]
TREE_ID = {"LightGBM": "lightgbm", "Random forest": "random_forest"}


def collect_round1(rows):
    trees = read_json("r1_trees_json")["models"]
    neural = read_csv("r1_neural_csv")
    hand = read_csv("r1_hand_csv")
    tab = read_csv("r1_tabpfn_csv", dtype={"seed": str})
    ci = read_csv("r1_tabpfn_ci")
    ci = ci[ci["level"] == "cluster"]
    wide = read_csv("r1_tabpfn_wide")

    def ci_of(task_src, metric, mid):
        r = one(ci, task=task_src, metric=metric, model=mid)
        return r["point"], r["ci_lo"], r["ci_hi"]

    for task, tsrc, metric in R1_TASKS:
        n_test = one(tab, task=tsrc, split="test", model="constant")["n"]
        for fam, mid in R1_MODELS:
            if fam == "Hand-written net" and task == "binary_class":
                continue  # the hand-written networks exist for presence and mean class only
            note = ""
            if fam in TREE_ID:
                if metric == "rmse":
                    val = trees[f"regression_{mid}"]["test"]["rmse"]
                    src, key = "r1_trees_json", f"models.regression_{mid}.test.rmse"
                    alt = one(neural, task="regression", split="test", model=mid)["RMSE"]
                    check(close(val, alt), f"round 1 {mid} RMSE: metrics.json vs neural metrics.csv", f"{val:.10f} vs {alt:.10f}")
                else:
                    r = one(neural, task=tsrc, split="test", model=mid)
                    val = r["log_loss"]
                    src, key = "r1_neural_csv", f"task={tsrc},split=test,model={mid} -> log_loss"
                    note = ("metrics.json (week-9 frozen test run) carries accuracy/F1 only; log loss is from the neural run's "
                            "metrics.csv, which re-scored the same frozen tree predictions (TabPFN bootstrap checks.json: max abs diff 0.0)")
            elif fam == "TabPFN v2":
                r = one(tab, task=tsrc, split="test", model="tabpfn_v2", seed="mean")
                val = r[metric]
                src, key = "r1_tabpfn_csv", f"task={tsrc},split=test,model=tabpfn_v2,seed=mean -> {metric}"
                note = "mean of 3 seeds (42, 17, 103)"
            elif fam == "Catalogue neural net":
                col = "log_loss" if metric == "log_loss" else "RMSE"
                vals = [one(neural, task=tsrc, split="test", model=s)[col] for s in NEURAL_SEEDS]
                val = float(np.mean(vals))
                src, key = "r1_neural_csv", f"task={tsrc},split=test,model in {NEURAL_SEEDS} -> {col}, mean of the three rows"
                note = f"mean of 3 seeds (42, 17, 103); seed range {min(vals):.4f} to {max(vals):.4f}"
            elif fam == "Hand-written net":
                r = one(hand, task="presence" if task == "presence" else "regression", split="test", version="final")
                val = r["log_loss"] if metric == "log_loss" else r["rmse"]
                src, key = "r1_hand_csv", f"task={r['task']},split=test,version=final -> {'log_loss' if metric == 'log_loss' else 'rmse'}"
                note = "final version (presence v2, mean class v3); weights written by reasoning, no gradient training"
            else:  # linear
                col = "log_loss" if metric == "log_loss" else "RMSE"
                val = one(neural, task=tsrc, split="test", model="linear")[col]
                src, key = "r1_neural_csv", f"task={tsrc},split=test,model=linear -> {col}"
                note = "round-1 comparator: logistic regression with C=1e6 (effectively unregularised), sigmoid-link for mean class"
            pt, lo, hi = ci_of(tsrc, metric, mid)
            check(close(val, pt, 1e-8), f"round 1 {fam} {task}: value vs bootstrap metric_ci point", f"{val:.10f} vs {pt:.10f}")
            add(rows, "1_headline_test", EV_R1, "test", task, metric, fam, "cell D (buffer 0)", val, lo, hi, src, key,
                note=(note + "; " if note else "") + "95% CI: cluster bootstrap (B=10,000) from Runs/2026-11-26_tabpfn_v2/outputs/bootstrap/metric_ci.csv",
                n=n_test, cohort="cell D test, labels v3.1")
        # constant baseline (train rate / train mean)
        r = one(tab, task=tsrc, split="test", model="constant")
        cval = r[metric]
        pt, lo, hi = ci_of(tsrc, metric, "constant")
        check(close(cval, pt), f"round 1 constant {task}: metrics.csv vs metric_ci", f"{cval:.10f} vs {pt:.10f}")
        if task in ("presence", "mean_class"):
            h = one(hand, task="presence" if task == "presence" else "regression", split="test", version="const_train")
            hv = h["log_loss"] if task == "presence" else h["rmse"]
            check(close(cval, hv), f"round 1 constant {task}: TabPFN metrics.csv vs hand-written heldout_scores.csv", f"{cval:.10f} vs {hv:.10f}")
        add(rows, "1_headline_test", EV_R1, "test", task, metric, CONST_NAME, "cell D (buffer 0)", cval, lo, hi, "r1_tabpfn_csv",
            f"task={tsrc},split=test,model=constant -> {metric}",
            note="constant prediction = training base rate (presence, binary class) or training mean (mean class); "
                 "95% CI: cluster bootstrap from metric_ci.csv", n=n_test, cohort="cell D test, labels v3.1", role="constant_baseline")

    # AUC / AP (extra rows for the table page)
    for task, tsrc, _ in R1_TASKS[:2]:
        for fam, mid in R1_MODELS:
            if fam == "Hand-written net" and task == "binary_class":
                continue
            w = one(wide, task=tsrc, split="test", model=mid)
            n_test = one(tab, task=tsrc, split="test", model="constant")["n"]
            for metric in ("roc_auc", "average_precision"):
                pt, lo, hi = ci_of(tsrc, metric, mid)
                check(close(w[metric], pt), f"round 1 {fam} {task} {metric}: comparison_wide vs metric_ci", f"{w[metric]:.10f} vs {pt:.10f}")
                add(rows, "1_headline_test_auc_ap", EV_R1, "test", task, metric, fam, "cell D (buffer 0)", w[metric], lo, hi,
                    "r1_tabpfn_wide", f"task={tsrc},split=test,model={mid} -> {metric}",
                    note="higher is better; 95% CI: cluster bootstrap from metric_ci.csv" + ("; mean of 3 seeds" if mid in ("neural", "tabpfn_v2") else ""),
                    n=n_test, cohort="cell D test, labels v3.1")
    # cross-check AP of the trees / neural / hand-written against their own files
    for task, tsrc in (("presence", "presence"), ("binary_class", "classification")):
        for mid in ("lightgbm", "random_forest", "linear"):
            a = one(neural, task=tsrc, split="test", model=mid)["AP"]
            b = one(wide, task=tsrc, split="test", model=mid)["average_precision"]
            check(close(a, b), f"round 1 {mid} {task} AP: neural metrics.csv vs comparison_wide", f"{a:.10f} vs {b:.10f}")
        a = float(np.mean([one(neural, task=tsrc, split="test", model=s)["AP"] for s in NEURAL_SEEDS]))
        b = one(wide, task=tsrc, split="test", model="neural")["average_precision"]
        check(close(a, b), f"round 1 neural {task} AP: mean of seeds vs comparison_wide", f"{a:.10f} vs {b:.10f}")
    a = one(hand, task="presence", split="test", version="final")["ap"]
    b = one(wide, task="presence", split="test", model="handwritten_final")["average_precision"]
    check(close(a, b), "round 1 hand-written presence AP: heldout_scores vs comparison_wide", f"{a:.10f} vs {b:.10f}")


# --------------------------------------------------------------------------------------------------------------
# Rounds 2+3 (test, one-shot run of 1 Dec 2026)
# --------------------------------------------------------------------------------------------------------------
R23_FAMS = ["LightGBM", "Random forest", "Linear (logistic / L2)", "ConvNeXt-Tiny allsub probe",
            "ResNet-18 allsub probe", "Brightness control"]


def r23_spec(fam, task, S):
    """(round, cohort, model id, note) of a family in the rounds 2+3 test metrics, or None if not run."""
    mean = task == "mean_class"
    if fam == "LightGBM":
        if mean:
            return 2, f"shared_{S}", "cat2:lightgbm", "round-2 regressor (labels v3.1; round 3 fitted no catalogue mean-class model, per the plan)"
        return 3, "shared", "cat3:lgbm_logloss_optimal", "round 3, log-loss-optimal LightGBM (the C1 comparator); mean of 3 seeds"
    if fam == "Random forest":
        if mean:
            return 2, f"shared_{S}", "cat2:random_forest", "round-2 regressor (labels v3.1; round 3 fitted no catalogue mean-class model, per the plan)"
        return 3, "shared", "cat3:rf_logloss_optimal", "round 3, log-loss-optimal random forest; mean of 3 seeds"
    if fam == "Linear (logistic / L2)":
        if mean:
            return None
        return 3, "shared", "cat3:linear_l2_missing_ind", "round 3, L2 logistic regression with missingness indicators"
    cohort = "own_image" if mean else "shared"
    if fam == "ConvNeXt-Tiny allsub probe":
        return 3, cohort, "img3:allsub__gray__convnext_tiny__field_target", "round 3 primary image probe (field + target, background-subtracted, frozen ImageNet features); C1/C2 first model"
    if fam == "ResNet-18 allsub probe":
        return 3, cohort, "img3:allsub__gray__resnet18__field_target", "round 3 image probe (field + target, background-subtracted); ResNet-18 frozen, unpatched (user decision 2026-11-30)"
    if fam == "Brightness control":
        return 3, cohort, "img3:ctrl_bright_ell__allsub", "round 3 brightness-only control in the target ellipse, background-subtracted (the C2 control)"
    raise KeyError(fam)


def collect_tests(rows):
    mbm = read_csv("t_metrics")
    assert set(mbm["partition"]) == {"test"}, "t_metrics must be the test-partition metrics file"
    boot = read_json("t_bootstrap")
    consts = boot["constants"]
    n_boot = boot["n_boot"]
    cohorts = boot["cohorts"]
    task_src = {"presence": "presence", "binary_class": "binary_class", "mean_class": "mean_class"}
    metric_of = {"presence": "log_loss", "binary_class": "log_loss", "mean_class": "rmse"}

    for S, EV in (("B", EV_B), ("A", EV_A)):
        for task in ("presence", "binary_class", "mean_class"):
            metric = metric_of[task]
            for fam in R23_FAMS:
                sp = r23_spec(fam, task, S)
                if sp is None:
                    continue
                rnd, cohort, mid, note = sp
                r = one(mbm, round=rnd, cohort=cohort, sample=S, task=task, model=mid, metric=metric)
                add(rows, "1_headline_test", EV, "test", task, metric, fam, S, r["value"], r["lo_cluster"], r["hi_cluster"], "t_metrics",
                    f"round={rnd},cohort={cohort},sample={S},task={task},model={mid},metric={metric} -> value,lo_cluster,hi_cluster",
                    note=f"source id {mid}; {note}; 95% CI: cluster bootstrap (2,000 replicates)", n=r["n"], cohort=f"{cohort} (round {rnd}), {int(r['n_clusters'])} clusters")
            ccohort = "own_image" if task == "mean_class" else "shared"
            c = one(mbm, round=3, cohort=ccohort, sample=S, task=task, model="constant", metric=metric)
            cnote = "constant prediction = shared-train base rate / mean " + f"{consts[f'{S}/{task}']:.4f} (bootstrap_summary.json constants[{S}/{task}])"
            if task == "mean_class":
                cnote += ("; the metrics file gives a constant only for the image cohort, not for the 648-clump shared cohort "
                          "used for the round-2 catalogue regressors")
            add(rows, "1_headline_test", EV, "test", task, metric, CONST_NAME, S, c["value"], c["lo_cluster"], c["hi_cluster"], "t_metrics",
                f"round=3,cohort={ccohort},sample={S},task={task},model=constant,metric={metric} -> value,lo_cluster,hi_cluster",
                note=cnote, n=c["n"], cohort=f"{ccohort} (round 3), {int(c['n_clusters'])} clusters", role="constant_baseline")
            # cohort sizes recorded by the bootstrap summary must agree with the metrics file
            ck = cohorts[f"r3/{S}/{task}/{ccohort}"]
            check(ck["n"] == c["n"] and ck["n_clusters"] == c["n_clusters"], f"bootstrap_summary cohort size r3/{S}/{task}/{ccohort}",
                  f"summary {ck['n']}/{ck['n_clusters']} vs metrics {c['n']}/{c['n_clusters']}")
        # AUC / AP of every plotted model (presence and binary class; mean class has no AUC/AP)
        for task in ("presence", "binary_class"):
            for fam in R23_FAMS:
                rnd, cohort, mid, note = r23_spec(fam, task, S)
                for metric in ("roc_auc", "average_precision"):
                    r = one(mbm, round=rnd, cohort=cohort, sample=S, task=task, model=mid, metric=metric)
                    add(rows, "1_headline_test_auc_ap", EV, "test", task, metric, fam, S, r["value"], r["lo_cluster"], r["hi_cluster"], "t_metrics",
                        f"round={rnd},cohort={cohort},sample={S},task={task},model={mid},metric={metric} -> value,lo_cluster,hi_cluster",
                        note=f"source id {mid}; higher is better; 95% CI: cluster bootstrap", n=r["n"], cohort=f"{cohort} (round {rnd})")
    return mbm, boot


# --------------------------------------------------------------------------------------------------------------
# Paired comparisons C1, C2, C3 (1 Dec test run) and the C3 validation side
# --------------------------------------------------------------------------------------------------------------
ID_SHORT = {
    "img3:allsub__gray__convnext_tiny__field_target": "ConvNeXt allsub",
    "cat3:lgbm_logloss_optimal": "LightGBM (log-loss-opt.)",
    "img3:ctrl_bright_ell__allsub": "brightness allsub",
    "img3:ctrl_bright_ell__v1": "brightness v1",
    "img3:ctrl_bright_ell__nosub": "brightness nosub",
}


def collect_paired(rows, mbm, boot):
    pt = read_csv("t_paired")
    assert set(pt["partition"]) == {"test"}
    pv = read_csv("v_paired")
    assert set(pv["partition"]) == {"validation"}, "validation reference table must be the validation partition"
    check(sha256_of("v_paired") == boot["_meta"]["input_sha256"]["validation_results"],
          "validation dry-run paired_differences.csv hash equals the hash recorded in bootstrap_summary.json",
          sha256_of("v_paired")[:16])
    mt = read_csv("v_metrics")
    assert set(mt["partition"]) == {"validation"}

    sel = pt[pt["comparison"].isin(["C1", "C2", "C3"]) & (pt["is_main_metric"] == True) & (pt["tier"] == "primary")]  # noqa: E712
    counts = sel.groupby("comparison").size().to_dict()
    check(counts == {"C1": 4, "C2": 6, "C3": 8}, "paired_differences.csv: expected rows per comparison (C1 4, C2 6, C3 8)", str(counts))

    for _, r in sel.sort_values(["comparison", "sample", "task", "first", "second"]).iterrows():
        S = r["sample"]
        a, b = ID_SHORT[r["first"]], ID_SHORT[r["second"]]
        label = f"{r['comparison']}: {a} − {b}"
        # cross-check point values against metrics_by_model.csv
        for which in ("first", "second"):
            mid = r[which]
            m = mbm[(mbm["round"] == 3) & (mbm["cohort"] == r["cohort"]) & (mbm["sample"] == S) & (mbm["task"] == r["task"])
                    & (mbm["model"] == mid) & (mbm["metric"] == r["metric"])]
            check(len(m) == 1 and close(m.iloc[0]["value"], r[f"point_{which}"], 1e-6),
                  f"{r['comparison']} {S} {r['task']}: point of {mid} equals metrics_by_model.csv", f"{r[f'point_{which}']:.6f}")
        ck = boot["cohorts"][f"r3/{S}/{r['task']}/{r['cohort']}"]
        check(ck["n"] == r["n"] and ck["n_clusters"] == r["n_clusters"], f"{r['comparison']} {S} {r['task']}: cohort size vs bootstrap_summary", f"{r['n']}/{r['n_clusters']}")
        note = (f"{r['comparison']}; first {r['point_first']:.4f}, second {r['point_second']:.4f}; excludes 0: {bool(r['excludes_zero_cluster'])}; "
                f"paired cluster bootstrap, {int(r['n_boot'])} replicates, 95% percentile; negative favours the first model; "
                f"source model ids {r['first']} / {r['second']}")
        add(rows, "2_paired_test", f"rounds 2+3 test, sample {S}", "test", r["task"], r["metric"], label, S, r["diff_point"], r["lo_cluster"], r["hi_cluster"],
            "t_paired", f"comparison={r['comparison']},sample={S},task={r['task']},cohort={r['cohort']},first={r['first']},second={r['second']},"
                        f"metric={r['metric']} -> diff_point,lo_cluster,hi_cluster", note=note, n=r["n"],
            cohort=f"{r['cohort']} (round 3), {int(r['n_clusters'])} clusters", role="paired_diff")
        if r["comparison"] == "C3":
            v = pv[(pv["comparison"] == "C3") & (pv["sample"] == S) & (pv["task"] == r["task"]) & (pv["first"] == r["first"])
                   & (pv["second"] == r["second"]) & (pv["metric"] == r["metric"]) & (pv["round"] == 3)]
            assert len(v) == 1, f"expected one validation C3 row for {S}, {r['first']}, {r['second']}"
            v = v.iloc[0]
            vnote = (f"C3 validation side (dry run of the scoring pipeline, validation partition); first {v['point_first']:.4f}, second {v['point_second']:.4f}; "
                     f"excludes 0: {bool(v['excludes_zero_cluster'])}; paired cluster bootstrap, {int(v['n_boot'])} replicates; negative favours the first model")
            add(rows, "2_paired_c3_validation", f"validation (dry run), sample {S}", "validation", v["task"], v["metric"], label, S, v["diff_point"],
                v["lo_cluster"], v["hi_cluster"], "v_paired",
                f"comparison=C3,sample={S},task={v['task']},cohort={v['cohort']},first={v['first']},second={v['second']},metric={v['metric']} -> diff_point,lo_cluster,hi_cluster",
                note=vnote, n=v["n"], cohort=f"{v['cohort']} (round 3), {int(v['n_clusters'])} clusters", role="paired_diff")
    return pt, pv


# --------------------------------------------------------------------------------------------------------------
# Week 11 (validation only)
# --------------------------------------------------------------------------------------------------------------
W11_EV_LB = {1: "Week 11 last-block attempt 1 (6 Dec, head-objective bug), validation only",
             2: "Week 11 last-block attempt 2 (7 Dec, corrected), validation only"}
W11_EV_FUS = "Week 11 fusion (6 Dec), validation only"
W11_EV_REF = "Week 11 references, validation only"
ARM_LABEL = {"frozen": "frozen head", "head_only": "head only", "fine_tune_A": "fine-tune A", "fine_tune_B": "fine-tune B"}


def _rate(x):
    return f"{x:.0e}".replace("e-0", "e-")


def collect_week11(rows):
    fus_set = read_json("fus_settings")
    n_val = fus_set["n_validation"]
    lb_sets = {1: read_json("lb1_settings"), 2: read_json("lb2_settings")}
    for att, (sc, pp) in {1: ("lb1_scores", "lb1_paired"), 2: ("lb2_scores", "lb2_paired")}.items():
        sc_df, pp_df = read_csv(sc), read_csv(pp)
        st = lb_sets[att]
        rates = dict(st["block_rates"])
        frozen_ll = one(sc_df, arm="frozen")["log_loss"]
        maxdiff = max(abs(one(sc_df, arm=a)["log_loss"] - frozen_ll) for a in ("head_only", "fine_tune_A", "fine_tune_B"))
        for arm in ("frozen", "head_only", "fine_tune_A", "fine_tune_B"):
            r = one(sc_df, arm=arm)
            lab = ARM_LABEL[arm] + (f" (block lr {_rate(rates[arm])})" if arm.startswith("fine_tune") else "")
            if att == 1:
                note = (f"attempt 1; head lr {st['head_rate']}, AdamW weight decay {st['weight_decay']} on all parameters (head objective differs from the saved head, "
                        f"see the 7 Dec review); every arm equals the frozen head within {maxdiff:.0e}")
            else:
                note = (f"attempt 2; head lr {st['head_rate']}, head weight decay {st['head_weight_decay']}, block weight decay {st['block_weight_decay']}, "
                        f"selected penalty {st['selected_penalty']}")
            if arm.startswith("fine_tune"):
                note += f"; block lr {rates[arm]}"
            add(rows, "3_week11_last_block", W11_EV_LB[att], "validation", "presence", "log_loss", lab, "B", r["log_loss"], np.nan, np.nan, sc,
                f"arm={arm} -> log_loss", note=note + "; no interval for the level in the source (paired differences below)",
                n=n_val, cohort="shared validation clumps (sample B), labels v3.2")
        for _, r in pp_df.iterrows():
            lab = f"{ARM_LABEL[r['arm']]} − {ARM_LABEL[r['reference']]}"
            add(rows, "3_week11_last_block_paired", W11_EV_LB[att], "validation", "presence", "log_loss", lab, "B", r["delta"], r["lower"], r["upper"], pp,
                f"arm={r['arm']},reference={r['reference']} -> delta,lower,upper",
                note=f"attempt {att}; paired validation log-loss difference (arm minus reference); cluster bootstrap, 2000 draws (notebook cell 24); negative favours the arm",
                n=n_val, cohort="shared validation clumps (sample B), labels v3.2", role="paired_diff")

    # fusion
    fs = read_csv("fus_scores")
    mm = read_csv("fus_mlp_mean")
    pb = read_csv("fus_paired")
    for key, nm in (("image_linear", "Linear head, image only"), ("image_catalogue_linear", "Linear head, image + catalogue")):
        r = one(fs, model=key)
        add(rows, "3_week11_fusion", W11_EV_FUS, "validation", "presence", "log_loss", nm, "B", r["log_loss"], np.nan, np.nan, "fus_scores",
            f"model={key} -> log_loss", note="L2 logistic head (lambda 1) on the frozen 7,680-feature ConvNeXt embedding" + (" joined with the 14 catalogue features" if "catalogue" in key else ""),
            n=n_val, cohort="shared validation clumps (sample B), labels v3.2")
    for key, nm in (("image_mlp_mean_per_seed", "MLP mean of seeds, image only"), ("image_catalogue_mlp_mean_per_seed", "MLP mean of seeds, image + catalogue")):
        r = one(mm, model=key)
        add(rows, "3_week11_fusion", W11_EV_FUS, "validation", "presence", "log_loss", nm, "B", r["mean_log_loss"], np.nan, np.nan, "fus_mlp_mean",
            f"model={key} -> mean_log_loss", note="mean of the three seed scores (42, 17, 103), 16-unit network", n=n_val,
            cohort="shared validation clumps (sample B), labels v3.2")
    for arch in ("image_mlp", "image_catalogue_mlp"):
        for sd in fus_set["seeds"]:
            key = f"{arch}_s{sd}"
            r = one(fs, model=key)
            nm = f"MLP seed {sd}, " + ("image only" if arch == "image_mlp" else "image + catalogue")
            add(rows, "3_week11_fusion", W11_EV_FUS, "validation", "presence", "log_loss", nm, "B", r["log_loss"], np.nan, np.nan, "fus_scores",
                f"model={key} -> log_loss", note="single seed; 16-unit network; best epoch " + str(fus_set["best_epochs"][key.replace("image_mlp", "image").replace("image_catalogue_mlp", "image_catalogue")]),
                n=n_val, cohort="shared validation clumps (sample B), labels v3.2")
    pairs = [
        ("image_catalogue_linear", "image_linear", "Linear: image+cat − image only"),
        ("image_catalogue_mlp_s42", "image_mlp_s42", "MLP s42: image+cat − image only"),
        ("image_catalogue_mlp_s17", "image_mlp_s17", "MLP s17: image+cat − image only"),
        ("image_catalogue_mlp_s103", "image_mlp_s103", "MLP s103: image+cat − image only"),
        ("image_catalogue_linear", "catalogue_lgbm", "Linear image+cat − LightGBM"),
    ]
    for a, b, lab in pairs:
        r = one(pb, model=a, reference=b)
        add(rows, "3_week11_fusion_paired", W11_EV_FUS, "validation", "presence", "log_loss", lab, "B", r["delta"], r["lower"], r["upper"], "fus_paired",
            f"model={a},reference={b} -> delta,lower,upper",
            note=f"paired cluster bootstrap over {fus_set['bootstrap']['clusters']} clusters, {fus_set['bootstrap']['draws']} draws; negative favours the first model",
            n=n_val, cohort="shared validation clumps (sample B), labels v3.2", role="paired_diff")

    # references: LightGBM and the constant on the same 1,809 validation clumps
    lg = one(fs, model="catalogue_lgbm")
    add(rows, "3_week11_reference", W11_EV_REF, "validation", "presence", "log_loss", "LightGBM", "B", lg["log_loss"], np.nan, np.nan, "fus_scores",
        "model=catalogue_lgbm -> log_loss", note="round-3 log-loss-optimal LightGBM (seed 42) saved reference prediction, as bundled with the fusion notebook",
        n=n_val, cohort="shared validation clumps (sample B), labels v3.2", role="reference")
    fz = one(fs, model="frozen_image")
    add(rows, "3_week11_reference", W11_EV_REF, "validation", "presence", "log_loss", "ConvNeXt-Tiny allsub probe", "B", fz["log_loss"], np.nan, np.nan, "fus_scores",
        "model=frozen_image -> log_loss", note="frozen image head on the saved embedding (the 'frozen' baseline of both Week 11 notebooks)",
        n=n_val, cohort="shared validation clumps (sample B), labels v3.2", role="reference")
    mt = read_csv("v_metrics")
    c = one(mt, round=3, cohort="shared", sample="B", task="presence", model="constant", metric="log_loss")
    assert c["n"] == n_val, f"validation constant cohort n {c['n']} differs from the Week 11 n_validation {n_val}"
    l2 = one(mt, round=3, cohort="shared", sample="B", task="presence", model="cat3:lgbm_logloss_optimal", metric="log_loss")
    check(close(l2["value"], lg["log_loss"], 1e-8), "Week 11 LightGBM reference equals the dry-run validation LightGBM (cat3:lgbm_logloss_optimal, shared B)",
          f"{lg['log_loss']:.10f} vs {l2['value']:.10f}")
    cn = one(mt, round=3, cohort="shared", sample="B", task="presence", model="img3:allsub__gray__convnext_tiny__field_target", metric="log_loss")
    check(close(cn["value"], fz["log_loss"], 1e-3), "Week 11 frozen image head vs dry-run validation ConvNeXt allsub (same 1,809 clumps)",
          f"{fz['log_loss']:.6f} vs {cn['value']:.6f}; differ by {abs(cn['value'] - fz['log_loss']):.6f} (not explained in the sources)")
    add(rows, "3_week11_reference", W11_EV_REF, "validation", "presence", "log_loss", CONST_NAME, "B", c["value"], c["lo_cluster"], c["hi_cluster"], "v_metrics",
        "round=3,cohort=shared,sample=B,task=presence,model=constant,metric=log_loss -> value,lo_cluster,hi_cluster",
        note="constant (shared-train base rate) on the same 1,809 validation clumps; from the validation dry run of the 1 Dec scoring pipeline (the Week 11 files carry no constant)",
        n=c["n"], cohort="shared validation clumps (sample B), labels v3.2", role="constant_baseline")


# --------------------------------------------------------------------------------------------------------------
# Catalogue feature ablation, mean class (validation only)
# --------------------------------------------------------------------------------------------------------------
ABL_EV = "catalogue ablation, mean class, validation only (9 Dec)"
ABL_MODELS = [("LightGBM", "lgbm", "lgbm_regressor"), ("Random forest", "rf", "rf_regressor")]
GROUP_LABEL = {
    "G1_sed_bulk": "G1 SED / bulk",
    "G2_luminosity": "G2 luminosity",
    "G3_70um": "G3 70 µm",
    "G4_cold_dust": "G4 cold dust",
}


def collect_ablation(rows):
    vd = read_csv("abl_verdict")
    ap = read_csv("abl_paired")
    agg = read_csv("abl_agg")
    const = read_csv("abl_const")
    gate = read_csv("abl_gate")
    assert len(const) == 1
    n_val = int(const.iloc[0]["n_validation"])
    assert len(vd) == 4, "expected four feature groups G1-G4"
    for _, g in vd.iterrows():
        grp = g["group"]
        for fam, short, mid in ABL_MODELS:
            q = ap[(ap["scheme"] == "block") & (ap["model"] == mid) & (ap["feature_set"] == g["feature_set"]) & (ap["aggregation"] == "mean3")
                   & (ap["metric"] == "rmse") & (ap["kind"] == "leave_one_group_out")]
            assert len(q) == 1, f"paired_differences.csv: expected one block/mean3/rmse row for {mid} {g['feature_set']}"
            q = q.iloc[0]
            check(close(q["delta"], g[f"{short}_delta"], 1e-9) and close(q["lo"], g[f"{short}_block_lo"], 1e-9) and close(q["hi"], g[f"{short}_block_hi"], 1e-9),
                  f"ablation {grp} {fam}: verdict_mean_class.csv equals paired_differences.csv (block, mean3, rmse)",
                  f"{g[f'{short}_delta']:.6f} [{g[f'{short}_block_lo']:.6f}, {g[f'{short}_block_hi']:.6f}]")
            add(rows, "4_ablation_mean_class", ABL_EV, "validation", "mean_class", "delta_rmse", fam, "B", g[f"{short}_delta"], g[f"{short}_block_lo"], g[f"{short}_block_hi"],
                "abl_verdict", f"group={grp} -> {short}_delta,{short}_block_lo,{short}_block_hi",
                note=f"remove {GROUP_LABEL[grp]} ({g['features']}); RMSE with the group removed minus full 14-feature RMSE (3-seed mean); positive: worse without the group; "
                     f"95% CI: 0.5 degree sky-block paired bootstrap ({int(q['n_groups'])} blocks, {int(q['n_boot'])} draws); component-cluster 95% "
                     f"[{g[f'{short}_component_lo']:.4f}, {g[f'{short}_component_hi']:.4f}] (secondary)",
                n=n_val, cohort="sample B validation clumps, round-2 mean-class inputs")
        add(rows, "4_ablation_mean_class", ABL_EV, "validation", "mean_class", "verdict", "both models", "B", np.nan, np.nan, np.nan, "abl_verdict",
            f"group={grp} -> verdict", note=g["verdict"], n=n_val, cohort=f"{GROUP_LABEL[grp]}: {g['features']}", role="verdict")
        # RMSE levels with the group removed
        for fam, short, mid in ABL_MODELS:
            a = agg[(agg["feature_set"] == g["feature_set"]) & (agg["model"] == mid) & (agg["aggregation"] == "mean3")]
            f_ = agg[(agg["feature_set"] == "full") & (agg["model"] == mid) & (agg["aggregation"] == "mean3")]
            assert len(a) == 1 and len(f_) == 1
            check(close(a.iloc[0]["rmse"] - f_.iloc[0]["rmse"], g[f"{short}_delta"], 1e-8),
                  f"ablation {grp} {fam}: aggregated_metrics RMSE difference equals verdict delta",
                  f"{a.iloc[0]['rmse'] - f_.iloc[0]['rmse']:.8f} vs {g[f'{short}_delta']:.8f}")
            add(rows, "4_ablation_mean_class_rmse_levels", ABL_EV, "validation", "mean_class", "rmse", fam, "B", a.iloc[0]["rmse"], np.nan, np.nan, "abl_agg",
                f"feature_set={g['feature_set']},model={mid},aggregation=mean3 -> rmse", note=f"RMSE with {GROUP_LABEL[grp]} removed (3-seed mean)",
                n=n_val, cohort="sample B validation clumps, round-2 mean-class inputs")
    for fam, short, mid in ABL_MODELS:
        f_ = one(agg[agg["aggregation"] == "mean3"], feature_set="full", model=mid)
        add(rows, "4_ablation_mean_class_rmse_levels", ABL_EV, "validation", "mean_class", "rmse", fam, "B", f_["rmse"], np.nan, np.nan, "abl_agg",
            f"feature_set=full,model={mid},aggregation=mean3 -> rmse", note="full 14-feature model (3-seed mean)", n=n_val,
            cohort="sample B validation clumps, round-2 mean-class inputs", role="full_model")
    cr = const.iloc[0]
    add(rows, "4_ablation_mean_class_rmse_levels", ABL_EV, "validation", "mean_class", "rmse", CONST_NAME, "B", cr["rmse"], np.nan, np.nan, "abl_const",
        "constant_baseline.csv -> rmse", note=f"training-mean constant ({cr['train_mean']:.4f}); validation mean {cr['validation_mean']:.4f}", n=n_val,
        cohort="sample B validation clumps, round-2 mean-class inputs", role="constant_baseline")
    for fam, short, mid in ABL_MODELS:
        gr = one(gate, model=mid)
        add(rows, "4_ablation_mean_class_gate", ABL_EV, "validation", "mean_class", "reproduction_abs_diff_rmse", fam, "B", gr["abs_diff"], np.nan, np.nan, "abl_gate",
            f"model={mid} -> abs_diff", note=f"reproduction gate vs round 2 (seed 42): status {gr['status']}, tolerance {gr['tolerance']}, same library versions: {gr['matched_environment']}",
            n=n_val, cohort="sample B validation clumps, round-2 mean-class inputs", role="gate")


# --------------------------------------------------------------------------------------------------------------
# Catalogue feature ablation, presence and binary class (validation only; pre-registered plan revision 4)
# --------------------------------------------------------------------------------------------------------------
ABL2_EV = {"presence": "catalogue ablation, presence, validation only (9 Dec)",
           "binary_class": "catalogue ablation, binary class, validation only, descriptive (9 Dec)"}
ABL2_TASKS = ["presence", "binary_class"]
ABL2_MODELS = [  # (family, model id in the ablation files, column prefix in verdict_presence.csv)
    ("LightGBM", "lgbm_logloss_optimal", "lgbm"),
    ("Linear (logistic / L2)", "linear_l2_missing_ind", "linear"),
    ("Random forest", "rf_logloss_optimal", None),
]
ABL2_DECISION = {"lgbm_logloss_optimal", "linear_l2_missing_ind"}
ABL2_CONTROLS = ["det70_only", "full_minus_G3_plus_det70"]
ABL2_SEC_LOGO = "5_ablation_presence_binary"
ABL2_SEC_LEVELS = "5_ablation_presence_binary_ll_levels"
ABL2_SEC_GATE = "5_ablation_presence_binary_gate"
ABL2_SEC_ONLY = "6_ablation_group_only_70um"
CTRL_LABEL = {"det70_only": "det70 only (0/1: 70 µm flux present)", "full_minus_G3_plus_det70": "full minus G3 plus det70"}


def fset_label(fs):
    """Short label of an ablation feature set."""
    if fs in CTRL_LABEL:
        return CTRL_LABEL[fs]
    if fs.startswith("drop_group_"):
        return f"without {GROUP_LABEL[fs[len('drop_group_'):]]}"
    if fs.startswith("only_group_"):
        return f"{GROUP_LABEL[fs[len('only_group_'):]]} only"
    if fs == "full":
        return "full 14-feature model"
    raise KeyError(fs)


def _abl2_pair(ap, task, mid, fs, kind):
    """The block-scheme (primary) and component-scheme (secondary) log-loss rows (3-seed mean) of one feature set."""
    def pick(scheme):
        q = ap[(ap["scheme"] == scheme) & (ap["task"] == task) & (ap["model"] == mid) & (ap["feature_set"] == fs)
               & (ap["aggregation"] == "mean3") & (ap["metric"] == "log_loss")]
        assert len(q) == 1, f"paired_differences.csv: expected one {scheme}/mean3/log_loss row for {task} {mid} {fs}, found {len(q)}"
        r = q.iloc[0]
        assert r["kind"] == kind and r["reproduction_status"] == "reproduced", (task, mid, fs, r["kind"], r["reproduction_status"])
        return r
    return pick("block"), pick("component")


def collect_ablation2(rows):
    vd = read_csv("abl2_verdict")
    ap = read_csv("abl2_paired")
    agg = read_csv("abl2_agg")
    const = read_csv("abl2_const")
    gate = read_csv("abl2_gate")
    rec = read_json("abl2_run_record")
    plan = read_json("abl2_plan_json")
    assert len(vd) == 4, "expected four feature groups G1-G4 in verdict_presence.csv"
    assert set(ap["task"]) == set(ABL2_TASKS) and set(ap["reproduction_status"]) == {"reproduced"} and set(ap["n_boot"]) == {2000}

    # ---- provenance and scope checks (never a plotted value)
    check(sha256_of("abl2_plan_md") == rec["plan_md_sha256"], "ablation (presence/binary): PLAN.md SHA-256 equals plan_md_sha256 in run_record.json",
          rec["plan_md_sha256"][:16])
    check(sha256_of("abl2_plan_json") == rec["plan_sha256"], "ablation (presence/binary): unzipped plan.json SHA-256 equals plan_sha256 in run_record.json",
          rec["plan_sha256"][:16])
    scope = plan["scope"]
    assert scope["sample"] == "B" and scope["score_on"] == "validation" and scope["fit_on"] == "train" and scope["partitions"] == ["train", "validation"]
    assert scope["descriptive_only_tasks"] == ["binary_class"] and scope["primary_task"] == "presence"
    cell, buf, labv = scope["cell"], scope["buffer_arcmin"], scope["label_version"]
    check(set(plan["decision_rule"]["models"]) == ABL2_DECISION and plan["decision_rule"]["task"] == "presence" and plan["decision_rule"]["primary_scheme"] == "block"
          and plan["decision_rule"]["block_deg"] == 0.5 and plan["decision_rule"]["metric"] == "log_loss",
          "ablation (presence/binary): plan.json decision rule = presence, log loss, block scheme 0.5 degree, models LightGBM and linear", "")
    check(set(rec["models_run"]) == {m[1] for m in ABL2_MODELS} and not rec["smoke"] and rec["n_boot"] == 2000 and not rec["lightgbm_missing"],
          "ablation (presence/binary): run_record.json = full run (3 models, 2,000 replicates, not a smoke run)", "")

    n_val, n_blocks = {}, {}
    for t in ABL2_TASKS:
        ns = agg[agg["task"] == t]["n"].unique()
        assert len(ns) == 1
        n_val[t] = int(ns[0])
        check(n_val[t] == scope["cohort_rows"][t]["validation"], f"ablation {t}: validation clumps in aggregated_metrics.csv equal plan.json cohort_rows", str(n_val[t]))
        bs = ap[(ap["task"] == t) & (ap["scheme"] == "block")]["n_groups"].unique()
        assert len(bs) == 1
        n_blocks[t] = int(bs[0])
    mt = read_csv("v_metrics")
    for t in ABL2_TASKS:
        cr = one(const, task=t)
        c3 = one(mt, round=3, cohort="shared", sample="B", task=t, model="constant", metric="log_loss")
        check(close(cr["log_loss"], c3["value"], 5e-6) and c3["n"] == n_val[t],
              f"ablation {t}: constant log loss equals the validation dry run's shared-B constant (and the same clump count)",
              f"{cr['log_loss']:.8f} vs {c3['value']:.8f}")
        comp = ap[(ap["task"] == t) & (ap["scheme"] == "component")]["n_groups"].unique()
        check(len(comp) == 1 and int(comp[0]) == int(c3["n_clusters"]), f"ablation {t}: number of component clusters equals the dry run's n_clusters",
              f"{comp[0]} vs {int(c3['n_clusters'])}")
    # feature-set definitions of the controls
    fsd = plan["feature_sets"]
    base14 = [c for g in plan["groups"].values() for c in g]
    check(fsd["det70_only"]["columns"] == ["det70"] and plan["det70_definition"].startswith("1.0 if f70_1kpc is observed"),
          "ablation: plan.json defines det70_only as the single column det70 (1 if f70_1kpc is observed)", plan["det70_definition"][:60])
    check(set(fsd["full_minus_G3_plus_det70"]["columns"]) == (set(base14) - set(plan["groups"]["G3_70um"])) | {"det70"},
          "ablation: plan.json defines full_minus_G3_plus_det70 as the 14 features without the G3 columns, plus det70", "")

    def tag(task, mid):
        if task != "presence":
            return "descriptive only (binary class: no verdict is derived)"
        return "decision model of the pre-registered presence rule" if mid in ABL2_DECISION else "descriptive only (the random forest is not a decision model)"

    def blk(r, c, what):
        return (f"{what}; log loss of the set {r['value_set']:.4f} minus full 14-feature model {r['value_full']:.4f} (3-seed mean, validation); positive: worse than "
                f"the full model; 95% CI: 0.5 degree sky-block paired bootstrap ({int(r['n_groups'])} blocks, {int(r['n_boot'])} draws); component-cluster 95% "
                f"[{c['lo']:.4f}, {c['hi']:.4f}] (secondary)")

    def level(task, mid, fs):
        a = agg[(agg["task"] == task) & (agg["model"] == mid) & (agg["feature_set"] == fs) & (agg["aggregation"] == "mean3")]
        assert len(a) == 1, (task, mid, fs)
        return float(a.iloc[0]["log_loss"])

    def add_delta(sec, task, fam, mid, fs, kind, what, role_note):
        r, c = _abl2_pair(ap, task, mid, fs, kind)
        check(close(level(task, mid, fs) - level(task, mid, "full"), r["delta"], 1e-8) and close(level(task, mid, fs), r["value_set"], 1e-8)
              and close(level(task, mid, "full"), r["value_full"], 1e-8),
              f"ablation {task} {fam} {fs}: aggregated_metrics log loss (set minus full) equals paired_differences delta",
              f"{level(task, mid, fs) - level(task, mid, 'full'):.8f} vs {r['delta']:.8f}")
        add(rows, sec, ABL2_EV[task], "validation", task, "delta_log_loss", fam, "B", r["delta"], r["lo"], r["hi"], "abl2_paired",
            f"scheme=block,task={task},model={mid},feature_set={fs},aggregation=mean3,metric=log_loss -> delta,lo,hi",
            note=f"{blk(r, c, what)}; {role_note}", n=n_val[task], cohort=f"sample B validation clumps, cell {cell} buffer {buf}, labels {labv}")

    groups = list(vd["group"])
    # ---- 5: leave-one-group-out (presence primary, binary class descriptive)
    for task in ABL2_TASKS:
        for _, g in vd.iterrows():
            grp = g["group"]
            for fam, mid, pre in ABL2_MODELS:
                add_delta(ABL2_SEC_LOGO, task, fam, mid, g["feature_set"], "leave_one_group_out",
                          f"remove {GROUP_LABEL[grp]} ({g['features']})", tag(task, mid))
                if pre is not None and task == "presence":
                    r, c = _abl2_pair(ap, task, mid, g["feature_set"], "leave_one_group_out")
                    check(close(r["delta"], g[f"{pre}_delta"], 1e-9) and close(r["lo"], g[f"{pre}_block_lo"], 1e-9) and close(r["hi"], g[f"{pre}_block_hi"], 1e-9),
                          f"ablation presence {grp} {fam}: verdict_presence.csv equals paired_differences.csv (block, mean3, log loss)",
                          f"{g[f'{pre}_delta']:.6f} [{g[f'{pre}_block_lo']:.6f}, {g[f'{pre}_block_hi']:.6f}]")
                    check(close(c["lo"], g[f"{pre}_component_lo"], 1e-9) and close(c["hi"], g[f"{pre}_component_hi"], 1e-9),
                          f"ablation presence {grp} {fam}: verdict_presence.csv component interval equals paired_differences.csv (secondary)",
                          f"[{g[f'{pre}_component_lo']:.6f}, {g[f'{pre}_component_hi']:.6f}]")
        if task == "presence":
            for _, g in vd.iterrows():
                grp = g["group"]
                # re-derive the pre-registered verdict from the two decision-model block intervals
                lo_, hi_ = [g["lgbm_block_lo"], g["linear_block_lo"]], [g["lgbm_block_hi"], g["linear_block_hi"]]
                rule = "important" if min(lo_) > 0 else ("removal_improves" if max(hi_) < 0 else "not_important")
                check(rule == g["verdict"], f"ablation presence {grp}: pre-registered rule applied to the two block intervals gives the file's verdict '{g['verdict']}'", f"rule gives {rule}")
                rv = [v for v in rec["verdict"] if v["group"] == grp]
                check(len(rv) == 1 and rv[0]["verdict"] == g["verdict"], f"ablation presence {grp}: run_record.json verdict equals verdict_presence.csv", g["verdict"])
                add(rows, ABL2_SEC_LOGO, ABL2_EV["presence"], "validation", "presence", "verdict", "both decision models", "B", np.nan, np.nan, np.nan, "abl2_verdict",
                    f"group={grp} -> verdict", note=g["verdict"], n=n_val["presence"], cohort=f"{GROUP_LABEL[grp]}: {g['features']}", role="verdict")
    # ---- 5: full-model levels and constant (context for the deltas)
    for task in ABL2_TASKS:
        for fam, mid, _ in ABL2_MODELS:
            add(rows, ABL2_SEC_LEVELS, ABL2_EV[task], "validation", task, "log_loss", fam, "B", level(task, mid, "full"), np.nan, np.nan, "abl2_agg",
                f"task={task},feature_set=full,model={mid},aggregation=mean3 -> log_loss", note="full 14-feature model (3-seed mean), validation log loss; reference of every delta",
                n=n_val[task], cohort=f"sample B validation clumps, cell {cell} buffer {buf}, labels {labv}", role="full_model")
        cr = one(const, task=task)
        add(rows, ABL2_SEC_LEVELS, ABL2_EV[task], "validation", task, "log_loss", CONST_NAME, "B", cr["log_loss"], np.nan, np.nan, "abl2_const",
            f"task={task} -> log_loss", note=f"training base-rate constant ({cr['train_base_rate']:.4f}); validation base rate {cr['validation_base_rate']:.4f}",
            n=n_val[task], cohort=f"sample B validation clumps, cell {cell} buffer {buf}, labels {labv}", role="constant_baseline")
    # ---- 5: reproduction gate
    for task in ABL2_TASKS:
        for fam, mid, _ in ABL2_MODELS:
            gr = one(gate, task=task, model=mid)
            rg = [x for x in rec["gate"] if x["task"] == task and x["model"] == mid]
            check(len(rg) == 1 and close(rg[0]["abs_diff"], gr["abs_diff"], 1e-12) and bool(gr["passed"]) and gr["status"] == "reproduced",
                  f"ablation {task} {fam}: reproduction gate passed and run_record.json abs_diff equals reproduction_gate.csv", f"{gr['abs_diff']:.3e} (tolerance {gr['tolerance']})")
            extra = (f"; selected C {gr['selected_C']:.4g} vs round-3 C {gr['round3_selected_C']:.4g} (pinned inner-CV folds)" if mid == "linear_l2_missing_ind" else "")
            add(rows, ABL2_SEC_GATE, ABL2_EV[task], "validation", task, "reproduction_abs_diff_log_loss", fam, "B", gr["abs_diff"], np.nan, np.nan, "abl2_gate",
                f"task={task},model={mid} -> abs_diff", note=f"reproduction gate vs round 3 (3-seed mean log loss): status {gr['status']}, tolerance {gr['tolerance']}, "
                f"same library versions: {gr['matched_environment']}, hard stop: {gr['hard_stop']}{extra}", n=n_val[task],
                cohort=f"sample B validation clumps, cell {cell} buffer {buf}, labels {labv}", role="gate")
    # ---- 6: group-only sets and 70 micron controls (descriptive only)
    only_sets = [(f"only_group_{g}", "group_only", f"keep only {GROUP_LABEL[g]} (the other three groups removed)") for g in groups]
    ctrl_sets = [("det70_only", "control_70um", "70 micron control: one 0/1 column, 'f70_1kpc is not missing', and nothing else"),
                 ("full_minus_G3_plus_det70", "control_70um", "70 micron control: the 14 features with the two G3 columns replaced by the 0/1 detection column")]
    for task in ABL2_TASKS:
        for fs, kind, what in only_sets + ctrl_sets:
            for fam, mid, _ in ABL2_MODELS:
                add_delta(ABL2_SEC_ONLY, task, fam, mid, fs, kind, what,
                          "descriptive only (no verdict is derived from group-only sets or 70 micron controls)")
    return n_val, n_blocks


# --------------------------------------------------------------------------------------------------------------
# Catalogue feature ablation on the TEST partition (post-test, exploratory; 10 Dec). Not pre-registered, not a
# confirmation of the 9 Dec validation verdicts, no new model. Scored on the sample-B test cohort.
# --------------------------------------------------------------------------------------------------------------
ABT_EV_BASE = "catalogue ablation, test partition, post-test exploratory (10 Dec)"
ABT_EV = {"presence": ABT_EV_BASE, "binary_class": ABT_EV_BASE + ", binary class descriptive", "mean_class": ABT_EV_BASE}
ABT_TASKS = ["presence", "binary_class", "mean_class"]
ABT_MODELS = {
    "presence": [("LightGBM", "lgbm_logloss_optimal"), ("Linear (logistic / L2)", "linear_l2_missing_ind"), ("Random forest", "rf_logloss_optimal")],
    "binary_class": [("LightGBM", "lgbm_logloss_optimal"), ("Linear (logistic / L2)", "linear_l2_missing_ind"), ("Random forest", "rf_logloss_optimal")],
    "mean_class": [("LightGBM", "lgbm_regressor"), ("Random forest", "rf_regressor")],
}
ABT_DECISION = {"presence": {"lgbm_logloss_optimal", "linear_l2_missing_ind"}, "mean_class": {"lgbm_regressor", "rf_regressor"}}  # binary class: none
ABT_METRIC = {"presence": "log_loss", "binary_class": "log_loss", "mean_class": "rmse"}
ABT_TASK_INDEX = {"presence": 0, "binary_class": 1, "mean_class": 2}
ABT_SEC_GROUPS = "7_test_ablation_groups"
ABT_SEC_LEVELS = "7_test_ablation_levels"
ABT_SEC_GATE = "7_test_ablation_gate"
ABT_TABLE_TITLE = "Test: Table of catalogue ablation results (post-test, exploratory)"
ABT_TABLE_FILE = "test_table_ablation_groups"
ABT_RELOAD_LIMIT = 1e-12  # analysis.json: reloaded fit must equal the gated validation metric within absolute 1e-12


def abt_model_label(task):
    """The decision models of a task as text ('LightGBM + linear'), or None for binary class (descriptive only)."""
    names = {"lgbm_logloss_optimal": "LightGBM", "linear_l2_missing_ind": "linear", "lgbm_regressor": "LightGBM", "rf_regressor": "random forest"}
    ms = [m for _, m in ABT_MODELS[task] if m in ABT_DECISION.get(task, set())]
    return " + ".join(names[m] for m in ms) if ms else None


ABT_CONST_NAME = "Constant (training mean), derived"


def derive_mc_constant(agg):
    """Training-mean constant RMSE on the test mean-class cohort, DERIVED from the test-ablation `aggregated_metrics.csv` (it is not a scored number there).

    r2_vs_constant = 1 - SSE(model) / SSE(constant), the constant being the training mean (abl_metrics_mc.py: r2_vs_constant), on the same clumps as the
    model's rmse, so n cancels exactly: RMSE_constant = rmse / sqrt(1 - r2_vs_constant). The seed-42 rows (aggregation == seed42) are used: the mean3 rows
    average rmse and R-squared separately over seeds, which breaks the identity. LightGBM gives the value; the forest's seed-42 row is a cross-check."""
    def seed42(mid):
        q = agg[(agg["task"] == "mean_class") & (agg["model"] == mid) & (agg["feature_set"] == "full") & (agg["aggregation"] == "seed42")]
        assert len(q) == 1, f"aggregated_metrics.csv: expected one mean_class/{mid}/full/seed42 row, found {len(q)}"
        return float(q.iloc[0]["rmse"]), float(q.iloc[0]["r2_vs_constant"])
    out = {}
    for tag, mid in (("lgbm", "lgbm_regressor"), ("rf", "rf_regressor")):
        rmse_, r2_ = seed42(mid)
        out[tag] = dict(model=mid, rmse=rmse_, r2=r2_, const=rmse_ / math.sqrt(1.0 - r2_))
    out["value"] = out["lgbm"]["const"]
    out["rf_diff"] = abs(out["rf"]["const"] - out["lgbm"]["const"])
    return out


def mc_constant_note(dc, extra):
    """Note of the derived-constant rows (the same text on the test-ablation and the fusion row, plus a short task-specific ending)."""
    return (f"DERIVED, not scored (the run's outputs carry no constant RMSE): training-mean constant RMSE on the same test clumps = rmse / sqrt(1 - r2_vs_constant) of the test-ablation "
            f"LightGBM regressor, full 14-feature model, seed 42 (rmse {dc['lgbm']['rmse']:.6f}, R-squared {dc['lgbm']['r2']:.6f}); r2_vs_constant = 1 - SSE(model)/SSE(constant) with the "
            f"constant = training mean (abl_metrics_mc.py), so the clump count cancels exactly; seed-42 rows, not the 3-seed mean (averaging R-squared over seeds breaks the identity); "
            f"the forest's seed-42 row gives the same value (|difference| {dc['rf_diff']:.1e}); {extra}")


def collect_test_ablation(rows):
    comp = read_json("abt_complete")
    ana = read_json("abt_analysis")
    rec = read_json("abt_receipt")
    vd = read_csv("abt_verdict")
    ap = read_csv("abt_paired")
    agg = read_csv("abt_agg")
    gate = read_csv("abt_gate")
    rel = read_csv("abt_reload")
    fm = read_csv("abt_fitmeta")
    plan = read_json("abl2_plan_json")
    vap1 = read_csv("abl2_paired")  # Dec 9 validation: presence and binary class
    vap2 = read_csv("abl_paired")  # Dec 9 validation: mean class
    mbm = read_csv("t_metrics")
    tag_all = "post-test exploratory; not pre-registered; not a confirmation of the 9 Dec validation verdicts"

    # ---- the refusal of the prediction file (the file is never opened; the deny pattern must match its path)
    check(bool(DENY.search(f"{ABT}/test_predictions.csv.gz")),
          "ablation (test): the deny pattern refuses the test prediction file path (test_predictions.csv.gz is never read)", "")

    # ---- completeness, reload check, gate, provenance
    check(comp["reload_checked_models"] == 500 and comp["max_reload_abs_diff"] <= ABT_RELOAD_LIMIT,
          "ablation (test): COMPLETE.json present, reload_checked_models == 500 and max_reload_abs_diff <= 1e-12",
          f"{comp['reload_checked_models']} models, max {comp['max_reload_abs_diff']:.3e}")
    check(len(rel) == 500 and close(rel["abs_diff"].max(), comp["max_reload_abs_diff"], 1e-15) and bool((rel["abs_diff"] <= ABT_RELOAD_LIMIT).all()),
          "ablation (test): reload_check.csv has 500 rows, every difference <= 1e-12 and its maximum equals COMPLETE.json", f"max {rel['abs_diff'].max():.3e}")
    check(comp["bootstrap_replicates"] == 2000 and set(ap["n_boot"]) == {2000} and set(ap["n_finite"]) == {2000},
          "ablation (test): COMPLETE.json bootstrap_replicates == 2000 and every paired row has n_boot == n_finite == 2000", "")
    check(len(gate) == 500 and bool(gate["passed"].all()) and bool(gate["selected_c_ok"].all()),
          "ablation (test): every row of validation_reproduction_gate.csv passed (500 rows; selected C as expected on all)", f"{int(gate['passed'].sum())} of {len(gate)} passed")
    gate = gate.assign(diff=(gate["observed"] - gate["reference"]).abs())
    check(bool((gate["diff"] <= gate["tolerance"]).all()), "ablation (test): every gate row has |observed - reference| <= its tolerance (recomputed)",
          f"largest {gate['diff'].max():.3e}")
    check(sha256_of("abt_analysis") == comp["analysis_sha256"], "ablation (test): SHA-256 of analysis.json equals analysis_sha256 in COMPLETE.json", comp["analysis_sha256"][:16])
    check(sha256_of("abt_receipt") == comp["receipt_sha256"], "ablation (test): SHA-256 of receipt.json equals receipt_sha256 in COMPLETE.json", comp["receipt_sha256"][:16])
    check(rec["files_sha256"]["analysis.json"] == comp["analysis_sha256"] and rec["partition"] == "test" and rec["real_predictions_computed_locally"] is False,
          "ablation (test): receipt.json lists the same analysis.json digest, partition == test, no predictions computed locally", "")
    check(ana["sample"] == "B" and ana["cell"] == "D" and ana["buffer_arcmin"] == 0 and ana["seeds"] == [42, 17, 103] and ana["tasks"] == ABT_TASKS,
          "ablation (test): analysis.json = sample B, cell D, buffer 0, seeds 42/17/103, tasks presence/binary_class/mean_class", "")
    cell, buf = ana["cell"], ana["buffer_arcmin"]

    def seed_of(task, scheme):
        return 20261210 + 10 * ABT_TASK_INDEX[task] + (1 if scheme == "component" else 0)  # formula recorded in analysis.json
    check(bool((ap["bootstrap_seed"] == [seed_of(t, s) for t, s in zip(ap["task"], ap["scheme"])]).all())
          and bool((vd["bootstrap_seed"] == [seed_of(t, "block") for t in vd["task"]]).all()),
          "ablation (test): bootstrap_seed in paired_differences.csv and group_verdicts.csv follows the formula recorded in analysis.json", "20261210 + 10 x task_index (+1 component)")
    # same feature sets as 9 Dec: the fitted feature lists equal plan.json (tree and regressor fits; the linear fits record indicator columns only)
    for t in ABT_TASKS:
        sub = fm[fm["task"] == t]
        ok, n_ok = True, 0
        for _, r in sub.iterrows():
            md = json.loads(r["metadata"])
            if "selected_features" not in md:
                continue
            n_ok += 1
            ok = ok and set(md["selected_features"]) == set(plan["feature_sets"][r["feature_set"]]["columns"])
        check(ok and n_ok > 0, f"ablation (test) {t}: fitted feature lists of {n_ok} tree/regressor fits equal the 9 Dec plan.json feature sets",
              "linear fits record no feature list and are not covered")

    # ---- cohort sizes: not derivable from the ablation outputs (no n column; the per-clump file is not read). Taken from the Dec 1 shared cohort rows.
    def dec1(rnd, cohort, task):  # n and n_clusters of a Dec 1 cohort (any model of the cohort carries the same n)
        mid = "cat3:lgbm_logloss_optimal" if rnd == 3 else "cat2:lightgbm"
        return one(mbm, round=rnd, cohort=cohort, sample="B", task=task, model=mid, metric="log_loss" if task != "mean_class" else "rmse")
    sh = {"presence": dec1(3, "shared", "presence"), "binary_class": dec1(3, "shared", "binary_class"), "mean_class": dec1(2, "shared_B", "mean_class")}
    own = {"presence": dec1(3, "own_cat_r3", "presence"), "binary_class": dec1(3, "own_cat_r3", "binary_class"), "mean_class": dec1(2, "own_cat_r2_shared_B", "mean_class")}
    n_test = {t: int(sh[t]["n"]) for t in ABT_TASKS}
    n_blocks = {}
    for t in ABT_TASKS:
        bl = ap[(ap["task"] == t) & (ap["scheme"] == "block")]["n_groups"].unique()
        cp = ap[(ap["task"] == t) & (ap["scheme"] == "component")]["n_groups"].unique()
        assert len(bl) == 1 and len(cp) == 1
        n_blocks[t] = int(bl[0])
        check(int(cp[0]) == int(sh[t]["n_clusters"]), f"ablation (test) {t}: number of component clusters equals n_clusters of the 1 Dec 'shared' cohort (same test clumps)",
              f"{int(cp[0])} vs {int(sh[t]['n_clusters'])}")
    readme = read_text("abt_readme")
    m = re.search(r"Cohorts are presence ([\d,]+), binary class ([\d,]+), and mean class ([\d,]+)", readme)
    m1 = re.search(r"\(([\d,]+), ([\d,]+) and ([\d,]+) clumps\)", readme)
    assert m and m1, "the run README no longer states its cohort sizes in the expected sentence"
    stated = [int(x.replace(",", "")) for x in m.groups()]
    stated1 = [int(x.replace(",", "")) for x in m1.groups()]
    check(stated == [n_test[t] for t in ABT_TASKS],
          "ablation (test): cohort sizes stated in the run README (presence 2,473; binary 648; mean 648) equal the 1 Dec 'shared' cohort n (clump counts are not in the outputs)",
          f"{stated} vs {[n_test[t] for t in ABT_TASKS]}")
    check(stated1 == [int(own[t]["n"]) for t in ABT_TASKS],
          "ablation (test): Dec 1 scorer input sizes stated in the run README equal the 1 Dec own-cohort n in metrics_by_model.csv",
          f"{stated1} vs {[int(own[t]['n']) for t in ABT_TASKS]}")
    labv = {"presence": plan["scope"]["label_version"], "binary_class": plan["scope"]["label_version"], "mean_class": "v3.1"}

    def cohort_of(t):
        return f"sample B test clumps, cell {cell} buffer {buf}, labels {labv[t]}"

    # ---- helpers on the test files
    def pair(task, mid, fs, scheme):
        q = ap[(ap["scheme"] == scheme) & (ap["task"] == task) & (ap["model"] == mid) & (ap["feature_set"] == fs) & (ap["aggregation"] == "mean3") & (ap["metric"] == ABT_METRIC[task])]
        assert len(q) == 1, f"paired_differences.csv: expected one {scheme}/mean3/{ABT_METRIC[task]} row for {task} {mid} {fs}, found {len(q)}"
        return q.iloc[0]

    def level(task, mid, fs, metric=None):
        a = agg[(agg["task"] == task) & (agg["model"] == mid) & (agg["feature_set"] == fs) & (agg["aggregation"] == "mean3")]
        assert len(a) == 1, (task, mid, fs)
        return float(a.iloc[0][metric or ABT_METRIC[task]])

    # aggregated_metrics set-minus-full equals the paired delta, every metric and feature set where both exist (mean3, block and component)
    for t in ABT_TASKS:
        for fam, mid in ABT_MODELS[t]:
            n_cmp, worst = 0, 0.0
            for _, r in ap[(ap["task"] == t) & (ap["model"] == mid) & (ap["aggregation"] == "mean3")].iterrows():
                a = level(t, mid, r["feature_set"], r["metric"])
                f_ = level(t, mid, "full", r["metric"])
                if not (isnum(a) and isnum(f_)):
                    continue
                n_cmp += 1
                worst = max(worst, abs((a - f_) - r["delta"]))
            check(n_cmp > 0 and worst <= 1e-9, f"ablation (test) {t} {fam}: aggregated_metrics set-minus-full equals paired_differences delta for all {n_cmp} (feature set, metric, scheme) rows (mean3)",
                  f"largest |difference| {worst:.2e}")

    # ---- Dec 9 validation companions (read from the sources the validation ablation pages use) and their existing CSV rows
    def val_pair(task, mid, grp):
        fs = f"drop_group_{grp}"
        if task == "mean_class":
            q = vap2[(vap2["scheme"] == "block") & (vap2["model"] == mid) & (vap2["feature_set"] == fs) & (vap2["aggregation"] == "mean3")
                     & (vap2["metric"] == "rmse") & (vap2["kind"] == "leave_one_group_out")]
            assert len(q) == 1
            return q.iloc[0]
        return _abl2_pair(vap1, task, mid, fs, "leave_one_group_out")[0]

    def existing_val_row(task, fam, grp):
        if task == "mean_class":
            q = [r for r in rows if r["section"] == "4_ablation_mean_class" and r["model"] == fam and r["metric"] == "delta_rmse" and f"group={grp} " in r["source_key"]]
        else:
            q = [r for r in rows if r["section"] == ABL2_SEC_LOGO and r["task"] == task and r["model"] == fam and r["metric"] == "delta_log_loss"
                 and f"feature_set=drop_group_{grp}," in r["source_key"]]
        assert len(q) == 1, (task, fam, grp, len(q))
        return q[0]

    def existing_val_verdict(task, grp):
        sec = "4_ablation_mean_class" if task == "mean_class" else ABL2_SEC_LOGO
        q = [r for r in rows if r["section"] == sec and r["task"] == task and r["metric"] == "verdict" and f"group={grp} " in r["source_key"]]
        assert len(q) == 1, (task, grp, len(q))
        return q[0]["note"]

    groups = list(plan["groups"])
    assert groups == list(vd[vd["task"] == "presence"]["group"]) == list(vd[vd["task"] == "mean_class"]["group"]) and set(vd["task"]) == {"presence", "mean_class"}, \
        "group_verdicts.csv: expected the four groups for presence and mean class only"
    for g in groups:
        feats = ", ".join(plan["groups"][g])
        for t in ("presence", "mean_class"):
            exp_val_feats = [r for r in rows if r["metric"] == "verdict" and r["task"] == t and f"group={g} " in r["source_key"]]
            check(len(exp_val_feats) == 1 and exp_val_feats[0]["cohort"] == f"{GROUP_LABEL[g]}: {feats}",
                  f"ablation (test) {t} {g}: the feature list of the group in plan.json equals the group description used on the 9 Dec validation rows", feats)

    # ---- plotted rows: deltas
    for t in ABT_TASKS:
        metric = ABT_METRIC[t]
        mname = "log loss" if metric == "log_loss" else "RMSE of predictions clipped to [1, 2]"
        for g in groups:
            fs = f"drop_group_{g}"
            feats = ", ".join(plan["groups"][g])
            for fam, mid in ABT_MODELS[t]:
                r, c = pair(t, mid, fs, "block"), pair(t, mid, fs, "component")
                set_v, full_v = level(t, mid, fs), level(t, mid, "full")
                check(close(set_v - full_v, r["delta"], 1e-9), f"ablation (test) {t} {fam} {fs}: aggregated_metrics {metric} (set minus full) equals paired_differences delta",
                      f"{set_v - full_v:.8f} vs {r['delta']:.8f}")
                vr = val_pair(t, mid, g)
                ex = existing_val_row(t, fam, g)
                check(close(vr["delta"], ex["value"], 1e-9) and close(vr["lo"], ex["ci_lo"], 1e-9) and close(vr["hi"], ex["ci_hi"], 1e-9),
                      f"ablation (test) {t} {fam} {fs}: the 9 Dec validation delta and interval drawn hollow equal the existing validation CSV row (section {ex['section']})",
                      f"{vr['delta']:+.6f} [{vr['lo']:+.6f}, {vr['hi']:+.6f}]")
                if t == "binary_class":
                    role_note = "descriptive only (binary class: no verdict is derived)"
                else:
                    role_note = ("decision model of the 9 Dec rule" if mid in ABT_DECISION[t] else "descriptive only (not a decision model of the 9 Dec rule)")
                vv = existing_val_verdict(t, g) if t != "binary_class" else None
                note = (f"remove {GROUP_LABEL[g]} ({feats}); test {mname} of the set {set_v:.4f} minus full 14-feature model {full_v:.4f} (3-seed mean, test); positive: worse without the group; "
                        f"95% CI: 0.5 degree sky-block paired bootstrap ({int(r['n_groups'])} blocks, {int(r['n_boot'])} draws, seed {int(r['bootstrap_seed'])}); "
                        f"component-cluster 95% [{c['lo']:.4f}, {c['hi']:.4f}] (secondary); {role_note}; "
                        f"9 Dec validation: {vr['delta']:+.4f} [{vr['lo']:+.4f}, {vr['hi']:+.4f}] (existing rows of section {ex['section']})"
                        + (f", validation verdict {vv}" if vv else "") + f"; {tag_all}")
                add(rows, ABT_SEC_GROUPS, ABT_EV[t], "test", t, f"delta_{metric}", fam, "B", r["delta"], r["lo"], r["hi"], "abt_paired",
                    f"scheme=block,task={t},model={mid},feature_set={fs},aggregation=mean3,metric={metric} -> delta,lo,hi", note=note, n=n_test[t], cohort=cohort_of(t))
    # ---- verdicts: the 9 Dec rule re-applied to the paired intervals, compared with group_verdicts.csv
    for t in ("presence", "mean_class"):
        dm = [m for _, m in ABT_MODELS[t] if m in ABT_DECISION[t]]
        for g in groups:
            fs = f"drop_group_{g}"
            ps = [pair(t, m, fs, "block") for m in dm]
            lo_, hi_ = [p_["lo"] for p_ in ps], [p_["hi"] for p_ in ps]
            rule = "important" if min(lo_) > 0 else ("removal_improves" if max(hi_) < 0 else "not_important")
            v = one(vd, task=t, group=g)
            check(rule == v["verdict"], f"ablation (test) {t} {g}: the 9 Dec rule (both decision models: interval above zero) applied to paired_differences gives group_verdicts.csv '{v['verdict']}'",
                  f"rule gives {rule}; lower limits " + ", ".join(f"{x:+.4f}" for x in lo_))
            add(rows, ABT_SEC_GROUPS, ABT_EV[t], "test", t, "verdict", f"both decision models ({abt_model_label(t)})", "B", np.nan, np.nan, np.nan, "abt_verdict",
                f"task={t},group={g} -> verdict", note=v["verdict"], n=n_test[t], cohort=f"{GROUP_LABEL[g]}: {', '.join(plan['groups'][g])}", role="verdict")
    # ---- full-model test levels (3-seed mean)
    for t in ABT_TASKS:
        for fam, mid in ABT_MODELS[t]:
            metrics = [ABT_METRIC[t]] + (["r2_vs_constant"] if t == "mean_class" else [])
            for met in metrics:
                note = ("full 14-feature model (3-seed mean), test " + ("RMSE of predictions clipped to [1, 2]; reference of every delta" if met == "rmse" else "log loss; reference of every delta"))
                if met == "r2_vs_constant":
                    note = f"full 14-feature model (3-seed mean), test R-squared against the training-mean constant (higher is better); the constant's own test RMSE is not a number in the outputs, it is derived in the row \"{ABT_CONST_NAME}\" of this section"
                note += f"; the 1 Dec scorer input had {int(own[t]['n'])} clumps ({int(own[t]['n']) - n_test[t]} absent from the sample B image export)"
                add(rows, ABT_SEC_LEVELS, ABT_EV[t], "test", t, met, fam, "B", level(t, mid, "full", met), np.nan, np.nan, "abt_agg",
                    f"task={t},feature_set=full,model={mid},aggregation=mean3 -> {met}", note=note + f"; {tag_all}", n=n_test[t], cohort=cohort_of(t), role="full_model")
    # ---- derived training-mean constant RMSE of the mean-class test cohort (RMSE / sqrt(1 - R2 against the constant), seed 42; see derive_mc_constant)
    dc = derive_mc_constant(agg)
    code = read_text("abt_metrics_code")
    check("def r2_vs_constant(y, p, c" in code and "1.0 - np.sum((p - y) ** 2) / np.sum((y - c) ** 2)" in code and "train mean" in code,
          "ablation (test) mean class: abl_metrics_mc.py defines r2_vs_constant = 1 - SSE(model)/SSE(constant) with the constant the training mean (the premise of the derived constant RMSE)",
          SRC["abt_metrics_code"])
    check(dc["rf_diff"] <= 1e-9,
          "ablation (test) mean class: the derived constant RMSE (rmse / sqrt(1 - r2_vs_constant), seed 42) from the random forest equals the one from LightGBM within 1e-9",
          f"LightGBM {dc['lgbm']['const']:.10f}, random forest {dc['rf']['const']:.10f}, |difference| {dc['rf_diff']:.1e}")
    check(0.0 < dc["lgbm"]["r2"] < 1.0 and 0.0 < dc["rf"]["r2"] < 1.0,
          "ablation (test) mean class: the seed-42 r2_vs_constant of both regressors lies in (0, 1), so the square root is defined and the models beat the constant",
          f"LightGBM {dc['lgbm']['r2']:.6f}, random forest {dc['rf']['r2']:.6f}")
    add(rows, ABT_SEC_LEVELS, ABT_EV["mean_class"], "test", "mean_class", "rmse", ABT_CONST_NAME, "B", dc["value"], np.nan, np.nan, "abt_agg",
        "task=mean_class,feature_set=full,model=lgbm_regressor,aggregation=seed42 -> rmse / sqrt(1 - r2_vs_constant)",
        note=mc_constant_note(dc, "on the same clumps as the full-model levels above, so the levels row of R-squared and this constant belong together; " + tag_all),
        n=n_test["mean_class"], cohort=cohort_of("mean_class"), role="constant_derived")
    # ---- gate and reload per (task, model)
    for t in ABT_TASKS:
        for fam, mid in ABT_MODELS[t]:
            g_ = gate[(gate["task"] == t) & (gate["model"] == mid)]
            r_ = rel[(rel["task"] == t) & (rel["model"] == mid)]
            assert len(g_) == len(r_) and len(g_) > 0
            tol = sorted(set(g_["tolerance"]))
            check(bool(g_["passed"].all()), f"ablation (test) {t} {fam}: all {len(g_)} gate fits passed", f"largest |observed - reference| {g_['diff'].max():.2e}, tolerance {tol[0]:g}")
            add(rows, ABT_SEC_GATE, ABT_EV[t], "test", t, "reproduction_abs_diff", fam, "B", g_["diff"].max(), np.nan, np.nan, "abt_gate",
                f"task={t},model={mid} -> max |observed - reference| over {len(g_)} fits", note=f"largest |difference| between the refit validation {ABT_METRIC[t]} and the 9 Dec value over {len(g_)} fits "
                f"(feature sets x seeds), computed before any test row was read; tolerance {tol[0]:g}; all passed: {bool(g_['passed'].all())}",
                n=None, cohort="validation gate frame (9 Dec reference)", role="gate")
            add(rows, ABT_SEC_GATE, ABT_EV[t], "test", t, "reload_abs_diff", fam, "B", r_["abs_diff"].max(), np.nan, np.nan, "abt_reload",
                f"task={t},model={mid} -> max abs_diff over {len(r_)} reloaded fits", note=f"largest |difference| between the joblib-reloaded fit's validation {ABT_METRIC[t]} and the gated in-memory value over {len(r_)} fits; "
                f"limit {ABT_RELOAD_LIMIT:g} (analysis.json)", n=None, cohort="validation gate frame (9 Dec reference)", role="gate")
    return n_test, n_blocks


# --------------------------------------------------------------------------------------------------------------
# Image + catalogue fusion heads on the TEST partition (post-test, exploratory; held-out run of 12 Dec 2026).
# Inference only: the heads were trained earlier on train rows and are applied unchanged. The test partition was already
# scored on 1 Dec and the heads were designed afterwards, so this is not a fresh untouched test. Not pre-registered.
# --------------------------------------------------------------------------------------------------------------
FUT_EV = "fusion heads, test partition, post-test exploratory (12 Dec)"
FUT_TASKS = ["presence", "binary_class", "mean_class"]
FUT_METRIC = {"presence": "log_loss", "binary_class": "log_loss", "mean_class": "rmse"}
FUT_SEC_LEVELS = "8_fusion_test_levels"
FUT_SEC_SECOND = "8_fusion_test_secondary"
FUT_SEC_PAIRED = "8_fusion_test_paired"
FUT_SEC_GATE = "8_fusion_test_gate"
FUT_SEEDS = [42, 17, 103]
FUT_SECONDARY = {"presence": ["average_precision", "roc_auc", "brier", "accuracy"], "binary_class": ["average_precision", "roc_auc", "brier", "accuracy"],
                 "mean_class": ["mae"]}
FUT_SEC_HIGHER = {"average_precision": True, "roc_auc": True, "accuracy": True, "brier": False, "mae": False}
FUT_SCORE_IDS = (["image_linear", "image_catalogue_linear"] + [f"image_mlp_s{s}" for s in FUT_SEEDS] + [f"image_catalogue_mlp_s{s}" for s in FUT_SEEDS]
                 + ["catalogue_lgbm"])
FUT_SUMMARY_IDS = ["image_mlp_mean_of_3_scores", "image_catalogue_mlp_mean_of_3_scores"]
FUT_LEVEL_ORDER = (["image_linear", "image_catalogue_linear"] + [f"image_mlp_s{s}" for s in FUT_SEEDS] + ["image_mlp_mean_of_3_scores"]
                   + [f"image_catalogue_mlp_s{s}" for s in FUT_SEEDS] + ["image_catalogue_mlp_mean_of_3_scores", "catalogue_lgbm"])
FUT_PAIR_ALIAS = {"fusion_mlp_mean_of_3_scores": "image_catalogue_mlp_mean_of_3_scores"}  # the paired files name the fusion MLP summary differently
FUT_PAIRS = ([("image_catalogue_linear", "image_linear", "Linear: image+cat − image only", "main"),
              ("image_catalogue_linear", "catalogue_lgbm", "Linear: image+cat − LightGBM", "main"),
              ("fusion_mlp_mean_of_3_scores", "image_mlp_mean_of_3_scores", "MLP mean of 3: image+cat − image only", "main")]
             + [(f"image_catalogue_mlp_s{s}", f"image_mlp_s{s}", f"MLP s{s}: image+cat − image only", "seed") for s in FUT_SEEDS]
             + [("fusion_mlp_mean_of_3_scores", "catalogue_lgbm", "MLP mean of 3: image+cat − LightGBM", "main")]
             + [(f"image_catalogue_mlp_s{s}", "catalogue_lgbm", f"MLP s{s}: image+cat − LightGBM", "seed") for s in FUT_SEEDS])
FUT_REF_1DEC = {"presence": (3, "shared", "cat3:lgbm_logloss_optimal"), "binary_class": (3, "shared", "cat3:lgbm_frozen"),
                "mean_class": (2, "shared_B", "cat2:lightgbm")}  # (round, cohort, model id) of the saved reference prediction in the 1 Dec metrics file
FUT_VAL_ORIG = {  # task -> (source key of the original validation scores, {column in this run's scores.csv: column in the original file}, mean-of-3 file key and column)
    "presence": ("fus_scores", {"primary": "log_loss", "average_precision": "average_precision", "roc_auc": "roc_auc", "brier": "brier"}, ("fus_mlp_mean", "mean_log_loss")),
    "binary_class": ("fcl_binary_scores", {"primary": "log_loss", "average_precision": "average_precision", "roc_auc": "roc_auc", "brier": "brier",
                                          "accuracy": "accuracy_at_0_5"}, ("fcl_binary_mlp_mean", "mean_log_loss")),
    "mean_class": ("fcl_mean_scores", {"primary": "rmse", "mae": "mae"}, ("fcl_mean_mlp_mean", "mean_rmse")),
}
FUT_COHORT = "sample B test clumps, shared image + catalogue cohort (the same clumps as the 1 Dec shared cohort)"
FUT_TABLE_TITLE = "Test: Table of image + catalogue fusion results (post-test, exploratory)"
FUT_TABLE_FILE = "test_table_fusion_heads"


def fut_label(mid, ref=None):
    """Display label of a model id of the fusion run (the Week 11 fusion labels where the same model exists there)."""
    if mid == "catalogue_lgbm":
        return "Catalogue LightGBM" + (f" ({ref})" if ref else "")
    arm = "image + catalogue" if mid.startswith("image_catalogue") else "image only"
    if mid.endswith("mean_of_3_scores"):
        return f"MLP mean of seeds, {arm}"
    m = re.search(r"mlp_s(\d+)$", mid)
    if m:
        return f"MLP seed {m.group(1)}, {arm}"
    return f"Linear head, {arm}"


def collect_fusion_test(rows):
    st = read_json("fut_settings")
    readme = read_text("fut_readme")
    mbm = read_csv("t_metrics")
    refs = st["catalogue_references"]

    # ---- settings.json against the run README (the design the README states) and against its own gate
    check(st["mode"] == "test", "fusion (test): settings.json mode == test", st["mode"])
    m_seeds = re.search(r"seeds (\d+), (\d+) and (\d+)", readme)
    m_boot = re.search(r"based on ([\d,]+) resamples of ([\d.]+)° × ([\d.]+)° sky blocks \(seed (\d+)\)", readme)
    assert m_seeds and m_boot, "the fusion run README no longer states its seeds and bootstrap settings in the expected sentences"
    check(st["seeds"] == [int(x) for x in m_seeds.groups()] == FUT_SEEDS, "fusion (test): settings.json seeds equal the seeds stated in the run README (42, 17, 103)", str(st["seeds"]))
    check(st["bootstrap_draws"] == int(m_boot.group(1).replace(",", "")) and st["block_degrees"] == float(m_boot.group(2)) == float(m_boot.group(3))
          and st["bootstrap_seed"] == int(m_boot.group(4)),
          "fusion (test): settings.json bootstrap draws, block size and seed equal the run README (2,000 resamples of 0.5° x 0.5° sky blocks, seed 42)",
          f"{st['bootstrap_draws']} draws, {st['block_degrees']} degree blocks, seed {st['bootstrap_seed']}")
    m_sha = re.search(r"input archive SHA-256 `([0-9a-f]{8})…([0-9a-f]{5})`", readme)
    assert m_sha, "the fusion run README no longer states the input archive digest in the expected form"
    check(st["archive_sha256"].startswith(m_sha.group(1)) and st["archive_sha256"].endswith(m_sha.group(2)),
          "fusion (test): settings.json archive_sha256 matches the abbreviated digest in the run README", st["archive_sha256"][:16])
    check("lgbm_logloss_optimal" in refs["presence"] and "lgbm_frozen" in refs["binary_class"] and "round-2" in refs["mean_class"].lower() and "lightgbm" in refs["mean_class"].lower(),
          "fusion (test): settings.json catalogue references are the three the run README names (round-3 lgbm_logloss_optimal; round-3 lgbm_frozen; round-2 shared-B LightGBM)", str(refs))
    check("first minus second" in st["difference"] and "mean of the three" in st["mlp_summary"],
          "fusion (test): settings.json states difference = first minus second and MLP summary = mean of the three per-seed metrics", f"{st['difference']}; {st['mlp_summary']}")
    atol = st["image_replay_atol"]
    for t in FUT_TASKS:
        check(st["image_replay_max_abs_diff"][t] < atol, f"fusion (test) {t}: image replay max |difference| {st['image_replay_max_abs_diff'][t]:.2e} is below the gate tolerance {atol:g} (settings.json)",
              f"{st['image_replay_max_abs_diff'][t]:.3e}")
    m_rep = re.search(r"within ([0-9.]+e-\d+) on all three tasks \(limit ([0-9.]+e-\d+)\)", readme)
    assert m_rep, "the fusion run README no longer states the image replay result in the expected sentence"
    worst = max(st["image_replay_max_abs_diff"].values())
    check(f"{worst:.1e}".replace("e-0", "e-") == m_rep.group(1) and close(atol, float(m_rep.group(2)), 1e-15),
          "fusion (test): the image replay result stated in the run README (largest difference, limit) equals settings.json", f"README {m_rep.group(1)} / {m_rep.group(2)}; settings {worst:.2e} / {atol:g}")
    # the prediction files of this run are refused by the deny pattern and never opened
    pred_paths = [f"{FUT}/{sp}/{t}_predictions.csv" for sp in ("test", "validation") for t in FUT_TASKS]
    check(all(DENY.search(p) for p in pred_paths), "fusion (test): the deny pattern refuses all six *_predictions.csv paths of the run (they are never read)", "")

    # ---- cohort sizes: not in the outputs (no n column; the prediction files are not read). Taken from the sample-B test cohort rows already built for the
    #      test-partition ablation (the 1 Dec shared cohort), then checked against the 1 Dec metrics file and the fusion run README sentence.
    n_test = {}
    for t in FUT_TASKS:
        ns = {r["n_rows"] for r in rows if r["section"] == ABT_SEC_LEVELS and r["task"] == t}
        assert len(ns) == 1, (t, ns)
        n_test[t] = int(ns.pop())
    m_n = re.search(r"have ([\d,]+) presence and ([\d,]+) binary/mean-class test clumps", readme)
    assert m_n, "the fusion run README no longer states its cohort sizes in the expected sentence"
    stated = [int(x.replace(",", "")) for x in m_n.groups()]
    check(stated == [n_test["presence"], n_test["binary_class"]] and n_test["binary_class"] == n_test["mean_class"],
          "fusion (test): cohort sizes stated in the fusion run README (presence 2,473; binary and mean class 648) equal those of the test ablation / 1 Dec shared cohort",
          f"{stated} vs {[n_test[t] for t in FUT_TASKS]}")
    ref_1dec = {}
    for t in FUT_TASKS:
        rnd, coh, mid = FUT_REF_1DEC[t]
        r = one(mbm, round=rnd, cohort=coh, sample="B", task=t, model=mid, metric=FUT_METRIC[t])
        ref_1dec[t] = (r, mid)
        check(int(r["n"]) == n_test[t], f"fusion (test) {t}: n of the 1 Dec cohort of the catalogue reference ({mid}, {coh}) equals the fusion cohort n", f"{int(r['n'])} vs {n_test[t]}")

    # the dashed constant on the chart: presence and binary class = the existing 1 Dec sample-B constant row, scored on the same clumps as the fusion heads;
    # mean class = the derived constant of the test ablation (below), because the 1 Dec mean-class constant is scored on a different cohort (the 833 image clumps)
    dc = derive_mc_constant(read_csv("abt_agg"))
    n_const_1dec = {}  # clump count of the 1 Dec constant row of each task
    for t in FUT_TASKS:
        cs = [r for r in rows if r["section"] == "1_headline_test" and r["evaluation_set"] == EV_B and r["role"] == "constant_baseline" and r["task"] == t]
        assert len(cs) == 1, (t, len(cs))
        n_const_1dec[t] = int(cs[0]["n_rows"])
        if int(cs[0]["n_rows"]) == n_test[t]:
            check(True, f"fusion (test) {t}: the 1 Dec sample-B constant (dashed reference on the chart) was scored on the same {n_test[t]} clumps as the fusion heads",
                  f"constant {cs[0]['value']:.4f}; {cs[0]['cohort']}")
        else:
            assert t == "mean_class", f"no derived constant exists for {t}, and the 1 Dec constant is on another cohort"

    labels = {t: {mid: fut_label(mid, refs[t] if mid == "catalogue_lgbm" else None) for mid in FUT_SCORE_IDS + FUT_SUMMARY_IDS} for t in FUT_TASKS}
    arm_note = {"image_linear": "linear head on the frozen ConvNeXt-Tiny image embedding only",
                "image_catalogue_linear": "linear head on the frozen image embedding plus the 14 catalogue inputs"}
    tag = "frozen head applied unchanged (inference only); post-test exploratory (the 1 Dec test results were known when the heads were designed); not pre-registered"
    for t in FUT_TASKS:
        metric = FUT_METRIC[t]
        mname = "log loss" if metric == "log_loss" else "RMSE of predictions clipped to [1, 2]"
        sc = read_csv(f"fut_{t}_scores")
        sm = read_csv(f"fut_{t}_seeds")
        pr = read_csv(f"fut_{t}_paired")
        assert sorted(sc["model"]) == sorted(FUT_SCORE_IDS), f"{t}_scores.csv: unexpected model rows {list(sc['model'])}"
        assert sorted(sm["model"]) == sorted(FUT_SUMMARY_IDS) and set(sm.columns) == {"model", "mean_primary", "seed_42", "seed_17", "seed_103"}
        assert set(sc.columns) == {"model", "primary"} | set(FUT_SECONDARY[t]), (t, list(sc.columns))
        assert set(zip(pr["first"], pr["second"])) == {(a, b) for a, b, _, _ in FUT_PAIRS} and len(pr) == len(FUT_PAIRS)
        sc_i, sm_i = sc.set_index("model"), sm.set_index("model")

        # ---- internal consistency of the files
        for arm, sid, pre in (("image only", "image_mlp_mean_of_3_scores", "image_mlp_s"), ("image + catalogue", "image_catalogue_mlp_mean_of_3_scores", "image_catalogue_mlp_s")):
            per = [float(sc_i.loc[f"{pre}{s}", "primary"]) for s in FUT_SEEDS]
            sdc = [float(sm_i.loc[sid, f"seed_{s}"]) for s in FUT_SEEDS]
            check(all(close(a, b, 1e-12) for a, b in zip(per, sdc)), f"fusion (test) {t} {arm}: seed columns of the seed summary equal the three seed rows of scores.csv",
                  ", ".join(f"{x:.6f}" for x in per))
            check(close(float(sm_i.loc[sid, "mean_primary"]), float(np.mean(per)), 1e-12), f"fusion (test) {t} {arm}: seed summary mean_primary equals the mean of the three seed rows of scores.csv",
                  f"{float(sm_i.loc[sid, 'mean_primary']):.8f} vs {float(np.mean(per)):.8f}")
        point = {mid: float(sc_i.loc[mid, "primary"]) for mid in FUT_SCORE_IDS}
        point.update({mid: float(sm_i.loc[mid, "mean_primary"]) for mid in FUT_SUMMARY_IDS})
        worst_d, inside = 0.0, True
        for r in pr.itertuples():
            a, b = FUT_PAIR_ALIAS.get(r.first, r.first), FUT_PAIR_ALIAS.get(r.second, r.second)
            worst_d = max(worst_d, abs((point[a] - point[b]) - r.difference))
            inside = inside and (r.lower_95 <= r.difference <= r.upper_95)
        check(worst_d <= 1e-9 and inside, f"fusion (test) {t}: each of the {len(pr)} paired differences equals first minus second of the scores (scores.csv and seed summary) and lies inside its interval",
              f"largest |difference| {worst_d:.2e}")
        # ---- the catalogue reference against the 1 Dec metrics file (same clumps: the cohort n is equal, checked above)
        r1, mid1 = ref_1dec[t]
        v_f, v_1 = point["catalogue_lgbm"], float(r1["value"])
        ok_ref = close(v_f, v_1, 1e-9)
        for met in ("average_precision", "roc_auc"):
            if met in sc_i.columns:
                r_m = one(mbm, round=FUT_REF_1DEC[t][0], cohort=FUT_REF_1DEC[t][1], sample="B", task=t, model=mid1, metric=met)
                ok_ref = ok_ref and close(float(sc_i.loc["catalogue_lgbm", met]), float(r_m["value"]), 1e-9)
        if int(r1["n"]) == n_test[t]:
            check(ok_ref, f"fusion (test) {t}: catalogue_lgbm {metric}{' and AP, ROC AUC' if t != 'mean_class' else ''} equal the same reference ({mid1}, 1 Dec test metrics, same {int(r1['n'])} clumps)",
                  f"{v_f:.10f} vs {v_1:.10f}")
        else:
            info(f"fusion (test) {t}: catalogue_lgbm {metric} {v_f:.6f} vs {v_1:.6f} for {mid1} in the 1 Dec metrics; the cohorts differ ({n_test[t]} vs {int(r1['n'])} clumps), so a difference is expected", "")

        # ---- mean class: the derived constant of the test ablation belongs to this cohort (same clumps, same model as the reference), and is the same number as on the ablation page
        if t == "mean_class":
            check(close(dc["lgbm"]["rmse"], v_f, 1e-9),
                  "fusion (test) mean_class: the test-ablation LightGBM full-model seed-42 rmse (source of the derived constant) equals the fusion run's catalogue_lgbm primary within 1e-9, so the "
                  "ablation cohort is the fusion cohort",
                  f"{dc['lgbm']['rmse']:.10f} vs {v_f:.10f}")
            check(n_test[t] == stated[1],
                  "fusion (test) mean_class: n of the derived constant (the test-ablation / 1 Dec shared cohort) equals the mean-class test clumps stated in the fusion run README",
                  f"{n_test[t]} vs {stated[1]}")
            abl_row = [r for r in rows if r["section"] == ABT_SEC_LEVELS and r["role"] == "constant_derived"]
            check(len(abl_row) == 1 and close(abl_row[0]["value"], dc["value"], 1e-12) and int(abl_row[0]["n_rows"]) == n_test[t],
                  "fusion (test) mean_class: the derived constant on the fusion page equals the derived-constant row of the test-ablation section (same value, same clump count)",
                  f"{dc['value']:.10f}")

        # ---- the same checks against the validation scores of this run and the original validation scores of the same heads
        vs = read_csv(f"fut_{t}_val").set_index("model")
        okey, cmap, (mkey, mcol) = FUT_VAL_ORIG[t]
        orig = read_csv(okey).set_index("model")
        assert set(vs.index) == set(FUT_SCORE_IDS), (t, list(vs.index))
        worst_v, n_v = 0.0, 0
        for mid in FUT_SCORE_IDS:
            for new_c, old_c in cmap.items():
                worst_v = max(worst_v, abs(float(vs.loc[mid, new_c]) - float(orig.loc[mid, old_c])))
                n_v += 1
        om = read_csv(mkey).set_index("model")
        for new_id, old_id, pre in (("image_mlp_mean_of_3_scores", "image_mlp_mean_per_seed", "image_mlp_s"), ("image_catalogue_mlp_mean_of_3_scores", "image_catalogue_mlp_mean_per_seed", "image_catalogue_mlp_s")):
            mean_v = float(np.mean([float(vs.loc[f"{pre}{s}", "primary"]) for s in FUT_SEEDS]))
            worst_v = max(worst_v, abs(mean_v - float(om.loc[old_id, mcol])))
            n_v += 1
        check(worst_v <= 1e-6, f"fusion (test) {t}: the validation scores of this run (scores.csv, validation) equal the original validation scores of the same heads ({n_v} values; read for this check only)",
              f"largest |difference| {worst_v:.2e}; tolerance 1e-6; original: {SRC[okey]}")
        if worst_v > 1e-9:
            info(f"fusion (test) {t}: validation scores of this run vs the original run: largest |difference| {worst_v:.2e} over {n_v} values (different hardware; tolerance 1e-6)", "")

        # ---- rows: levels (primary metric)
        for mid in FUT_LEVEL_ORDER:
            if mid in FUT_SUMMARY_IDS:
                per = [float(sm_i.loc[mid, f"seed_{s}"]) for s in FUT_SEEDS]
                arm = "image + catalogue" if "catalogue" in mid else "image only"
                add(rows, FUT_SEC_LEVELS, FUT_EV, "test", t, metric, labels[t][mid], "B", sm_i.loc[mid, "mean_primary"], np.nan, np.nan, f"fut_{t}_seeds",
                    f"model={mid} -> mean_primary",
                    note=(f"16-unit MLP head, {arm}: mean of the three per-seed test {mname} values (seeds 42, 17, 103: " + ", ".join(f"{x:.4f}" for x in per)
                          + f"), not an ensemble prediction; no interval for a level in the source (paired differences below); {tag}"),
                    n=n_test[t], cohort=FUT_COHORT)
                continue
            if mid == "catalogue_lgbm":
                what = (f"catalogue reference, not a fusion model: {refs[t]}; saved row-level prediction of the 1 Dec test run, joined by clump ID "
                        "(a different catalogue model for each task)")
            elif mid in arm_note:
                what = arm_note[mid]
            else:
                s_ = re.search(r"s(\d+)$", mid).group(1)
                what = f"16-unit MLP head, seed {s_}, " + ("image + 14 catalogue inputs" if "catalogue" in mid else "image only")
            add(rows, FUT_SEC_LEVELS, FUT_EV, "test", t, metric, labels[t][mid], "B", sc_i.loc[mid, "primary"], np.nan, np.nan, f"fut_{t}_scores",
                f"model={mid} -> primary", note=f"{what}; test {mname}; no interval for a level in the source (paired differences below)" + ("" if mid == "catalogue_lgbm" else f"; {tag}"),
                n=n_test[t], cohort=FUT_COHORT, role="model")
        if t == "mean_class":  # derived training-mean constant RMSE on this cohort (see derive_mc_constant); the fusion run itself has no constant
            add(rows, FUT_SEC_LEVELS, FUT_EV, "test", t, metric, ABT_CONST_NAME, "B", dc["value"], np.nan, np.nan, "abt_agg",
                "task=mean_class,feature_set=full,model=lgbm_regressor,aggregation=seed42 -> rmse / sqrt(1 - r2_vs_constant)",
                note=mc_constant_note(dc, "same clumps as the fusion heads (the test-ablation LightGBM seed-42 rmse equals the fusion run's catalogue_lgbm primary, checked); "
                                          f"the 1 Dec mean-class constant is not used here because it is scored on {n_const_1dec[t]:,} clumps, not these"),
                n=n_test[t], cohort=FUT_COHORT, role="constant_derived")
        # ---- rows: secondary metrics (one per model; the source gives no mean of 3 for them)
        for met in FUT_SECONDARY[t]:
            direction = "higher is better" if FUT_SEC_HIGHER[met] else "lower is better"
            for mid in FUT_SCORE_IDS:
                extra = "; accuracy as in the original validation files' accuracy_at_0_5 column" if met == "accuracy" else ""
                add(rows, FUT_SEC_SECOND, FUT_EV, "test", t, met, labels[t][mid], "B", sc_i.loc[mid, met], np.nan, np.nan, f"fut_{t}_scores", f"model={mid} -> {met}",
                    note=f"secondary metric, {direction}{extra}; no interval in the source; post-test exploratory", n=n_test[t], cohort=FUT_COHORT)
        # ---- rows: paired differences
        for a, b, lab, kind in FUT_PAIRS:
            r = one(pr, first=a, second=b)
            pa, pb = point[FUT_PAIR_ALIAS.get(a, a)], point[FUT_PAIR_ALIAS.get(b, b)]
            note = (f"{'mean of 3 seeds' if 'mean_of_3' in a else 'single seed' if kind == 'seed' else 'linear heads'}; first {pa:.4f}, second {pb:.4f}; "
                    f"excludes 0: {bool(r['upper_95'] < 0 or r['lower_95'] > 0)}; paired 95% percentile interval over {st['bootstrap_draws']:,} resamples of "
                    f"{st['block_degrees']:g} x {st['block_degrees']:g} degree sky blocks (seed {st['bootstrap_seed']}, shared draws); negative favours the first model (image + catalogue); "
                    f"test {mname}; the interval covers test-sample variation for the fitted heads only; post-test exploratory; not adjusted for multiplicity")
            add(rows, FUT_SEC_PAIRED, FUT_EV, "test", t, metric, lab, "B", r["difference"], r["lower_95"], r["upper_95"], f"fut_{t}_paired",
                f"first={a},second={b} -> difference,lower_95,upper_95", note=note, n=n_test[t], cohort=FUT_COHORT, role="paired_diff")
        # ---- rows: image replay gate (settings.json)
        add(rows, FUT_SEC_GATE, FUT_EV, "test", t, "image_replay_abs_diff", "Image replay vs 1 Dec heads", "B", st["image_replay_max_abs_diff"][t], np.nan, np.nan, "fut_settings",
            f"image_replay_max_abs_diff.{t}", note=(f"largest |difference| between the 1 Dec round-3 image-only heads applied to the held-out embeddings of this run and that run's stored predictions, "
                                                       f"on every clump the 1 Dec run scored; limit {atol:g}; passed: {st['image_replay_max_abs_diff'][t] < atol}; run before any fusion scoring"),
            n=None, cohort="image replay frame (1 Dec round-3 image heads, every clump they scored)", role="gate")
    return n_test


# --------------------------------------------------------------------------------------------------------------
# Cross-checks against the written review tables
# --------------------------------------------------------------------------------------------------------------
def _num(s):
    return float(s.replace("−", "-").replace("+", "").strip())


def _cells(line):
    return [c.strip().replace("**", "") for c in line.strip().strip("|").split("|")]


def _section(text, head):
    m = re.search(rf"^### {head}\b.*?$(.*?)(?=^### |^## |\Z)", text, re.S | re.M)
    assert m, f"section {head} not found in the review"
    return m.group(1)


def crosscheck_review(df):
    text = read_text("t_review_md")
    pt = df[df["section"] == "2_paired_test"].copy()
    pt["comparison"] = pt["model"].str.split(":").str[0]
    val = df[df["section"] == "2_paired_c3_validation"].copy()
    val["comparison"] = val["model"].str.split(":").str[0]

    def f4(x):
        return round(float(x), 4)

    # C1
    for line in _section(text, "C1").splitlines():
        if not line.startswith("|") or line.startswith("|---") or "Task" in line:
            continue
        c = _cells(line)
        task = {"Presence": "presence", "Binary class": "binary_class"}[c[0]]
        S = c[1]
        q = pt[(pt["comparison"] == "C1") & (pt["task"] == task) & (pt["sample"] == S)]
        assert len(q) == 1
        r = q.iloc[0]
        first = float(re.search(r"first ([0-9.]+), second", r["note"]).group(1))
        second = float(re.search(r"second ([0-9.]+);", r["note"]).group(1))
        lo_hi = [_num(x) for x in re.findall(r"[-+−]?\d+\.\d+", c[5])]
        ok = (close(_num(c[2]), first, 1e-9) and close(_num(c[3]), second, 1e-9) and close(_num(c[4]), f4(r["value"]), 1e-9)
              and close(lo_hi[0], f4(r["ci_lo"]), 1e-9) and close(lo_hi[1], f4(r["ci_hi"]), 1e-9))
        check(ok, f"review C1 {c[0]} sample {S} vs paired_differences.csv", line.strip())
    # C2
    for line in _section(text, "C2").splitlines():
        if not line.startswith("|") or line.startswith("|---") or "Task" in line:
            continue
        c = _cells(line)
        task = {"Presence": "presence", "Binary class": "binary_class", "Mean class (RMSE)": "mean_class"}[c[0]]
        samples = [s.strip() for s in c[1].split("/")]
        diffs = [_num(x) for x in c[2].split("/")]
        for S, d in zip(samples, diffs):
            q = pt[(pt["comparison"] == "C2") & (pt["task"] == task) & (pt["sample"] == S)]
            assert len(q) == 1
            r = q.iloc[0]
            ok = close(d, f4(r["value"]), 1e-9)
            if "both include 0" in c[3]:
                ok = ok and (r["ci_lo"] < 0 < r["ci_hi"])
            else:
                lo_hi = [_num(x) for x in re.findall(r"[-+−]?\d+\.\d+", c[3])]
                ok = ok and close(lo_hi[0], f4(r["ci_lo"]), 1e-9) and close(lo_hi[1], f4(r["ci_hi"]), 1e-9)
            check(ok, f"review C2 {c[0]} sample {S} vs paired_differences.csv", line.strip())
    # C3
    for line in _section(text, "C3").splitlines():
        if not line.startswith("|") or line.startswith("|---") or "Sample" in line:
            continue
        c = _cells(line)
        S = c[0]
        cmp_txt = c[1].replace("`", "")
        bright = "v1" if "v1" in cmp_txt else "nosub"
        second = "LightGBM (log-loss-opt.)" if "catalogue" in cmp_txt else "ConvNeXt allsub"
        key = f"C3: brightness {bright} − {second}"
        nums_val = [_num(x) for x in re.findall(r"[-+−]?\d+\.\d+", c[2])]
        nums_test = [_num(x) for x in re.findall(r"[-+−]?\d+\.\d+", c[3])]
        qt = pt[(pt["model"] == key) & (pt["sample"] == S)]
        qv = val[(val["model"] == key) & (val["sample"] == S)]
        assert len(qt) == 1 and len(qv) == 1, f"C3 row {key} {S}"
        t, v = qt.iloc[0], qv.iloc[0]
        ok_t = close(nums_test[0], f4(t["value"]), 1e-9) and close(nums_test[1], f4(t["ci_lo"]), 1e-9) and close(nums_test[2], f4(t["ci_hi"]), 1e-9)
        ok_v = close(nums_val[0], f4(v["value"]), 1e-9) and close(nums_val[1], f4(v["ci_lo"]), 1e-9) and close(nums_val[2], f4(v["ci_hi"]), 1e-9)
        check(ok_t and ok_v, f"review C3 sample {S} {key} (validation and test) vs paired_differences.csv", line.strip())
    # prose: constant log loss in section 2
    m = re.search(r"scores ([0-9.]+) log loss for presence and ([0-9.]+) for binary class", text)
    assert m, "constant baseline sentence not found in the review"
    for S in ("A", "B"):
        for task, txt in (("presence", m.group(1)), ("binary_class", m.group(2))):
            q = df[(df["section"] == "1_headline_test") & (df["role"] == "constant_baseline") & (df["sample"] == S) & (df["task"] == task)]
            assert len(q) == 1
            check(f"{q.iloc[0]['value']:.3f}" == txt, f"review section 2 constant {task} sample {S}: {txt} vs {q.iloc[0]['value']:.4f}", "")


def crosscheck_handwritten_results(df):
    """RESULTS.md (hand-written run) quotes round-1 test numbers to 3 decimals; compare with the source-file values."""
    text = read_text("r1_handwritten_results_md")
    neural = read_csv("r1_neural_csv")
    r1 = df[(df["evaluation_set"] == EV_R1)]

    def val(section, task, model, metric):
        q = r1[(r1["section"] == section) & (r1["task"] == task) & (r1["model"] == model) & (r1["metric"] == metric)]
        assert len(q) == 1, (section, task, model, metric)
        return q.iloc[0]["value"]

    def tables():
        out, cur = {}, None
        for line in text.splitlines():
            if line.startswith("#"):
                cur = "presence" if line.startswith("### Detected-YSO presence") else ("mean_class" if line.startswith("### Mean class") else None)
                continue
            if cur and line.startswith("|") and not line.startswith("|---"):
                cells = _cells(line)
                if cells[0] != "model":
                    out.setdefault(cur, []).append(cells)
        return out

    tb = tables()
    assert "presence" in tb and "mean_class" in tb, "RESULTS.md tables not found"

    def cmp_cell(cell, v, label):
        nums = re.findall(r"\d+\.\d+", cell)
        if not nums:
            return
        d = len(nums[0].split(".")[1])
        check(round(v, d) == float(nums[0]), f"RESULTS.md {label}: {cell} vs source {v:.5f}", "")

    for c in tb["presence"]:
        name = c[0].replace("**", "")
        if name.startswith("hand-written v2"):
            cmp_cell(c[4], val("1_headline_test", "presence", "Hand-written net", "log_loss"), "hand-written final presence test LL")
            cmp_cell(c[5], val("1_headline_test_auc_ap", "presence", "Hand-written net", "average_precision"), "hand-written final presence test AP")
        elif name.startswith("constant"):
            cmp_cell(c[4], val("1_headline_test", "presence", CONST_NAME, "log_loss"), "constant presence test LL")
        elif name.startswith("linear"):
            cmp_cell(c[4], val("1_headline_test", "presence", "Linear (logistic / L2)", "log_loss"), "linear presence test LL")
        elif name.startswith("random forest"):
            cmp_cell(c[4], val("1_headline_test", "presence", "Random forest", "log_loss"), "random forest presence test LL")
        elif name.startswith("LightGBM"):
            cmp_cell(c[4], val("1_headline_test", "presence", "LightGBM", "log_loss"), "LightGBM presence test LL")
        elif name.startswith("gradient NN, 16"):
            s = [one(neural, task="presence", split="test", model=m)["log_loss"] for m in NEURAL_SEEDS]
            a = [one(neural, task="presence", split="test", model=m)["AP"] for m in NEURAL_SEEDS]
            lo, hi = [float(x) for x in re.findall(r"\d+\.\d+", c[4])]
            check(round(min(s), 3) == lo and round(max(s), 3) == hi, f"RESULTS.md NN presence test LL range {c[4]} vs seeds {min(s):.4f}-{max(s):.4f}", "")
            lo, hi = [float(x) for x in re.findall(r"\d+\.\d+", c[5])]
            check(round(min(a), 3) == lo and round(max(a), 3) == hi, f"RESULTS.md NN presence test AP range {c[5]} vs seeds {min(a):.4f}-{max(a):.4f}", "")
    for c in tb["mean_class"]:
        name = c[0].replace("**", "")
        if name.startswith("hand-written v3"):
            cmp_cell(c[3], val("1_headline_test", "mean_class", "Hand-written net", "rmse"), "hand-written final mean-class test RMSE")
        elif name.startswith("constant"):
            cmp_cell(c[3], val("1_headline_test", "mean_class", CONST_NAME, "rmse"), "constant mean-class test RMSE")
        elif name.startswith("linear"):
            cmp_cell(c[3], val("1_headline_test", "mean_class", "Linear (logistic / L2)", "rmse"), "linear mean-class test RMSE")
        elif name.startswith("random forest"):
            cmp_cell(c[3], val("1_headline_test", "mean_class", "Random forest", "rmse"), "random forest mean-class test RMSE")
        elif name.startswith("LightGBM"):
            cmp_cell(c[3], val("1_headline_test", "mean_class", "LightGBM", "rmse"), "LightGBM mean-class test RMSE")
        elif name.startswith("gradient NN"):
            s = [one(neural, task="regression", split="test", model=m)["RMSE"] for m in NEURAL_SEEDS]
            lo, hi = [float(x) for x in re.findall(r"\d+\.\d+", c[3])]
            check(round(min(s), 3) == lo and round(max(s), 3) == hi, f"RESULTS.md NN mean-class test RMSE range {c[3]} vs seeds {min(s):.4f}-{max(s):.4f}", "")


# --------------------------------------------------------------------------------------------------------------
# Plot helpers (everything below reads only the CSV frame)
# --------------------------------------------------------------------------------------------------------------
def style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
        "axes.edgecolor": SPINE, "axes.linewidth": 0.8, "axes.labelcolor": MUTED, "axes.labelsize": 8.5,
        "xtick.color": MUTED, "ytick.color": INK, "xtick.labelsize": 8, "ytick.labelsize": 8.5,
        "xtick.major.size": 3, "ytick.major.size": 0, "xtick.major.width": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 9.5,
        "axes.titlecolor": INK, "legend.fontsize": 8, "pdf.fonttype": 42, "figure.max_open_warning": 0,
    })


def fam_style(name):
    return FAM_STYLE.get(name, ("#257de0", "o"))


def draw_interval(ax, y, v, lo, hi, color, marker="o", filled=True, ms=7.5, lw=2.0, z=4):
    if isnum(lo) and isnum(hi):
        ax.plot([lo, hi], [y, y], color=color, lw=lw, solid_capstyle="butt", zorder=z - 1)
    ax.plot([v], [y], marker=marker, ms=ms, mfc=color if filled else "white", mec=color, mew=1.4, ls="none", zorder=z)


def clean_axes(ax, xgrid=True):
    ax.set_axisbelow(True)
    if xgrid:
        ax.grid(axis="x", color=GRID, lw=0.7)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="x", length=3)


def fmt_n(n):
    return f"{int(n):,}"


def footer(fig, date, page, total):
    fig.text(0.012, 0.012, f"Source: results_overview.csv; built by build_overview.py on {date}", fontsize=7.5, color=MUTED, ha="left", va="bottom")
    fig.text(0.988, 0.012, f"page {page} of {total}", fontsize=7.5, color=MUTED, ha="right", va="bottom")


# --------------------------------------------------------------------------------------------------------------
# Page registry. Every page has a split (test / validation), a file name (the PNG, without .png), a title and a short
# reference string. Pages are cross-referred to by title ("see the page ...") and never by number, so the references
# stay correct when pages move. Part 1 (test) comes first in the PDF, then Part 2 (validation only).
# --------------------------------------------------------------------------------------------------------------
PAGES = {
    "headline": dict(split="test", file="test_headline_model_scores",
                     title="Test: Headline test results (three tasks, two sets of test clumps)",
                     ref="Test: Headline test results"),
    "paired": dict(split="test", file="test_paired_model_comparisons",
                   title="Test: Key paired comparisons on the 1 December test run",
                   ref="Test: Key paired comparisons"),
    "abl_test": dict(split="test", file="test_ablation_groups",
                     title="Test: Catalogue feature ablation (post-test, exploratory)",
                     ref="Test: Catalogue feature ablation (post-test, exploratory)", badge_note="post-test; exploratory"),
    "fus_test": dict(split="test", file="test_fusion_heads",
                     title="Test: Image + catalogue fusion heads (post-test, exploratory)",
                     ref="Test: Image + catalogue fusion heads (post-test, exploratory)", badge_note="post-test; exploratory"),
    "week11": dict(split="validation", file="validation_week11_finetune_fusion",
                   title="Validation: Week 11 ConvNeXt last-block fine-tuning and image + catalogue fusion",
                   ref="Validation: Week 11 ConvNeXt last-block fine-tuning and image + catalogue fusion"),
    "abl_mean": dict(split="validation", file="validation_ablation_mean_class",
                     title="Validation: Catalogue feature ablation, mean class",
                     ref="Validation: Catalogue feature ablation, mean class"),
    "abl_pb": dict(split="validation", file="validation_ablation_presence_binary",
                   title="Validation: Catalogue feature ablation, presence and binary class",
                   ref="Validation: Catalogue feature ablation, presence and binary class"),
    "abl_grp": dict(split="validation", file="validation_ablation_groups_70um",
                    title="Validation: Catalogue feature ablation, group-only sets and 70 µm controls",
                    ref="Validation: Catalogue feature ablation, group-only sets and 70 µm controls"),
}
TEST_CHARTS = ["headline", "paired"]
TEST_POST_CHARTS = ["abl_test", "fus_test"]  # post-test exploratory analyses on the test partition: after the other test pages, still in Part 1 (each followed by its table pages)
VALIDATION_CHARTS = ["week11", "abl_mean", "abl_pb", "abl_grp"]

PART_LINE = {"test": "Part 1: test results", "validation": "Part 2: validation-only results (post-test work)"}
BADGE_TEXT = {"test": "TEST", "validation": "VALIDATION ONLY"}
BADGE_SUB = {"test": None, "validation": "post-test; optimistic"}  # default second line; a page can override it
BADGE_FILL = {"test": "#e4e4e4", "validation": "#ffffff"}  # neutral: light grey for test, white with a dark border for validation
BADGE_EDGE = {"test": "#e4e4e4", "validation": INK}
BADGE_LW = {"test": 0.8, "validation": 1.8}
BADGE_RIGHT_IN = 0.988 * 14  # right edge of the badge, inches (figure is 14 x 9 inches)
BADGE_TOP_IN = 8.94  # top edge of the badge, inches
BADGE_PAD_IN = 0.17  # horizontal padding inside the badge


def ref(key):
    """Reference string of a page, used in notes of other pages ("see the page ...")."""
    return f'"{PAGES[key]["ref"]}"'


def badge(fig, split, note=None):
    """Draw the split badge in the top right: a rounded box with bold TEST or VALIDATION ONLY and an optional second line.
    Returns (left edge in inches, (x0, y0, x1, y1) of the box in inches)."""
    from matplotlib.patches import FancyBboxPatch
    W, H = fig.get_size_inches()
    sub = BADGE_SUB[split] if note is None else note
    renderer = fig.canvas.get_renderer()
    t1 = fig.text(0.5, 0.5, BADGE_TEXT[split], fontsize=12.5, fontweight="bold", color=INK, ha="center", va="center", zorder=6)
    t2 = fig.text(0.5, 0.5, sub, fontsize=8, color=INK, ha="center", va="center", zorder=6) if sub else None
    width = max(t.get_window_extent(renderer).width / fig.dpi for t in (t1, t2) if t is not None) + 2 * BADGE_PAD_IN
    width = max(width, 1.0)
    height = 0.40 if sub else 0.30
    x1, y1 = BADGE_RIGHT_IN, BADGE_TOP_IN
    x0, y0 = x1 - width, y1 - height
    box = FancyBboxPatch((x0, y0), width, height, boxstyle="round,pad=0,rounding_size=0.07", transform=fig.dpi_scale_trans,
                         fc=BADGE_FILL[split], ec=BADGE_EDGE[split], lw=BADGE_LW[split], zorder=5)
    fig.add_artist(box)
    fig._badge_texts = [t for t in (t1, t2) if t is not None]
    cx = (x0 + x1) / 2 / W
    if sub:
        t1.set_position((cx, (y1 - 0.13) / H))
        t2.set_position((cx, (y1 - 0.30) / H))
    else:
        t1.set_position((cx, (y1 - height / 2) / H))
    return x0, (x0, y0, x1, y1)


def titles(fig, split, title, subtitle, badge_note=None):
    """Part line (top left), split badge (top right), title (shrunk to stay clear of the badge) and subtitle."""
    W, H = fig.get_size_inches()
    renderer = fig.canvas.get_renderer()
    fig.text(0.012, 0.9885, PART_LINE[split], fontsize=7.5, color=MUTED, ha="left", va="center")
    bx0, box = badge(fig, split, badge_note)
    fig._badge_box = box
    t = fig.text(0.012, 0.968, title, fontsize=15, fontweight="bold", color=INK, ha="left", va="center")
    size = 15.0
    while t.get_window_extent(renderer).x1 / fig.dpi > bx0 - 0.3 and size > 11.0:
        size -= 0.5
        t.set_fontsize(size)
    assert t.get_window_extent(renderer).x1 / fig.dpi <= bx0 - 0.3, f"title too long next to the badge: {title}"
    fig.text(0.012, 0.936, subtitle, fontsize=9.5, color=MUTED, ha="left", va="center")


def assert_badge_clear(fig, name):
    """No other text on the page may overlap the badge box (checked on the drawn page)."""
    from matplotlib.text import Text
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    x0, y0, x1, y1 = fig._badge_box
    own = set(fig._badge_texts)
    m = 0.04
    for t in fig.findobj(Text):
        if t in own or not t.get_visible() or not t.get_text().strip():
            continue
        bb = t.get_window_extent(renderer)
        tx0, ty0, tx1, ty1 = bb.x0 / fig.dpi, bb.y0 / fig.dpi, bb.x1 / fig.dpi, bb.y1 / fig.dpi
        overlap = tx0 < x1 + m and tx1 > x0 - m and ty0 < y1 + m and ty1 > y0 - m
        assert not overlap, f"{name}: text overlaps the split badge: {t.get_text()[:60]!r}"


def xlims(vals, pad=0.06, lo_bound=None):
    a, b = min(vals), max(vals)
    span = b - a if b > a else 0.01
    return a - pad * span, b + pad * span


def dot_panel(ax, items, models, const, xlabel, title):
    """items: DataFrame of model rows (one per family). models: top-to-bottom list of families."""
    n = len(models)
    vals = []
    for _, r in items.iterrows():
        vals += [r["value"], r["ci_lo"], r["ci_hi"]]
    if const is not None:
        vals.append(const["value"])
    vals = [v for v in vals if isnum(v)]
    lo, hi = xlims(vals, 0.07)
    ax.set_xlim(lo, hi + (hi - lo) * 0.06)
    ax.set_ylim(-0.7, n - 0.1 + 0.55)
    clean_axes(ax)
    best = items.loc[items["value"].idxmin(), "model"] if len(items) else None
    for i, fam in enumerate(models):
        y = n - 1 - i
        q = items[items["model"] == fam]
        if q.empty:
            ax.text((lo + hi) / 2, y, "not run", color=MUTED, fontsize=8, style="italic", ha="center", va="center")
            continue
        r = q.iloc[0]
        col, mk = fam_style(fam)
        draw_interval(ax, y, r["value"], r["ci_lo"], r["ci_hi"], col, mk)
        if fam == best:
            ax.text(r["value"], y + 0.2, f"{r['value']:.3f}", color=INK, fontsize=8, va="bottom", ha="center", fontweight="bold")
    if const is not None:
        cx = const["value"]
        ax.axvline(cx, color=MUTED, lw=1.2, ls=(0, (5, 3)), zorder=2)
        ha = "left" if cx < (lo + hi) / 2 else "right"
        off = (hi - lo) * 0.012 * (1 if ha == "left" else -1)
        ax.text(cx + off, n - 0.15 + 0.2, f"constant {cx:.3f}", color=MUTED, fontsize=8, ha=ha, va="center")
    ax.set_yticks(range(n))
    ax.set_yticklabels([FAM_SHORT[m] for m in reversed(models)])
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left")


def fig_headline(df):
    fig = plt.figure(figsize=(14, 9))
    titles(fig, PAGES["headline"]["split"], PAGES["headline"]["title"],
           "Test split (l = 47-60 deg). Round 1: cell D, buffer 0, labels v3.1. Rounds 2+3: shared clumps, sample B, labels v3.2 "
           "(mean class: round-2 regressors). Lower is better.")
    d = df[df["section"] == "1_headline_test"]
    rows_ev = [EV_R1, EV_B]
    gs = fig.add_gridspec(2, 3, left=0.145, right=0.985, top=0.835, bottom=0.215, hspace=0.78, wspace=0.10)
    tasks = [("presence", "Presence (has a YSO): log loss", "log loss  (lower is better)"),
             ("binary_class", "Binary class (Class I vs II): log loss", "log loss  (lower is better)"),
             ("mean_class", "Mean class: RMSE", "RMSE  (lower is better)")]
    banners = []
    for ri, ev in enumerate(rows_ev):
        sub = d[d["evaluation_set"] == ev]
        models = [f for f in FAM_ORDER if f in set(sub[sub["role"] == "model"]["model"])]
        axes_row = []
        for ci_, (task, ttl, xl) in enumerate(tasks):
            ax = fig.add_subplot(gs[ri, ci_])
            it = sub[(sub["task"] == task) & (sub["role"] == "model")]
            cs = sub[(sub["task"] == task) & (sub["role"] == "constant_baseline")]
            assert len(cs) == 1
            dot_panel(ax, it, models, cs.iloc[0], xl, ttl)
            if ci_ > 0:
                ax.tick_params(axis="y", labelleft=False)
            axes_row.append(ax)
        # banner above the row
        ns = {t: sub[(sub["task"] == t) & (sub["role"] == "model")]["n_rows"].dropna().unique() for t, _, _ in tasks}
        if ri == 0:
            txt = ("ROUND 1 TEST  |  cell D, buffer 0, labels v3.1  |  scored 21 Nov (trees, neural, hand-written) and 26 Nov (TabPFN)  |  "
                   f"n = {fmt_n(ns['presence'][0])} (presence), {fmt_n(ns['binary_class'][0])} (binary class), {fmt_n(ns['mean_class'][0])} (mean class)")
        else:
            nm = sub[(sub["task"] == "mean_class") & (sub["role"] == "model")].groupby("model")["n_rows"].first()
            n_cat = int(nm["LightGBM"])
            n_img = int(nm["ConvNeXt-Tiny allsub probe"])
            txt = ("ROUNDS 2+3 TEST  |  shared clumps, sample B, scored once on 1 Dec  |  "
                   f"n = {fmt_n(ns['presence'][0])} (presence), {fmt_n(ns['binary_class'][0])} (binary class); "
                   f"mean class: catalogue n = {fmt_n(n_cat)}, image models and constant n = {fmt_n(n_img)}")
        pos = axes_row[0].get_position()
        fig.text(0.012, pos.y1 + 0.052, txt, fontsize=9, fontweight="bold", color=INK, ha="left", va="center")
    # legend
    handles = []
    for fam in FAM_ORDER:
        col, mk = fam_style(fam)
        handles.append(Line2D([0], [0], marker=mk, color=col, lw=2, ms=7.5, mec=col, label=FAM_SHORT[fam]))
    handles.append(Line2D([0], [0], color=MUTED, lw=1.2, ls=(0, (5, 3)), label="constant (base-rate) prediction"))
    leg = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.075), ncol=6, frameon=False, fontsize=8.5, columnspacing=1.6,
                     handletextpad=0.5)
    for t in leg.get_texts():
        t.set_color(INK)
    fig.text(0.012, 0.066, "Dot = value, bar = 95% cluster-bootstrap interval; bold number = best model in the panel. Catalogue neural net and TabPFN: mean of 3 seeds.",
             fontsize=7.8, color=MUTED, ha="left", va="center")
    fig.text(0.012, 0.034, "Round-1 trees use the frozen week-9 settings chosen by macro-F1 (presence: original LightGBM and fully grown forest, hence LightGBM's high log loss); rounds 2+3 use the log-loss-optimal settings.",
             fontsize=7.8, color=MUTED, ha="left", va="center")
    fig.text(0.012, 0.050, "The two rows are different clumps with different base rates: compare models within a row, never across rows. "
                           f"Sample A (almost the same clumps as B) is in the table pages \"{TABLE_TITLE['test_headline']}\".",
             fontsize=7.8, color=MUTED, ha="left", va="center")
    return fig


def fig_paired(df):
    fig = plt.figure(figsize=(14, 9))
    pt = df[df["section"] == "2_paired_test"].copy()
    n_boot = int(re.search(r"(\d+) replicates", pt.iloc[0]["note"]).group(1))
    titles(fig, PAGES["paired"]["split"], PAGES["paired"]["title"],
           f"Test split, shared clumps (samples A, B), labels v3.2. Paired cluster bootstrap ({n_boot:,} replicates), 95% intervals. "
           "Difference = first − second; negative favours the first.",
           badge_note="C3 panel also shows validation (hollow)")
    pt["comparison"] = pt["model"].str.split(":").str[0]
    pv = df[df["section"] == "2_paired_c3_validation"].copy()
    pv["comparison"] = pv["model"].str.split(":").str[0]
    vcol = fam_style("ConvNeXt-Tiny allsub probe")[0]
    gl = fig.add_gridspec(3, 1, left=0.215, right=0.52, top=0.86, bottom=0.235, hspace=1.0, height_ratios=[4, 4, 2.2])
    gr = fig.add_gridspec(1, 1, left=0.715, right=0.975, top=0.86, bottom=0.235)

    def forest(ax, sub, label_fn, xlabel, title, left_note, right_note):
        xlabel = f"{xlabel}\n{left_note}    |    {right_note}"
        sub = sub.reset_index(drop=True)
        n = len(sub)
        lo, hi = xlims(list(sub["ci_lo"]) + list(sub["ci_hi"]) + [0.0], 0.10)
        ax.set_xlim(lo, hi)
        ax.set_ylim(-0.6, n - 0.4)
        clean_axes(ax)
        ax.axvline(0, color=INK, lw=1.0, zorder=2)
        for i, r in sub.iterrows():
            y = n - 1 - i
            draw_interval(ax, y, r["value"], r["ci_lo"], r["ci_hi"], vcol)
            if not (r["ci_lo"] < 0 < r["ci_hi"]):
                ax.text(r["ci_hi"] + (hi - lo) * 0.015, y, f"{r['value']:+.4f}", fontsize=8, color=INK, va="center", ha="left", fontweight="bold")
        ax.set_yticks(range(n))
        ax.set_yticklabels([label_fn(r) for _, r in sub.iterrows()][::-1])
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc="left")

    def lab(r):
        t = {"presence": "presence", "binary_class": "binary class", "mean_class": "mean class"}[r["task"]]
        return f"{t}, sample {r['sample']}  (n = {fmt_n(r['n_rows'])})"

    c1 = pt[pt["comparison"] == "C1"].sort_values(["task", "sample"], ascending=[False, True])
    c1 = pd.concat([c1[c1["task"] == "presence"], c1[c1["task"] == "binary_class"]])
    ax1 = fig.add_subplot(gl[0])
    forest(ax1, c1, lab, "Δ log loss  (ConvNeXt allsub − LightGBM)", "C1  ConvNeXt allsub vs best catalogue model (LightGBM, log-loss-optimal)",
           "← ConvNeXt better", "LightGBM better →")
    c2 = pt[(pt["comparison"] == "C2") & (pt["task"] != "mean_class")]
    c2 = pd.concat([c2[c2["task"] == "presence"], c2[c2["task"] == "binary_class"]])
    ax2 = fig.add_subplot(gl[1])
    forest(ax2, c2, lab, "Δ log loss  (ConvNeXt allsub − brightness control)", "C2  ConvNeXt allsub vs allsub brightness control (image clumps)",
           "← ConvNeXt better", "brightness better →")
    c2m = pt[(pt["comparison"] == "C2") & (pt["task"] == "mean_class")]
    ax3 = fig.add_subplot(gl[2])
    forest(ax3, c2m, lab, "Δ RMSE  (ConvNeXt allsub − brightness control)", "C2  mean class (RMSE)", "← ConvNeXt better", "brightness better →")
    # C3: validation (hollow) vs test (filled)
    c3t = pt[pt["comparison"] == "C3"]
    order = []
    for key in ["C3: brightness v1 − LightGBM (log-loss-opt.)", "C3: brightness nosub − LightGBM (log-loss-opt.)",
                "C3: brightness v1 − ConvNeXt allsub", "C3: brightness nosub − ConvNeXt allsub"]:
        for S in ("A", "B"):
            order.append((key, S))
    axc = fig.add_subplot(gr[0])
    n = len(order)
    allv = list(c3t["ci_lo"]) + list(c3t["ci_hi"]) + list(pv[pv["comparison"] == "C3"]["ci_lo"]) + list(pv[pv["comparison"] == "C3"]["ci_hi"]) + [0.0]
    lo, hi = xlims(allv, 0.08)
    axc.set_xlim(lo, hi)
    axc.set_ylim(-0.6, n - 0.4)
    clean_axes(axc)
    axc.axvline(0, color=INK, lw=1.0, zorder=2)
    gcol, gmk = fam_style("Brightness control")
    flips = True
    labels = []
    for i, (key, S) in enumerate(order):
        y = n - 1 - i
        t = c3t[(c3t["model"] == key) & (c3t["sample"] == S)].iloc[0]
        v = pv[(pv["model"] == key) & (pv["sample"] == S)].iloc[0]
        draw_interval(axc, y + 0.17, v["value"], v["ci_lo"], v["ci_hi"], gcol, gmk, filled=False, ms=7)
        draw_interval(axc, y - 0.17, t["value"], t["ci_lo"], t["ci_hi"], gcol, gmk, filled=True, ms=7)
        flips = flips and v["value"] < 0 < t["value"]
        nm = key.replace("C3: ", "").replace(" (log-loss-opt.)", "")
        labels.append(f"{nm}  ·  {S}")
        if i % 2 == 1 and i < n - 1:
            axc.axhline(y - 0.5, color=GRID, lw=0.8)
    axc.set_yticks(range(n))
    axc.set_yticklabels(labels[::-1], fontsize=8)
    axc.set_xlabel("Δ presence log loss  (first − second)\n← first better    |    second better →")
    axc.set_title("C3  location-shortcut check: validation vs test", loc="left")
    h = [Line2D([0], [0], marker=gmk, color=gcol, lw=2, ms=7, mfc="white", mec=gcol, mew=1.4, label="validation (dry run)"),
         Line2D([0], [0], marker=gmk, color=gcol, lw=2, ms=7, mfc=gcol, mec=gcol, label="test (1 Dec)")]
    # legend + notes
    hc = [Line2D([0], [0], marker="o", color=vcol, lw=2, ms=7.5, label="ConvNeXt allsub probe is the first model (C1, C2)"),
          Line2D([0], [0], marker=gmk, color=gcol, lw=2, ms=7, label="brightness control is the first model (C3)")] + h + \
         [Line2D([0], [0], color=INK, lw=1.0, label="zero (no difference)")]
    fig.legend(handles=hc, loc="lower left", bbox_to_anchor=(0.012, 0.085), ncol=5, frameon=False, fontsize=8.3, columnspacing=1.5)
    fig.text(0.012, 0.062, "Bold number: the interval excludes zero. C1 uses the shared clumps (catalogue and image on the same clumps); C2 uses the image clumps (every clump with a usable image).",
             fontsize=7.8, color=MUTED, ha="left", va="center")
    if flips:
        fig.text(0.012, 0.046, "C3: in all 8 rows the unsubtracted-brightness difference is negative on validation and positive on test. C1 and C2 are test only.",
                 fontsize=7.8, color=MUTED, ha="left", va="center")
    return fig


def fig_week11(df):
    fig = plt.figure(figsize=(14, 9))
    n_val = int(df[df["section"] == "3_week11_fusion"]["n_rows"].iloc[0])
    titles(fig, PAGES["week11"]["split"], PAGES["week11"]["title"],
           f"Validation split, shared clumps, sample B ({n_val:,} clumps), presence, labels v3.2. Post-test work: optimistic, settings chosen on these same clumps.")
    vcol = fam_style("ConvNeXt-Tiny allsub probe")[0]
    bcol = fam_style("LightGBM")[0]
    gs = fig.add_gridspec(2, 2, left=0.215, right=0.975, top=0.86, bottom=0.255, hspace=0.78, wspace=0.50)
    ref = df[df["section"] == "3_week11_reference"]
    lgbm = ref[(ref["model"] == "LightGBM")].iloc[0]
    const = ref[ref["role"] == "constant_baseline"].iloc[0]
    # (a) last-block levels
    ax = fig.add_subplot(gs[0, 0])
    lb = df[df["section"] == "3_week11_last_block"]
    a1 = lb[lb["evaluation_set"].str.contains("attempt 1")]
    a2 = lb[lb["evaluation_set"].str.contains("attempt 2")]
    order = list(a2["model"])
    n = len(order)
    vals = list(lb["value"]) + [lgbm["value"]]
    lo, hi = xlims(vals, 0.12)
    ax.set_xlim(lo, hi + (hi - lo) * 0.18)
    ax.set_ylim(-0.7, n - 0.3)
    clean_axes(ax)
    ax.axvline(lgbm["value"], color=bcol, lw=1.2, ls=(0, (5, 3)), zorder=2)
    ax.text(lgbm["value"] + (hi - lo) * 0.012, n - 0.5, f"LightGBM {lgbm['value']:.4f}", color=MUTED, fontsize=8, ha="left", va="center")
    for i, m in enumerate(order):
        y = n - 1 - i
        r1 = a1[a1["model"] == m].iloc[0]
        r2 = a2[a2["model"] == m].iloc[0]
        draw_interval(ax, y + 0.16, r1["value"], np.nan, np.nan, vcol, "o", filled=False, ms=7.5)
        draw_interval(ax, y - 0.16, r2["value"], np.nan, np.nan, vcol, "o", filled=True, ms=7.5)
    ax.set_yticks(range(n))
    ax.set_yticklabels(order[::-1])
    ax.set_xlabel("validation log loss  (lower is better)")
    ax.set_title("(a) Last-block fine-tuning: log loss", loc="left")
    ax.annotate(f"constant {const['value']:.3f}  →\n(off scale)", xy=(1.0, 0.02), xycoords="axes fraction", fontsize=7.6, color=MUTED, ha="right", va="bottom")
    # (b) last-block paired
    ax = fig.add_subplot(gs[0, 1])
    pb = df[df["section"] == "3_week11_last_block_paired"]
    p1 = pb[pb["evaluation_set"].str.contains("attempt 1")]
    p2 = pb[pb["evaluation_set"].str.contains("attempt 2")]
    order = list(p2["model"])
    n = len(order)
    lo, hi = xlims(list(pb["ci_lo"]) + list(pb["ci_hi"]) + [0.0], 0.10)
    ax.set_xlim(lo, hi)
    ax.set_ylim(-0.7, n - 0.3)
    clean_axes(ax)
    ax.axvline(0, color=INK, lw=1.0, zorder=2)
    for i, m in enumerate(order):
        y = n - 1 - i
        r1 = p1[p1["model"] == m].iloc[0]
        r2 = p2[p2["model"] == m].iloc[0]
        draw_interval(ax, y + 0.16, r1["value"], r1["ci_lo"], r1["ci_hi"], vcol, "o", filled=False, ms=7)
        draw_interval(ax, y - 0.16, r2["value"], r2["ci_lo"], r2["ci_hi"], vcol, "o", filled=True, ms=7)
    ax.set_yticks(range(n))
    ax.set_yticklabels(order[::-1], fontsize=8)
    ax.set_xlabel("Δ validation log loss  (first − second)\n← first better    |    second better →")
    ax.set_title("(b) Paired differences, 95% cluster interval", loc="left")
    # (c) fusion levels
    ax = fig.add_subplot(gs[1, 0])
    fu = df[df["section"] == "3_week11_fusion"]
    rows_def = [("Linear head", "Linear head, image only", "Linear head, image + catalogue"),
                ("MLP (mean of 3 seeds)", "MLP mean of seeds, image only", "MLP mean of seeds, image + catalogue")]
    n = 2
    vals = list(fu["value"]) + [lgbm["value"]]
    lo, hi = xlims(vals, 0.10)
    ax.set_xlim(lo, hi + (hi - lo) * 0.05)
    ax.set_ylim(-0.7, n - 0.3)
    clean_axes(ax)
    ax.axvline(lgbm["value"], color=bcol, lw=1.2, ls=(0, (5, 3)), zorder=2)
    ax.text(lgbm["value"] + (hi - lo) * 0.012, n - 0.5, f"LightGBM {lgbm['value']:.4f}", color=MUTED, fontsize=8, ha="left", va="center")
    for i, (lab, m_img, m_cat) in enumerate(rows_def):
        y = n - 1 - i
        ri = fu[fu["model"] == m_img].iloc[0]
        rc = fu[fu["model"] == m_cat].iloc[0]
        draw_interval(ax, y + 0.16, ri["value"], np.nan, np.nan, vcol, "o", filled=True, ms=8)
        draw_interval(ax, y - 0.16, rc["value"], np.nan, np.nan, vcol, "s", filled=True, ms=7.5)
        if i == 1:
            for sd in (42, 17, 103):
                si = fu[fu["model"] == f"MLP seed {sd}, image only"].iloc[0]
                sc = fu[fu["model"] == f"MLP seed {sd}, image + catalogue"].iloc[0]
                ax.plot([si["value"]], [y + 0.16], marker="|", ms=8, color=vcol, mew=1.3, ls="none", zorder=3)
                ax.plot([sc["value"]], [y - 0.16], marker="|", ms=8, color=vcol, mew=1.3, ls="none", zorder=3)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in rows_def][::-1])
    ax.set_xlabel("validation log loss  (lower is better)")
    ax.set_title("(c) Fusion: image only vs image + catalogue", loc="left")
    ax.annotate(f"constant {const['value']:.3f}  →\n(off scale)", xy=(1.0, 0.02), xycoords="axes fraction", fontsize=7.6, color=MUTED, ha="right", va="bottom")
    # (d) fusion paired
    ax = fig.add_subplot(gs[1, 1])
    fp = df[df["section"] == "3_week11_fusion_paired"].reset_index(drop=True)
    n = len(fp)
    lo, hi = xlims(list(fp["ci_lo"]) + list(fp["ci_hi"]) + [0.0], 0.10)
    ax.set_xlim(lo, hi)
    ax.set_ylim(-0.6, n - 0.4)
    clean_axes(ax)
    ax.axvline(0, color=INK, lw=1.0, zorder=2)
    for i, r in fp.iterrows():
        y = n - 1 - i
        draw_interval(ax, y, r["value"], r["ci_lo"], r["ci_hi"], vcol, "s", ms=6.5)
        if not (r["ci_lo"] < 0 < r["ci_hi"]) and r["value"] < 0:
            ax.text(r["ci_hi"] + (hi - lo) * 0.03, y, f"{r['value']:+.4f}  [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]", fontsize=8, color=INK, va="center", ha="left", fontweight="bold")
    ax.set_yticks(range(n))
    ax.set_yticklabels(list(fp["model"])[::-1], fontsize=8)
    ax.set_xlabel("Δ validation log loss  (first − second)\n← first better    |    second better →")
    ax.set_title("(d) Does adding the catalogue help? Paired, 95% cluster", loc="left")
    lbs = df[df["section"] == "3_week11_last_block"]
    maxdiff = re.search(r"within ([0-9.e+-]+)", lbs[lbs["evaluation_set"].str.contains("attempt 1")].iloc[0]["note"]).group(1)
    h = [Line2D([0], [0], marker="o", color=vcol, lw=0, ms=7.5, mfc="white", mec=vcol, mew=1.4, label="last-block attempt 1 (6 Dec, head-objective bug)"),
         Line2D([0], [0], marker="o", color=vcol, lw=0, ms=7.5, label="last-block attempt 2 (7 Dec, corrected); fusion: image only"),
         Line2D([0], [0], marker="s", color=vcol, lw=0, ms=7, label="fusion: image + 14 catalogue features"),
         Line2D([0], [0], marker="|", color=vcol, lw=0, ms=8, mew=1.3, label="single MLP seed (c)"),
         Line2D([0], [0], color=bcol, lw=1.2, ls=(0, (5, 3)), label="LightGBM reference"),
         Line2D([0], [0], color=INK, lw=1.0, label="zero (no difference)")]
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(0.012, 0.098), ncol=3, frameon=False, fontsize=8.3, columnspacing=1.6)
    fig.text(0.012, 0.075, f"(a), (b): in attempt 1 every arm scores the same as the frozen head to within {maxdiff}; the head objective was wrong (see the 7 Dec review). "
                           "Fine-tune A / B: block learning rates in the labels.", fontsize=7.8, color=MUTED, ha="left", va="center")
    fig.text(0.012, 0.058, "(c), (d): linear = L2 logistic head; MLP = 16-unit network. LightGBM reference from the fusion notebook's saved prediction; the constant "
                           "(shared-train base rate) from the validation dry run of the 1 Dec scoring.", fontsize=7.8, color=MUTED, ha="left", va="center")
    fig.text(0.012, 0.041, "Level plots (a), (c) carry no interval: the sources give intervals for paired differences only.", fontsize=7.8, color=MUTED, ha="left", va="center")
    return fig


def fig_ablation_mean_class(df):
    fig = plt.figure(figsize=(14, 9))
    ab = df[df["section"] == "4_ablation_mean_class"]
    n_clump = int(ab["n_rows"].dropna().iloc[0])
    n_blocks = int(re.search(r"\((\d+) blocks", ab.iloc[0]["note"]).group(1))
    titles(fig, PAGES["abl_mean"]["split"], PAGES["abl_mean"]["title"],
           f"Validation split, sample B ({n_clump} clumps in {n_blocks} sky blocks), buffer 0, round-2 mean-class inputs, labels v3.1. Post-test work; optimistic.")
    dl = ab[ab["metric"] == "delta_rmse"]
    vd = ab[ab["metric"] == "verdict"]
    lv = df[df["section"] == "4_ablation_mean_class_rmse_levels"]
    gate = df[df["section"] == "4_ablation_mean_class_gate"]
    groups = list(vd["source_key"].str.extract(r"group=([^ ]+)")[0])
    gs = fig.add_gridspec(1, 2, left=0.2, right=0.975, top=0.86, bottom=0.27, wspace=0.55, width_ratios=[1.35, 1])
    ax = fig.add_subplot(gs[0, 0])
    n = len(groups)
    lo, hi = xlims(list(dl["ci_lo"]) + list(dl["ci_hi"]) + [0.0], 0.06)
    ax.set_xlim(lo, hi + (hi - lo) * 0.30)
    ax.set_ylim(-0.6, n - 0.4)
    clean_axes(ax)
    ax.axvline(0, color=INK, lw=1.0, zorder=2)
    for gi, grp in enumerate(groups):
        y = n - 1 - gi
        for mi, (fam, off) in enumerate((("LightGBM", 0.17), ("Random forest", -0.17))):
            r = dl[(dl["model"] == fam) & (dl["source_key"].str.contains(f"group={grp} "))].iloc[0]
            col, mk = fam_style(fam)
            draw_interval(ax, y + off, r["value"], r["ci_lo"], r["ci_hi"], col, mk)
        v = vd[vd["source_key"].str.contains(f"group={grp} ")].iloc[0]["note"]
        txt = "important" if v == "important" else ("removal improves" if v == "removal_improves" else "not detected")
        ax.text(hi + (hi - lo) * 0.05, y, txt, fontsize=9, color=INK, va="center", ha="left", fontweight="bold" if v == "important" else "normal")
        if gi < n - 1:
            ax.axhline(y - 0.5, color=GRID, lw=0.8)
    ax.text(hi + (hi - lo) * 0.05, n - 0.45, "verdict", fontsize=8, color=MUTED, ha="left", va="bottom")
    ylabels = []
    for grp in groups:
        feats = vd[vd["source_key"].str.contains(f"group={grp} ")].iloc[0]["cohort"].split(": ", 1)
        ylabels.append(f"{feats[0]}\n" + "\n".join(textwrap.wrap(feats[1], 34)))
    ax.set_yticks(range(n))
    ax.set_yticklabels(ylabels[::-1], fontsize=8.3)
    ax.set_xlabel("Δ RMSE when the group is removed  (positive: worse without it)")
    ax.set_title("Leave-one-group-out, 0.5° sky-block 95% interval", loc="left")
    h = [Line2D([0], [0], marker="o", color=fam_style(f)[0], lw=2, ms=7.5, label=f) for f in ("LightGBM", "Random forest")]
    ax.legend(handles=h, loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=8)
    # right: RMSE levels
    ax2 = fig.add_subplot(gs[0, 1])
    rows_l = [("full model", None)] + [(GROUPLAB(g), g) for g in groups]
    m = len(rows_l)
    cst = lv[lv["role"] == "constant_baseline"].iloc[0]["value"]
    vals = list(lv["value"])
    lo2, hi2 = xlims(vals, 0.06)
    ax2.set_xlim(lo2, hi2)
    ax2.set_ylim(-0.6, m - 0.4)
    clean_axes(ax2)
    ax2.axvline(cst, color=MUTED, lw=1.2, ls=(0, (5, 3)), zorder=2)
    ax2.text(cst - (hi2 - lo2) * 0.012, m - 0.55, f"constant {cst:.4f}", fontsize=8, color=MUTED, ha="right", va="center")
    for i, (lab, g) in enumerate(rows_l):
        y = m - 1 - i
        for fam, off in (("LightGBM", 0.17), ("Random forest", -0.17)):
            if g is None:
                r = lv[(lv["role"] == "full_model") & (lv["model"] == fam)].iloc[0]
            else:
                r = lv[(lv["role"] == "model") & (lv["model"] == fam) & (lv["source_key"].str.contains(f"feature_set=drop_group_{g},"))].iloc[0]
            col, mk = fam_style(fam)
            draw_interval(ax2, y + off, r["value"], np.nan, np.nan, col, mk)
    ax2.set_yticks(range(m))
    ax2.set_yticklabels([r[0] for r in rows_l][::-1], fontsize=8.3)
    ax2.set_xlabel("validation RMSE  (lower is better)")
    ax2.set_title("RMSE with the group removed", loc="left")
    # notes
    gl = gate.set_index("model")
    notes = [
        "Rule (pre-registered): a group is 'important' only if the sky-block interval of ΔRMSE lies above zero for both models; otherwise 'not detected' "
        "(with few validation clumps this means not detected, not shown to be useless).",
        f"Reproduction gate against the round-2 models passed for both (|ΔRMSE| {gl.loc['LightGBM', 'value']:.1e} LightGBM, {gl.loc['Random forest', 'value']:.1e} random forest). "
        "Statistic: 3-seed mean of the validation RMSE of predictions clipped to [1, 2].",
        f"The presence and binary-class catalogue ablation (Runs/2026-12-09_catalogue_ablation_colab) is on the pages {ref('abl_pb')} and {ref('abl_grp')}.",
    ]
    y = 0.16
    for t in notes:
        for k, ln in enumerate(textwrap.wrap(t, 225)):  # wrapped so a long page reference cannot run off the page
            fig.text(0.012 if k == 0 else 0.019, y, ln, fontsize=8, color=MUTED, ha="left", va="center")
            y -= 0.026
    return fig


def GROUPLAB(grp):
    return GROUP_LABEL[grp]


# --------------------------------------------------------------------------------------------------------------
# Pages 5 and 6: catalogue ablation, presence and binary class (validation only)
# --------------------------------------------------------------------------------------------------------------
ABL2_OFFS = [("LightGBM", 0.26), ("Linear (logistic / L2)", 0.0), ("Random forest", -0.26)]
NOTE_WRAP = 238


def abl2_frame(df, section):
    d = df[df["section"] == section].copy()
    d["fset"] = d["source_key"].str.extract(r"feature_set=([^,]+),")[0]
    return d


def abl2_scope(d):
    """clumps and sky blocks per task and the scope string, read back from the CSV rows."""
    nn, nb = {}, {}
    for t in ("presence", "binary_class"):
        q = d[(d["task"] == t) & (d["metric"] == "delta_log_loss")]
        nn[t] = int(q["n_rows"].iloc[0])
        nb[t] = int(re.search(r"\((\d+) blocks", q.iloc[0]["note"]).group(1))
    m = re.search(r"sample (\w) validation clumps, cell (\w) buffer (\d+), labels (v[0-9.]+)", d[d["metric"] == "delta_log_loss"].iloc[0]["cohort"])
    return nn, nb, m.groups()


def abl2_panel(ax, sub, fsets, ypos, ylim, xlabel, title, xpad):
    sub = sub[sub["metric"] == "delta_log_loss"]
    lo, hi = xlims(list(sub["ci_lo"]) + list(sub["ci_hi"]) + [0.0], 0.04)
    xr = hi - lo
    ax.set_xlim(lo, hi + xr * xpad)
    ax.set_ylim(*ylim)
    clean_axes(ax)
    ax.axvline(0, color=INK, lw=1.0, zorder=2)
    for fs, y in zip(fsets, ypos):
        for fam, off in ABL2_OFFS:
            r = sub[(sub["model"] == fam) & (sub["fset"] == fs)]
            assert len(r) == 1, (fam, fs, len(r))
            r = r.iloc[0]
            col, mk = fam_style(fam)
            draw_interval(ax, y + off, r["value"], r["ci_lo"], r["ci_hi"], col, mk, filled=(fam != "Random forest"), ms=6.3, lw=1.8)
            if not (r["ci_lo"] < 0 < r["ci_hi"]):
                # label to the right of the interval; an interval wholly below zero is labelled just right of the zero line
                ax.text(max(r["ci_hi"], 0.0) + xr * 0.012, y + off, f"{r['value']:+.4f}", fontsize=7.2, color=INK, va="center", ha="left", fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left")
    return lo, hi


def abl2_legend(fig, y):
    rf = fam_style("Random forest")[0]
    h = [Line2D([0], [0], marker="o", color=fam_style("LightGBM")[0], lw=2, ms=7, label="LightGBM"),
         Line2D([0], [0], marker="o", color=fam_style("Linear (logistic / L2)")[0], lw=2, ms=7, label="Linear (logistic / L2)"),
         Line2D([0], [0], marker="o", color=rf, lw=2, ms=7, mfc="white", mec=rf, mew=1.4, label="Random forest (hollow: descriptive only, not a decision model)"),
         Line2D([0], [0], color=INK, lw=1.0, label="zero (no difference)")]
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(0.012, y), ncol=4, frameon=False, fontsize=8.3, columnspacing=1.8)


def write_notes(fig, notes, y0, dy):
    y = y0
    for t in notes:
        for k, ln in enumerate(textwrap.wrap(t, NOTE_WRAP)):
            fig.text(0.012 if k == 0 else 0.019, y, ln, fontsize=7.8, color=MUTED, ha="left", va="center")
            y -= dy
    return y


def fig_ablation_presence_binary(df):
    fig = plt.figure(figsize=(14, 9))
    d = abl2_frame(df, ABL2_SEC_LOGO)
    nn, nb, (S, cell, buf, labv) = abl2_scope(d)
    titles(fig, PAGES["abl_pb"]["split"], PAGES["abl_pb"]["title"],
           f"Validation split, sample {S}, cell {cell} buffer {buf}, labels {labv}, round-3 models at fixed settings (LightGBM, L2 linear, random forest). "
           "Post-test work; optimistic.")
    fig.text(0.012, 0.913, f"Presence: {fmt_n(nn['presence'])} validation clumps in {nb['presence']} sky blocks (pre-registered verdict).  "
                           f"Binary class: {fmt_n(nn['binary_class'])} clumps in {nb['binary_class']} sky blocks (descriptive only).",
             fontsize=9.5, color=MUTED, ha="left", va="center")
    vd = d[d["metric"] == "verdict"]
    groups = list(vd["source_key"].str.extract(r"group=([^ ]+)")[0])
    n = len(groups)
    fsets = [f"drop_group_{g}" for g in groups]
    ypos = [n - 1 - i for i in range(n)]
    ylim = (-0.6, n - 0.4)
    gs = fig.add_gridspec(1, 2, left=0.2, right=0.975, top=0.84, bottom=0.345, wspace=0.12)
    # left: presence
    ax = fig.add_subplot(gs[0, 0])
    lo, hi = abl2_panel(ax, d[d["task"] == "presence"], fsets, ypos, ylim,
                        "Δ log loss when the group is removed  (positive: worse without it)", "Presence (primary): pre-registered verdict", 0.50)
    for gi, grp in enumerate(groups):
        y = ypos[gi]
        v = vd[vd["source_key"].str.contains(f"group={grp} ")].iloc[0]["note"]
        txt = "important" if v == "important" else ("removal improves" if v == "removal_improves" else "not detected")
        ax.text(0.985, y, txt, transform=ax.get_yaxis_transform(), fontsize=9, color=INK, va="center", ha="right", fontweight="bold" if v == "important" else "normal")
        if gi < n - 1:
            ax.axhline(y - 0.5, color=GRID, lw=0.8)
    ax.text(0.985, n - 0.45, "verdict", transform=ax.get_yaxis_transform(), fontsize=8, color=MUTED, ha="right", va="bottom")
    ylabels = []
    for grp in groups:
        feats = vd[vd["source_key"].str.contains(f"group={grp} ")].iloc[0]["cohort"].split(": ", 1)
        ylabels.append(f"{feats[0]}\n" + "\n".join(textwrap.wrap(feats[1], 34)))
    ax.set_yticks(ypos)
    ax.set_yticklabels(ylabels, fontsize=8.3)
    # right: binary class
    ax2 = fig.add_subplot(gs[0, 1])
    abl2_panel(ax2, d[d["task"] == "binary_class"], fsets, ypos, ylim,
               "Δ log loss when the group is removed  (positive: worse without it)", "Binary class: descriptive only, no verdict", 0.12)
    for gi in range(n - 1):
        ax2.axhline(ypos[gi] - 0.5, color=GRID, lw=0.8)
    ax2.set_yticks(ypos)
    ax2.set_yticklabels([g.split("_")[0] for g in groups], fontsize=8.3, color=MUTED)
    abl2_legend(fig, 0.262)
    # notes
    lv = df[df["section"] == ABL2_SEC_LEVELS]
    gt = df[df["section"] == ABL2_SEC_GATE]

    def lvl(task, fam):
        return lv[(lv["task"] == task) & (lv["model"] == fam) & (lv["role"] == "full_model")].iloc[0]["value"]

    def cst(task):
        return lv[(lv["task"] == task) & (lv["role"] == "constant_baseline")].iloc[0]["value"]

    def gab(task, fam):
        return gt[(gt["task"] == task) & (gt["model"] == fam)].iloc[0]

    fams = [m[0] for m in ABL2_MODELS]
    lev = "; ".join(f"{t_lab} " + ", ".join(f"{lvl(t, f):.4f}" for f in fams) + f" (constant {cst(t):.4f})" for t, t_lab in (("presence", "presence"), ("binary_class", "binary class")))
    tol = {f: re.search(r"tolerance ([0-9.e+-]+)", gab("presence", f)["note"]).group(1) for f in fams}
    ok = all(re.search(r"status reproduced", gab(t, f)["note"]) for t in ("presence", "binary_class") for f in fams)
    gtxt = "; ".join(f"{t_lab} " + ", ".join(f"{gab(t, f)['value']:.1e}" for f in fams) for t, t_lab in (("presence", "presence"), ("binary_class", "binary class")))
    notes = [
        "Δ = validation log loss with the group removed minus the full 14-feature model (3-seed mean, the same fixed round-3 settings for every set); positive = worse without the group. "
        "Interval: 0.5° sky-block paired bootstrap, 95%, 2,000 draws, finite validation sample only. Bold number: the interval excludes zero. The two panels have separate x scales. "
        "Filled markers: the two decision models of the presence rule; hollow: random forest.",
        "Rule (pre-registered, presence only): a group is 'important' only if the sky-block interval of Δ log loss lies above zero for BOTH decision models (LightGBM and linear); "
        "otherwise 'not detected' ('removal improves' would need the interval below zero for both). Random forest and every binary-class result are descriptive only: no verdict.",
        f"Full 14-feature log loss (LightGBM, linear, random forest): {lev}.",
        f"Reproduction gate (full set against round 3, |Δ log loss| of the 3-seed mean; tolerances {tol['LightGBM']}, {tol['Linear (logistic / L2)']}, {tol['Random forest']}) "
        f"for LightGBM, linear, random forest: {gtxt}; {'all six passed' if ok else 'NOT all passed'}.",
        f"The 70 µm controls (det70 only, full minus G3 plus det70) and the group-only sets are on the page {ref('abl_grp')}; every plotted value is a row of results_overview.csv, in the table pages \"{TABLE_TITLE['val_ablations']}\".",
    ]
    write_notes(fig, notes, 0.232, 0.0205)
    return fig


def fig_ablation_groups_70um(df):
    fig = plt.figure(figsize=(14, 9))
    d = abl2_frame(df, ABL2_SEC_ONLY)
    nn, nb, (S, cell, buf, labv) = abl2_scope(d)
    titles(fig, PAGES["abl_grp"]["split"], PAGES["abl_grp"]["title"],
           f"Validation split, sample {S}, cell {cell} buffer {buf}, labels {labv}, round-3 models at fixed settings. Change in log loss against the full 14-feature model: "
           "positive = worse than the full model. Descriptive only.")
    fig.text(0.012, 0.913, f"Presence: {fmt_n(nn['presence'])} validation clumps in {nb['presence']} sky blocks.  "
                           f"Binary class: {fmt_n(nn['binary_class'])} clumps in {nb['binary_class']} sky blocks.  Post-test work; optimistic.",
             fontsize=9.5, color=MUTED, ha="left", va="center")
    ab = df[df["section"] == ABL2_SEC_LOGO]
    vd = ab[ab["metric"] == "verdict"]
    groups = list(vd["source_key"].str.extract(r"group=([^ ]+)")[0])
    feats = {g: vd[vd["source_key"].str.contains(f"group={g} ")].iloc[0]["cohort"].split(": ", 1)[1] for g in groups}
    only = [f"only_group_{g}" for g in groups]
    ctrl = ABL2_CONTROLS
    ypos = [8.0 - i for i in range(len(only))] + [3.3 - i for i in range(len(ctrl))]
    fsets = only + ctrl
    ylim = (1.75, 9.2)
    gs = fig.add_gridspec(1, 2, left=0.2, right=0.975, top=0.84, bottom=0.345, wspace=0.12)
    ax = fig.add_subplot(gs[0, 0])
    abl2_panel(ax, d[d["task"] == "presence"], fsets, ypos, ylim, "Δ log loss vs the full 14-feature model  (positive: worse than full)",
               "Presence", 0.17)
    ax2 = fig.add_subplot(gs[0, 1])
    abl2_panel(ax2, d[d["task"] == "binary_class"], fsets, ypos, ylim, "Δ log loss vs the full 14-feature model  (positive: worse than full)",
               "Binary class", 0.17)
    for a in (ax, ax2):
        a.axhline(4.5, color=SPINE, lw=0.9)
        for y in ypos[:3] + [ypos[4]]:
            a.axhline(y - 0.5, color=GRID, lw=0.8)
        a.text(0.992, 8.78, "Group only: one group kept, the other three removed", transform=a.get_yaxis_transform(), fontsize=8, color=MUTED, ha="right", va="center", style="italic")
        a.text(0.992, 4.27, "70 µm controls", transform=a.get_yaxis_transform(), fontsize=8, color=MUTED, ha="right", va="center", style="italic")
    labels = [f"{GROUP_LABEL[g]} only\n" + "\n".join(textwrap.wrap(feats[g], 34)) for g in groups]
    labels += ["det70 only\n0/1 column: 70 µm flux present", "Full − G3 + det70\nG3 columns replaced by the flag"]
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=8.3)
    ax2.set_yticks(ypos)
    ax2.set_yticklabels(["G1 only", "G2 only", "G3 only", "G4 only", "det70 only", "full − G3\n+ det70"], fontsize=7.8, color=MUTED)
    abl2_legend(fig, 0.262)
    notes = [
        "Δ = validation log loss of the set minus the full 14-feature model (3-seed mean); positive = worse than the full 14-feature model. Interval: 0.5° sky-block paired bootstrap, 95%, "
        "2,000 draws, finite validation sample only. Bold number: the interval excludes zero. The two panels have separate x scales.",
        "Group-only sets keep one group and remove the other three. det70 only: a single 0/1 column, 'f70_1kpc is not missing' (the 70 µm detection flag). "
        "Full − G3 + det70: the 14 features with the two G3 columns (f70_1kpc, color_70_250) replaced by that flag.",
        "Every row on this page is descriptive only: no verdict is derived from group-only sets, from the 70 µm controls, from the random forest or from binary class. "
        f"The full-model log-loss levels and the reproduction gate are on the page {ref('abl_pb')}.",
    ]
    write_notes(fig, notes, 0.232, 0.0205)
    return fig


# --------------------------------------------------------------------------------------------------------------
# Test-partition catalogue ablation (post-test, exploratory): chart page and table pages (end of Part 1)
# --------------------------------------------------------------------------------------------------------------
ABT_OFFS = {3: [0.26, 0.0, -0.26], 2: [0.19, -0.19]}  # vertical offset of each model inside a group band (top to bottom)
ABT_SUB = 0.07  # test marker sits this far above, the validation marker this far below, the model's line
ABT_PANELS = [("presence", "Presence: Δ log loss", "Δ log loss when the group is removed\n(positive: worse without it)"),
              ("binary_class", "Binary class: Δ log loss", "Δ log loss when the group is removed\n(positive: worse without it)"),
              ("mean_class", "Mean class: Δ RMSE", "Δ RMSE when the group is removed\n(positive: worse without it)")]


def abt_vtxt(v):
    return "important" if v == "important" else ("removal improves" if v == "removal_improves" else "not detected")


def abt_val_row(df, task, fam, grp):
    """The existing 9 Dec validation row (section 4 for mean class, section 5 for presence and binary class) of a task, model and group."""
    if task == "mean_class":
        q = df[(df["section"] == "4_ablation_mean_class") & (df["metric"] == "delta_rmse") & (df["model"] == fam) & df["source_key"].str.contains(f"group={grp} ", regex=False)]
    else:
        q = df[(df["section"] == ABL2_SEC_LOGO) & (df["task"] == task) & (df["metric"] == "delta_log_loss") & (df["model"] == fam)
               & df["source_key"].str.contains(f"feature_set=drop_group_{grp},", regex=False)]
    assert len(q) == 1, (task, fam, grp, len(q))
    return q.iloc[0]


def abt_val_verdict(df, task, grp):
    """The 9 Dec validation verdict of a group, or None (binary class has no verdict)."""
    if task == "binary_class":
        return None
    sec = "4_ablation_mean_class" if task == "mean_class" else ABL2_SEC_LOGO
    q = df[(df["section"] == sec) & (df["task"] == task) & (df["metric"] == "verdict") & df["source_key"].str.contains(f"group={grp} ", regex=False)]
    assert len(q) == 1, (task, grp, len(q))
    return q.iloc[0]["note"]


def abt_test_row(d, task, fam, grp):
    q = d[(d["task"] == task) & (d["model"] == fam) & (d["metric"].str.startswith("delta")) & (d["source_key"].str.contains(f"feature_set=drop_group_{grp},", regex=False))]
    assert len(q) == 1, (task, fam, grp, len(q))
    return q.iloc[0]


def abt_test_verdict(d, task, grp):
    if task == "binary_class":
        return None
    q = d[(d["task"] == task) & (d["metric"] == "verdict") & d["source_key"].str.contains(f"group={grp} ", regex=False)]
    assert len(q) == 1, (task, grp, len(q))
    return q.iloc[0]["note"]


def abt_groups(d):
    vd = d[(d["metric"] == "verdict") & (d["task"] == "presence")]
    groups = list(vd["source_key"].str.extract(r"group=([^ ]+)")[0])
    feats = {g: vd[vd["source_key"].str.contains(f"group={g} ", regex=False)].iloc[0]["cohort"].split(": ", 1)[1] for g in groups}
    return groups, feats


def fig_ablation_test(df):
    fig = plt.figure(figsize=(14, 9))
    d = df[df["section"] == ABT_SEC_GROUPS]
    lv = df[df["section"] == ABT_SEC_LEVELS]
    gt = df[df["section"] == ABT_SEC_GATE]
    dl = d[d["metric"].str.startswith("delta")]
    groups, feats = abt_groups(d)
    n_t = {t: int(dl[dl["task"] == t]["n_rows"].iloc[0]) for t in ("presence", "binary_class", "mean_class")}
    n_b = {t: int(re.search(r"\((\d+) blocks", dl[dl["task"] == t].iloc[0]["note"]).group(1)) for t in n_t}
    m = re.search(r"sample (\w) test clumps, cell (\w) buffer (\d+), labels (v[0-9.]+)", dl[dl["task"] == "presence"].iloc[0]["cohort"])
    S, cell, buf, labv = m.groups()
    titles(fig, PAGES["abl_test"]["split"], PAGES["abl_test"]["title"],
           f"Test split (l = 47-60 deg), sample {S}, cell {cell} buffer {buf}. The 9 Dec models, feature sets, settings, seeds and training rows, refitted and scored on the test clumps. "
           "Post-test, exploratory.", badge_note=PAGES["abl_test"]["badge_note"])
    fig.text(0.012, 0.913, f"Presence: {fmt_n(n_t['presence'])} test clumps in {n_b['presence']} sky blocks.  Binary class: {fmt_n(n_t['binary_class'])} clumps in {n_b['binary_class']} blocks.  "
                           f"Mean class: {fmt_n(n_t['mean_class'])} clumps in {n_b['mean_class']} blocks.  Hollow markers: the 9 Dec validation result.",
             fontsize=9.5, color=MUTED, ha="left", va="center")
    n = len(groups)
    ypos = [n - 1 - i for i in range(n)]
    gs = fig.add_gridspec(1, 3, left=0.2, right=0.985, top=0.835, bottom=0.385, wspace=0.12)
    for pi, (task, title, xlabel) in enumerate(ABT_PANELS):
        ax = fig.add_subplot(gs[0, pi])
        models = [f for f, _ in ABT_MODELS[task]]
        offs = ABT_OFFS[len(models)]
        vals = [0.0]
        for g in groups:
            for fam in models:
                for r in (abt_test_row(d, task, fam, g), abt_val_row(df, task, fam, g)):
                    vals += [r["ci_lo"], r["ci_hi"], r["value"]]
        lo, hi = xlims(vals, 0.04)
        xr = hi - lo
        ax.set_xlim(lo, hi + xr * 0.10)
        ax.set_ylim(-0.5, n - 0.5)
        clean_axes(ax)
        ax.axvline(0, color=INK, lw=1.0, zorder=2)
        for gi, g in enumerate(groups):
            y = ypos[gi]
            for fam, off in zip(models, offs):
                tr, vr = abt_test_row(d, task, fam, g), abt_val_row(df, task, fam, g)
                col, mk = fam_style(fam)
                draw_interval(ax, y + off - ABT_SUB, vr["value"], vr["ci_lo"], vr["ci_hi"], col, "o", filled=False, ms=5.2, lw=1.0, z=3)
                draw_interval(ax, y + off + ABT_SUB, tr["value"], tr["ci_lo"], tr["ci_hi"], col, "o", filled=True, ms=6.3, lw=2.0, z=4)
                if not (tr["ci_lo"] < 0 < tr["ci_hi"]):
                    ax.text(max(tr["ci_hi"], 0.0) + xr * 0.012, y + off + ABT_SUB, f"{tr['value']:+.4f}", fontsize=7.2, color=INK, va="center", ha="left", fontweight="bold")
            tv, vv = abt_test_verdict(d, task, g), abt_val_verdict(df, task, g)
            if tv is not None:
                ax.text(0.99, y + 0.455, f"test: {abt_vtxt(tv)}   |   validation: {abt_vtxt(vv)}", transform=ax.get_yaxis_transform(), fontsize=7.6, color=INK, va="center", ha="right",
                        fontweight="bold" if tv == "important" else "normal", bbox=dict(fc="white", ec="none", pad=1.5), zorder=6)
            if gi < n - 1:
                ax.axhline(y - 0.5, color=GRID, lw=0.8)
        ax.set_yticks(ypos)
        if pi == 0:
            ax.set_yticklabels([f"{GROUP_LABEL[g]}\n" + "\n".join(textwrap.wrap(feats[g], 34)) for g in groups], fontsize=8.3)
        else:
            ax.set_yticklabels([g.split("_")[0] for g in groups], fontsize=8.3, color=MUTED)
        ax.set_xlabel(xlabel)
        ax.set_title(title + ("\n(verdict: LightGBM + linear)" if task == "presence" else "\n(descriptive only: no verdict)" if task == "binary_class" else "\n(verdict: LightGBM + random forest)"), loc="left", linespacing=1.3)
    # legends
    fam_h = [Line2D([0], [0], marker="o", color=fam_style(f)[0], lw=2, ms=7, label=f if f != "Linear (logistic / L2)" else "Linear (logistic / L2)") for f in ("LightGBM", "Linear (logistic / L2)", "Random forest")]
    kind_h = [Line2D([0], [0], marker="o", color=INK, lw=2.0, ms=6.5, label="test Δ, thick line = 95% sky-block interval (post-test, exploratory)"),
              Line2D([0], [0], marker="o", color=INK, lw=1.0, ms=5.2, mfc="white", mec=INK, mew=1.4, label="9 Dec validation Δ, thin line = 95% sky-block interval (hollow)"),
              Line2D([0], [0], color=INK, lw=1.0, label="zero (no difference)")]
    fig.legend(handles=kind_h, loc="lower left", bbox_to_anchor=(0.012, 0.293), ncol=3, frameon=False, fontsize=8.3, columnspacing=1.8)
    fig.legend(handles=fam_h, loc="lower left", bbox_to_anchor=(0.012, 0.268), ncol=3, frameon=False, fontsize=8.3, columnspacing=1.8)
    # notes
    def lvl(task, fam, met):
        return lv[(lv["task"] == task) & (lv["model"] == fam) & (lv["metric"] == met)].iloc[0]["value"]

    gate_max = gt[gt["metric"] == "reproduction_abs_diff"]["value"].max()
    reload_max = gt[gt["metric"] == "reload_abs_diff"]["value"].max()
    tols = sorted({float(re.search(r"tolerance ([0-9.e+-]+);", r["note"]).group(1)) for _, r in gt[gt["metric"] == "reproduction_abs_diff"].iterrows()})
    fams3 = ("LightGBM", "Linear (logistic / L2)", "Random forest")
    lev = (f"presence log loss " + ", ".join(f"{lvl('presence', f, 'log_loss'):.4f}" for f in fams3)
           + "; binary class log loss " + ", ".join(f"{lvl('binary_class', f, 'log_loss'):.4f}" for f in fams3)
           + "; mean class RMSE " + ", ".join(f"{lvl('mean_class', f, 'rmse'):.4f}" for f in ("LightGBM", "Random forest"))
           + " (R² against the constant " + ", ".join(f"{lvl('mean_class', f, 'r2_vs_constant'):.3f}" for f in ("LightGBM", "Random forest")) + ")")
    dropped = {t: int(re.search(r"\((\d+) absent from the sample B image export", lv[lv["task"] == t].iloc[0]["note"]).group(1)) for t in ("presence", "binary_class", "mean_class")}
    notes = [
        "Δ = metric with the group removed minus the full 14-feature model (3-seed mean, same task, model and rows), test (filled) or 9 Dec validation (hollow): log loss, or RMSE of predictions "
        "clipped to [1, 2] for mean class; positive = worse without the group. Interval: paired 0.5° sky-block bootstrap, 95%, 2,000 draws (sample variation, not training variation). "
        "Bold number: test interval excludes zero. Separate x scale per panel.",
        "Verdict rule (9 Dec, applied unchanged): presence uses LightGBM + linear, mean class LightGBM + random forest; 'important' only if the block interval of Δ (mean of 3 seeds) is above zero for both, "
        "else 'not detected'. Random forest on presence and all binary-class results are descriptive only. Post-test and exploratory: not pre-registered, no multiplicity adjustment, not a confirmation or "
        "refutation of the validation verdicts, not a statement about causal importance.",
        f"Test cohort: {fmt_n(n_t['presence'])} presence clumps, {fmt_n(n_t['binary_class'])} class clumps ({dropped['presence']} and {dropped['binary_class']} fewer than the 1 Dec scoring: absent from the image export), so full-model "
        f"scores differ slightly from the 1 Dec headline. Full 14-feature test levels (3-seed mean; LightGBM, linear, random forest): {lev}.",
        f"Checks: all 500 refits reproduced their 9 Dec validation metrics before any test row was read (largest |difference| {gate_max:.1e}; tolerances {tols[0]:g} to {tols[-1]:g}); all 500 reloaded models matched "
        f"their gated validation scores (largest difference {reload_max:.1e}, limit 1e-12); COMPLETE.json is present and the SHA-256 of analysis.json and receipt.json match it (cross_check_report.txt).",
        f"Hollow markers: the 9 Dec validation rows on the pages {ref('abl_mean')} and {ref('abl_pb')}. Every plotted value is a row of results_overview.csv; table pages: \"{ABT_TABLE_TITLE}\".",
    ]
    write_notes(fig, notes, 0.2385, 0.0197)
    return fig


def abt_table_lines(df):
    """Lines of the test-ablation table pages: page 1 = the plotted deltas with validation companions and verdicts, page 2 = levels and checks."""
    d = df[df["section"] == ABT_SEC_GROUPS]
    lv = df[df["section"] == ABT_SEC_LEVELS]
    gt = df[df["section"] == ABT_SEC_GATE]
    groups, _ = abt_groups(d)
    page1 = []
    for task, tname in (("presence", "Presence, log loss"), ("binary_class", "Binary class, log loss (descriptive only)"), ("mean_class", "Mean class, RMSE of clipped predictions")):
        dl = d[(d["task"] == task) & d["metric"].str.startswith("delta")]
        n = int(dl["n_rows"].iloc[0])
        nb = int(re.search(r"\((\d+) blocks", dl.iloc[0]["note"]).group(1))
        dm = abt_model_label(task)
        page1.append(("h", f"{tname}: Δ = set without the group minus full 14-feature model, 3-seed mean  |  {fmt_n(n)} test clumps, {nb} sky blocks  |  "
                           + (f"verdict rule models: {dm}" if dm else "no verdict")))
        for g in groups:
            for fam, mid in ABT_MODELS[task]:
                tr, vr = abt_test_row(d, task, fam, g), abt_val_row(df, task, fam, g)
                decision = mid in ABT_DECISION.get(task, set())
                tv, vv = abt_test_verdict(d, task, g), abt_val_verdict(df, task, g)
                vt = abt_vtxt(tv) if (tv is not None and decision) else ("no verdict" if tv is None else "n/a (descriptive)")
                vvt = abt_vtxt(vv) if (vv is not None and decision) else ("no verdict" if vv is None else "n/a (descriptive)")
                page1.append(("r", fam, "decision" if decision else "descriptive", f"without {GROUP_LABEL[g]}",
                              fmt_val(tr["value"], True), f"[{fmt_val(tr['ci_lo'], True)}, {fmt_val(tr['ci_hi'], True)}]",
                              fmt_val(vr["value"], True), f"[{fmt_val(vr['ci_lo'], True)}, {fmt_val(vr['ci_hi'], True)}]", vt, vvt))
    page2 = [("h", "Full 14-feature model, test level (3-seed mean; reference of every delta)  |  post-test, exploratory"),
             ("c", "Model", "Task", "Metric", "n (test clumps)", "Value", "Note")]
    for task in ABT_TASKS:
        for fam, mid in ABT_MODELS[task]:
            for met in ([ABT_METRIC[task]] + (["r2_vs_constant"] if task == "mean_class" else [])):
                r = lv[(lv["task"] == task) & (lv["model"] == fam) & (lv["metric"] == met)].iloc[0]
                page2.append(("r2", fam, task, met, fmt_n(r["n_rows"]), f"{r['value']:.4f}"))
    cr = lv[lv["role"] == "constant_derived"]
    assert len(cr) == 1
    cr = cr.iloc[0]  # the derived training-mean constant RMSE of the mean-class test cohort (not scored in the run's outputs)
    page2.append(("r2", cr["model"], cr["task"], cr["metric"], fmt_n(cr["n_rows"]), f"{cr['value']:.4f}", "derived: RMSE / √(1 − R²), LightGBM, seed 42; not in the outputs"))
    page2 += [("h", "Reproduction gate and reload check (validation gate frame; run before any test row was read)"),
              ("c", "Model", "Task", "Fits (gate = reload)", "Largest gate |difference|", "Gate tolerance", "Largest reload difference")]
    for task in ABT_TASKS:
        for fam, mid in ABT_MODELS[task]:
            g_ = gt[(gt["task"] == task) & (gt["model"] == fam) & (gt["metric"] == "reproduction_abs_diff")].iloc[0]
            r_ = gt[(gt["task"] == task) & (gt["model"] == fam) & (gt["metric"] == "reload_abs_diff")].iloc[0]
            nfit = int(re.search(r"over (\d+) fits", g_["note"]).group(1))
            nrel = int(re.search(r"over (\d+) fits", r_["note"]).group(1))
            assert nfit == nrel
            tol = re.search(r"tolerance ([0-9.e+-]+);", g_["note"]).group(1)
            page2.append(("r2", fam, task, str(nfit), f"{g_['value']:.1e}", tol, f"{r_['value']:.1e}"))
    return page1, page2


def abt_table_page(lines, tpage, tpages, sub):
    fig = plt.figure(figsize=(14, 9))
    titles(fig, "test", ABT_TABLE_TITLE + f"  ({tpage} of {tpages})", sub, badge_note=PAGES["abl_test"]["badge_note"])
    ax = fig.add_axes([0.012, 0.045, 0.976, 0.855])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    rh = 1.0 / (TABLE_ROWS_PER_PAGE + 1.5)
    cols1 = [0.005, 0.125, 0.205, 0.335, 0.395, 0.52, 0.60, 0.755, 0.87]
    heads1 = ["Model", "Role", "Group removed", "Test Δ", "Test 95% interval", "Val. Δ (9 Dec)", "Val. 95% interval (9 Dec)", "Verdict, test", "Verdict, validation"]
    cols2 = [0.005, 0.20, 0.30, 0.42, 0.56, 0.70, 0.85]
    y = 1.0 - rh * 0.6
    if tpage == 1:
        for x, t in zip(cols1, heads1):
            ax.text(x, y, t, fontsize=8, fontweight="bold", color=INK, va="center", ha="left")
        ax.plot([0, 1], [y - rh * 0.55, y - rh * 0.55], color=SPINE, lw=0.8)
        y -= rh * 1.1
    shade = False
    for ln in lines:
        if ln[0] == "h":
            y -= rh * 0.15
            ax.text(0.005, y, ln[1], fontsize=7.8, fontweight="bold", color=INK, va="center", ha="left")
            y -= rh * 0.95
            shade = False
        elif ln[0] == "c":
            for x, t in zip(cols2, ln[1:]):
                ax.text(x, y, t, fontsize=7.6, fontweight="bold", color=MUTED, va="center", ha="left")
            y -= rh
            shade = False
        else:
            cols = cols1 if ln[0] == "r" else cols2
            if shade:
                ax.add_patch(plt.Rectangle((0, y - rh * 0.5), 1, rh, color="#f6f6f6", lw=0, zorder=0))
            for x, t in zip(cols, ln[1:]):
                ax.text(x, y, t, fontsize=7.4, color=INK, va="center", ha="left")
            y -= rh
            shade = not shade
    return fig


def abt_table_pages(df):
    page1, page2 = abt_table_lines(df)
    sub = f'Rows behind the chart "{PAGES["abl_test"]["ref"]}": test and 9 Dec validation deltas, intervals and verdicts. Post-test, exploratory.'
    sub2 = (f'Rows of results_overview.csv behind the chart "{PAGES["abl_test"]["ref"]}": full-model test levels, reproduction gate and reload check. '
            "Post-test, exploratory.")
    assert all(df[df["section"] == s]["split"].eq("test").all() for s in (ABT_SEC_GROUPS, ABT_SEC_LEVELS, ABT_SEC_GATE))
    assert len(page1) <= TABLE_ROWS_PER_PAGE and len(page2) <= TABLE_ROWS_PER_PAGE, (len(page1), len(page2))
    return [(ABT_TABLE_FILE + "_1", "test", abt_table_page(page1, 1, 2, sub)),
            (ABT_TABLE_FILE + "_2", "test", abt_table_page(page2, 2, 2, sub2))]


# --------------------------------------------------------------------------------------------------------------
# Image + catalogue fusion heads on the TEST partition (post-test, exploratory): chart page and table pages (end of Part 1)
# --------------------------------------------------------------------------------------------------------------
def tint(color, f):
    """A colour blended with white (f = 0 keeps the colour, f = 1 is white)."""
    from matplotlib.colors import to_rgb
    c = np.array(to_rgb(color))
    return tuple(c + (1.0 - c) * f)


def fut_level(df, task, mid):
    q = df[(df["section"] == FUT_SEC_LEVELS) & (df["task"] == task) & df["source_key"].str.startswith(f"model={mid} ->")]
    assert len(q) == 1, (task, mid, len(q))
    return q.iloc[0]


def fut_pair(df, task, a, b):
    q = df[(df["section"] == FUT_SEC_PAIRED) & (df["task"] == task) & df["source_key"].str.startswith(f"first={a},second={b} ->")]
    assert len(q) == 1, (task, a, b, len(q))
    return q.iloc[0]


def fut_second(df, task, mid, met):
    q = df[(df["section"] == FUT_SEC_SECOND) & (df["task"] == task) & (df["metric"] == met) & df["source_key"].str.startswith(f"model={mid} ->")]
    assert len(q) == 1, (task, mid, met, len(q))
    return q.iloc[0]


def fut_constant(df, task, n):
    """(row, derived): the constant drawn for a task on the same n clumps as the fusion heads (the fusion run's files carry no constant).
    Mean class: the DERIVED training-mean constant row of the fusion levels section (the 1 Dec mean-class constant is scored on another cohort).
    Presence and binary class: the existing 1 Dec sample-B constant row, scored on the same clumps (asserted)."""
    q = df[(df["section"] == FUT_SEC_LEVELS) & (df["task"] == task) & (df["role"] == "constant_derived")]
    if len(q) == 1:
        assert int(q.iloc[0]["n_rows"]) == n, (task, q.iloc[0]["n_rows"], n)
        return q.iloc[0], True
    q = df[(df["section"] == "1_headline_test") & (df["evaluation_set"] == EV_B) & (df["role"] == "constant_baseline") & (df["task"] == task)]
    assert len(q) == 1 and int(q.iloc[0]["n_rows"]) == n, (task, len(q))
    return q.iloc[0], False


def fut_const_1dec_n(df, task):
    """Clump count of the 1 Dec sample-B constant row of a task (for mean class: not the fusion cohort)."""
    q = df[(df["section"] == "1_headline_test") & (df["evaluation_set"] == EV_B) & (df["role"] == "constant_baseline") & (df["task"] == task)]
    assert len(q) == 1, (task, len(q))
    return int(q.iloc[0]["n_rows"])


def fut_ref(df, task):
    """The catalogue reference of a task as the fusion run's settings.json names it (read back from the CSV label)."""
    return re.search(r"\((.*)\)$", fut_level(df, task, "catalogue_lgbm")["model"]).group(1)


def fut_value_labels(fig, ax, items, cx, lo, hi, off=0.045, right_pad=0.22, margin=0.008):
    """Place the value labels of the levels strip. Each label sits to the right of its row's markers, unless the dashed constant line (at cx) would run through it
    or touch it; then it sits to the left of the markers and the left limit is widened until it fits. items: (y, v_min, v_max, text, bold). Returns (xlim, [(x, y, text, bold, ha)]).
    The x limits are (lo, hi + right_pad * (hi - lo)); where no label is moved, the result is exactly the plain right-hand layout."""
    rend = fig.canvas.get_renderer()
    axw = ax.get_window_extent(rend).width
    wpx = {}
    for _, _, _, txt, bold in items:
        t = ax.text(0, 0, txt, fontsize=7.8, fontweight="bold" if bold else "normal")
        wpx[(txt, bold)] = t.get_window_extent(rend).width
        t.remove()
    for _ in range(12):
        span = hi - lo
        lim_w = span * (1 + right_pad)
        need, out = lo, []
        for y, vmin, vmax, txt, bold in items:
            w = wpx[(txt, bold)] / axw * lim_w  # label width in data units
            x0 = vmax + span * off
            if cx > vmax and x0 - margin * span <= cx <= x0 + w + margin * span:  # the line is reached by the right-hand label: move it to the left of the markers
                x1 = vmin - span * off
                need = min(need, x1 - w - margin * span)
                out.append((x1, y, txt, bold, "right"))
            else:
                out.append((x0, y, txt, bold, "left"))
        if need > lo - 1e-4 * span:
            break
        lo = need
    return (lo, hi + (hi - lo) * right_pad), out


FUT_STRIP = [("Linear head, image only", "image_linear", "o"), ("Linear head, image + catalogue", "image_catalogue_linear", "s"),
             ("MLP, mean of 3 seeds, image only", "image_mlp_mean_of_3_scores", "o"), ("MLP, mean of 3 seeds, image + catalogue", "image_catalogue_mlp_mean_of_3_scores", "s"),
             ("Catalogue LightGBM (reference)", "catalogue_lgbm", "o")]
FUT_PANEL_TITLE = {"presence": "Presence: log loss", "binary_class": "Binary class: log loss", "mean_class": "Mean class: RMSE"}


def fig_fusion_test(df):
    fig = plt.figure(figsize=(14, 9))
    lv = df[df["section"] == FUT_SEC_LEVELS]
    gt = df[df["section"] == FUT_SEC_GATE]
    n_t = {t: int(lv[lv["task"] == t]["n_rows"].iloc[0]) for t in FUT_TASKS}
    refs = {t: fut_ref(df, t) for t in FUT_TASKS}
    pn = fut_pair(df, "presence", FUT_PAIRS[0][0], FUT_PAIRS[0][1])["note"]
    mb = re.search(r"over ([\d,]+) resamples of ([\d.]+) x [\d.]+ degree sky blocks \(seed (\d+)", pn)
    draws, block, bseed = mb.group(1), mb.group(2), mb.group(3)
    titles(fig, PAGES["fus_test"]["split"], PAGES["fus_test"]["title"],
           "Test split (l = 47-60 deg), sample B, shared image + catalogue clumps. Frozen heads (Week 11 presence, 10 Dec class tasks) applied unchanged: inference only. "
           "Post-test, exploratory.", badge_note=PAGES["fus_test"]["badge_note"])
    fig.text(0.012, 0.913, f"Presence: {fmt_n(n_t['presence'])} test clumps.  Binary class: {fmt_n(n_t['binary_class'])} clumps.  Mean class: {fmt_n(n_t['mean_class'])} clumps.  "
                           "Linear head and 16-unit MLP (seeds 42, 17, 103); image only against image + catalogue (image+cat).  Lower is better.",
             fontsize=9.5, color=MUTED, ha="left", va="center")
    vcol = fam_style("ConvNeXt-Tiny allsub probe")[0]
    bcol = fam_style("LightGBM")[0]
    vlight = tint(vcol, 0.55)
    # ---- row positions of the forest plot (top to bottom, a gap between the three groups)
    ypos, y = [], 0.0
    for i in range(len(FUT_PAIRS)):
        if i in (2, 6):
            y -= 0.55
        ypos.append(y)
        y -= 1.0
    ylim = (min(ypos) - 0.65, max(ypos) + 0.65)
    gs1 = fig.add_gridspec(1, 3, left=0.2, right=0.985, top=0.805, bottom=0.535, wspace=0.07)
    gs2 = fig.add_gridspec(1, 3, left=0.2, right=0.985, top=0.435, bottom=0.325, wspace=0.07)
    for ci, t in enumerate(FUT_TASKS):
        metric = FUT_METRIC[t]
        # ---------------- top row: paired differences (forest)
        ax = fig.add_subplot(gs1[0, ci])
        pr = [fut_pair(df, t, a, b) for a, b, _, _ in FUT_PAIRS]
        lo, hi = xlims([r["ci_lo"] for r in pr] + [r["ci_hi"] for r in pr] + [0.0], 0.05)
        xr = hi - lo
        ax.set_xlim(lo, hi + xr * 1.15)
        ax.set_ylim(*ylim)
        clean_axes(ax)
        ax.axvline(0, color=INK, lw=1.0, zorder=2)
        for (a, b, lab, kind), r, yy in zip(FUT_PAIRS, pr, ypos):
            main = kind == "main"
            excl = not (r["ci_lo"] < 0 < r["ci_hi"])
            draw_interval(ax, yy, r["value"], r["ci_lo"], r["ci_hi"], vcol if main else vlight, "s", ms=6.8 if main else 5.0, lw=2.0 if main else 1.3)
            if main:
                ax.text(0.995, yy, f"{r['value']:+.4f}  [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]", transform=ax.get_yaxis_transform(), fontsize=7.4, color=INK, va="center", ha="right",
                        fontweight="bold" if excl else "normal")
        for g_top in (1, 5):
            ax.axhline((ypos[g_top] + ypos[g_top + 1]) / 2, color=GRID, lw=0.8)
        ax.set_yticks(ypos)
        if ci == 0:
            tl = [lab if kind == "main" else f"      seed {lab.split(':')[0].split(' s')[1]}" for _, _, lab, kind in FUT_PAIRS]
            ax.set_yticklabels(tl, fontsize=8.3)
            for tk, (_, _, _, kind) in zip(ax.get_yticklabels(), FUT_PAIRS):
                tk.set_color(INK if kind == "main" else MUTED)
        else:
            ax.set_yticklabels([])
        what = "Δ log loss" if metric == "log_loss" else "Δ RMSE"
        ax.set_xlabel(f"{what}  (first − second)\n← image+cat better    |    other model better →")
        ax.set_title(f"{FUT_PANEL_TITLE[t]}  (n = {fmt_n(n_t[t])})", loc="left", pad=15)
        ax.text(0.0, 1.015, f"LightGBM reference: {refs[t]}", transform=ax.transAxes, fontsize=7.4, color=MUTED, va="bottom", ha="left")
        # ---------------- bottom row: levels
        ax2 = fig.add_subplot(gs2[0, ci])
        cst, derived = fut_constant(df, t, n_t[t])
        rows_s = []
        for lab, mid, mk in FUT_STRIP:
            r = fut_level(df, t, mid)
            seeds = []
            if mid.endswith("mean_of_3_scores"):
                pre = "image_catalogue_mlp_s" if "catalogue" in mid else "image_mlp_s"
                seeds = [fut_level(df, t, f"{pre}{s}")["value"] for s in FUT_SEEDS]
            rows_s.append((lab, mid, mk, r["value"], seeds))
        allv = [v for _, _, _, v, sd in rows_s for v in [v] + sd] + [cst["value"]]
        lo2, hi2 = xlims(allv, 0.06)
        n_s = len(rows_s)
        ax2.set_ylim(-0.6, n_s - 0.4)
        clean_axes(ax2)
        best = min(v for _, _, _, v, _ in rows_s)
        cx = cst["value"]
        items = []
        for i, (lab, mid, mk, v, sd) in enumerate(rows_s):
            yy = n_s - 1 - i
            col = bcol if mid == "catalogue_lgbm" else vcol
            for sv in sd:
                ax2.plot([sv], [yy], marker="|", ms=9, color=col, mew=1.3, ls="none", zorder=3)
            draw_interval(ax2, yy, v, np.nan, np.nan, col, mk, ms=7.2)
            items.append((yy, min([v] + sd), max([v] + sd), f"{v:.4f}", v == best))
        (xl0, xl1), placed = fut_value_labels(fig, ax2, items, cx, lo2, hi2)  # value labels keep clear of the dashed constant line
        ax2.set_xlim(xl0, xl1)
        for x_, y_, txt, bold, ha in placed:
            ax2.text(x_, y_, txt, fontsize=7.8, color=INK, va="center", ha=ha, fontweight="bold" if bold else "normal")
        ax2.axvline(cx, color=MUTED, lw=1.2, ls=(0, (5, 3)), zorder=2)
        ax2.text(cx + (hi2 - lo2) * 0.012, n_s - 0.5, f"constant {cx:.3f}" + (" (derived)" if derived else ""), color=MUTED, fontsize=7.8, ha="left", va="center")
        ax2.set_yticks(range(n_s))
        if ci == 0:
            ax2.set_yticklabels([r_[0] for r_ in rows_s][::-1], fontsize=8.0)
        else:
            ax2.set_yticklabels([])
        ax2.set_xlabel(f"test {'log loss' if metric == 'log_loss' else 'RMSE'}  (lower is better)")
        if ci == 0:
            ax2.set_title("Test levels (no interval in the source)", loc="left", fontsize=8.6)
    # ---- legends
    sq = Line2D([0], [0], marker="s", color=vcol, lw=2, ms=6.8)
    h1 = [Line2D([0], [0], marker="s", color=vcol, lw=2, ms=6.8, label="image+cat head minus the other model (mean of 3 for the MLP rows)"),
          Line2D([0], [0], marker="s", color=vlight, lw=1.3, ms=5.0, label="single MLP seed (lighter)"),
          Line2D([0], [0], color=INK, lw=1.0, label="zero (no difference)")]
    h2 = [Line2D([0], [0], marker="o", color=vcol, lw=0, ms=7, label="image only"),
          Line2D([0], [0], marker="s", color=vcol, lw=0, ms=7, label="image + catalogue"),
          Line2D([0], [0], marker="|", color=vcol, lw=0, ms=9, mew=1.3, label="single MLP seed"),
          Line2D([0], [0], marker="o", color=bcol, lw=0, ms=7, label="catalogue LightGBM reference"),
          Line2D([0], [0], color=MUTED, lw=1.2, ls=(0, (5, 3)), label="constant prediction (presence, binary class: 1 Dec test metrics; mean class: derived)")]
    fig.legend(handles=h1, loc="lower left", bbox_to_anchor=(0.012, 0.248), ncol=3, frameon=False, fontsize=8.2, columnspacing=1.8)
    fig.legend(handles=h2, loc="lower left", bbox_to_anchor=(0.012, 0.225), ncol=5, frameon=False, fontsize=8.2, columnspacing=1.8)
    # ---- notes (every number read back from the CSV)
    worst_rep = gt["value"].max()
    lim = re.search(r"limit ([0-9.e-]+);", gt.iloc[0]["note"]).group(1)
    cm, _ = fut_constant(df, "mean_class", n_t["mean_class"])
    n_1dec_mc = fut_const_1dec_n(df, "mean_class")
    notes = [
        f"Top: Δ = first − second test metric on the same clumps (log loss; mean class: RMSE of predictions clipped to [1, 2]); negative favours the image+cat head. Interval: paired 95% percentile bootstrap "
        f"over {block}° × {block}° sky blocks, {draws} resamples (seed {bseed}), shared draws. Bold: interval excludes zero. MLP: mean of the 3 per-seed metrics, not an ensemble; lighter rows are single seeds. "
        "x scales differ by panel.",
        f"Bottom: levels, no interval in the source. Dashed line: the training-mean / base-rate constant on the same clumps; the fusion run has no constant of its own. Presence ({fmt_n(n_t['presence'])}) and binary class "
        f"({fmt_n(n_t['binary_class'])}): the 1 Dec sample-B test constant. Mean class ({fmt_n(n_t['mean_class'])}): DERIVED, {cm['value']:.3f} = RMSE / √(1 − R²) of the test-ablation LightGBM, seed 42, R² against the "
        f"training-mean constant (exact, n cancels); the 1 Dec mean-class constant covers {fmt_n(n_1dec_mc)} clumps, so it is not used.",
        f"The catalogue LightGBM is a different saved reference per task (presence: {refs['presence']}; binary class: {refs['binary_class']}; mean class: {refs['mean_class']}): "
        "do not compare its levels, or the fusion gains against it, across tasks.",
        "Post-test, exploratory: the test partition was scored on 1 Dec and these heads were designed afterwards (inference only), so this is not a fresh, untouched test; not pre-registered, no multiplicity "
        "adjustment. Intervals cover test-sample variation for these fitted heads only.",
        f"Checks: the held-out image embeddings reproduce the 1 Dec round-3 image heads within {worst_rep:.1e} (limit {lim}); the validation scores of this run equal the original ones "
        f"(cross_check_report.txt). Every plotted value is a row of results_overview.csv; table pages: \"{FUT_TABLE_TITLE}\".",
    ]
    write_notes(fig, notes, 0.2, 0.0178)
    return fig


def fut_table_lines(df):
    """Lines of the two fusion table pages: page 1 = test levels with the secondary metrics, page 2 = paired differences and the image replay gate."""
    lv = df[df["section"] == FUT_SEC_LEVELS]
    gt = df[df["section"] == FUT_SEC_GATE]
    n_t = {t: int(lv[lv["task"] == t]["n_rows"].iloc[0]) for t in FUT_TASKS}
    tname = {"presence": "Presence", "binary_class": "Binary class", "mean_class": "Mean class"}
    mlabel = {"log_loss": "log loss", "rmse": "RMSE of predictions clipped to [1, 2]"}
    page1, page2 = [], []
    for t in FUT_TASKS:
        metric = FUT_METRIC[t]
        sec = FUT_SECONDARY[t]
        heads = ["Log loss" if metric == "log_loss" else "RMSE"] + [{"average_precision": "Avg precision", "roc_auc": "ROC AUC", "brier": "Brier", "accuracy": "Accuracy", "mae": "MAE"}[m] for m in sec]
        xs = [0.005, 0.36] + [0.36 + 0.11 * (k + 1) for k in range(len(sec))]
        page1.append(("h", f"{tname[t]}: test {mlabel[metric]}, {fmt_n(n_t[t])} test clumps  |  catalogue reference: {fut_ref(df, t)}"))
        page1.append(("c", xs, ["Model"] + heads))
        for mid in FUT_LEVEL_ORDER:
            r = fut_level(df, t, mid)
            cells = [r["model"], f"{r['value']:.4f}"]
            for m in sec:
                cells.append("–" if mid in FUT_SUMMARY_IDS else f"{fut_second(df, t, mid, m)['value']:.4f}")
            page1.append(("r", xs, cells))
        cst, derived = fut_constant(df, t, n_t[t])
        if derived:  # mean class: derived from the test ablation, not a scored number; the text sits in the (otherwise empty) secondary-metric column and runs to the right
            page1.append(("r", xs, [cst["model"], f"{cst['value']:.4f}", "derived, not scored: RMSE / √(1 − R²), test-ablation LightGBM, seed 42, same clumps"] + ["" for _ in sec[1:]]))
        else:
            page1.append(("r", xs, ["Constant (base rate), 1 Dec test metrics, same clumps", f"{cst['value']:.4f}"] + ["" for _ in sec]))
        # paired
        pr = [(lab, fut_pair(df, t, a, b)) for a, b, lab, _ in FUT_PAIRS]
        page2.append(("h", f"{tname[t]}: paired difference of test {mlabel[metric]}, first − second (negative favours the first, the image + catalogue head)  |  {fmt_n(n_t[t])} test clumps"))
        xs2 = [0.005, 0.40, 0.50, 0.68]
        page2.append(("c", xs2, ["Comparison", "Difference", "95% interval", "Interval excludes zero"]))
        for lab, r in pr:
            excl = not (r["ci_lo"] < 0 < r["ci_hi"])
            page2.append(("r", xs2, [lab, fmt_val(r["value"], True), f"[{fmt_val(r['ci_lo'], True)}, {fmt_val(r['ci_hi'], True)}]", "yes" if excl else "no"]))
    page2.append(("h", "Image replay gate (run before any fusion scoring): 1 Dec round-3 image-only heads on this run's held-out embeddings against that run's stored predictions"))
    xs3 = [0.005, 0.40, 0.50, 0.68]
    page2.append(("c", xs3, ["Task", "Largest |difference|", "Limit", "Passed"]))
    for t in FUT_TASKS:
        g = gt[gt["task"] == t].iloc[0]
        lim = re.search(r"limit ([0-9.e-]+);", g["note"]).group(1)
        ok = re.search(r"passed: (True|False)", g["note"]).group(1)
        page2.append(("r", xs3, [tname[t], f"{g['value']:.1e}", lim, "yes" if ok == "True" else "NO"]))
    return page1, page2


def fut_table_page(lines, tpage, tpages, sub):
    fig = plt.figure(figsize=(14, 9))
    titles(fig, "test", FUT_TABLE_TITLE + f"  ({tpage} of {tpages})", sub, badge_note=PAGES["fus_test"]["badge_note"])
    ax = fig.add_axes([0.012, 0.045, 0.976, 0.855])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    rh = 1.0 / (TABLE_ROWS_PER_PAGE + 1.5)
    y = 1.0 - rh * 0.6
    shade = False
    for ln in lines:
        if ln[0] == "h":
            y -= rh * 0.15
            ax.text(0.005, y, ln[1], fontsize=7.8, fontweight="bold", color=INK, va="center", ha="left")
            y -= rh * 0.95
            shade = False
        elif ln[0] == "c":
            for x, t in zip(ln[1], ln[2]):
                ax.text(x, y, t, fontsize=7.6, fontweight="bold", color=MUTED, va="center", ha="left")
            y -= rh
            shade = False
        else:
            if shade:
                ax.add_patch(plt.Rectangle((0, y - rh * 0.5), 1, rh, color="#f6f6f6", lw=0, zorder=0))
            for x, t in zip(ln[1], ln[2]):
                ax.text(x, y, t, fontsize=7.4, color=INK, va="center", ha="left")
            y -= rh
            shade = not shade
    return fig


def fut_table_pages(df):
    page1, page2 = fut_table_lines(df)
    ref = PAGES["fus_test"]["ref"]
    sub1 = f'Rows behind the chart "{ref}": test levels and secondary metrics (–: no mean in the source); mean-class constant derived. Post-test.'
    sub2 = f'Rows behind the chart "{ref}": paired differences with 95% sky-block intervals, and the image replay gate. Post-test.'
    assert all(df[df["section"] == s]["split"].eq("test").all() for s in (FUT_SEC_LEVELS, FUT_SEC_SECOND, FUT_SEC_PAIRED, FUT_SEC_GATE))
    assert len(page1) <= TABLE_ROWS_PER_PAGE and len(page2) <= TABLE_ROWS_PER_PAGE, (len(page1), len(page2))
    return [(FUT_TABLE_FILE + "_1", "test", fut_table_page(page1, 1, 2, sub1)),
            (FUT_TABLE_FILE + "_2", "test", fut_table_page(page2, 2, 2, sub2))]


# --------------------------------------------------------------------------------------------------------------
# Table pages
# --------------------------------------------------------------------------------------------------------------
TABLE_ROWS_PER_PAGE = 44

# One table family per page group. Every page holds one split only: test tables are in Part 1, validation tables in Part 2.
# A numbered suffix (_1, _2, ...) is added to the file name only when one table spans several pages.
TABLE_SPECS = [
    dict(key="test_headline", split="test", file="test_table_headline_scores", title="Test: Table of headline model scores",
         sections=["1_headline_test", "1_headline_test_auc_ap"],
         sub=f'Every row of results_overview.csv behind the chart "{PAGES["headline"]["ref"]}" (samples A and B), plus ROC AUC and average precision '
             "where the metric files carry them."),
    dict(key="test_paired", split="test", file="test_table_paired_comparisons", title="Test: Table of paired comparisons",
         sections=["2_paired_test"],
         sub=f'Every test row of results_overview.csv behind the chart "{PAGES["paired"]["ref"]}" (the C1, C2 and C3 test differences).'),
    dict(key="val_week11", split="validation", file="validation_table_week11", title="Validation: Table of Week 11 fine-tuning and fusion",
         sections=["3_week11_last_block", "3_week11_last_block_paired", "3_week11_fusion", "3_week11_fusion_paired", "3_week11_reference"],
         sub=f'Rows of results_overview.csv behind the chart "{PAGES["week11"]["ref"]}". Validation only, not test; optimistic (settings chosen on these clumps).'),
    dict(key="val_ablations", split="validation", file="validation_table_ablations", title="Validation: Table of catalogue ablation results",
         sections=["4_ablation_mean_class", "4_ablation_mean_class_rmse_levels", "4_ablation_mean_class_gate",
                   ABL2_SEC_LOGO, ABL2_SEC_LEVELS, ABL2_SEC_GATE, ABL2_SEC_ONLY],
         sub=f'Rows of results_overview.csv behind the three catalogue-ablation charts ("Validation: Catalogue feature ablation, ..."). Validation only, not test; optimistic.'),
    dict(key="val_c3", split="validation", file="validation_table_c3_dry_run", title="Validation: Table of C3 validation-side comparisons (dry run)",
         sections=["2_paired_c3_validation"], badge_note="validation dry run; optimistic",
         sub=f'Validation-split rows of the dry run of the 1 December scoring, shown hollow in the C3 panel of the chart "{PAGES["paired"]["ref"]}". '
             "Not test; optimistic (settings chosen on these clumps)."),
]
TABLE_TITLE = {t["key"]: t["title"] for t in TABLE_SPECS}

SECTION_NAMES = {
    "1_headline_test": "Headline scores",
    "1_headline_test_auc_ap": "Headline models: ROC AUC and average precision (higher is better)",
    "2_paired_test": "Paired differences, test (negative favours the first model)",
    "2_paired_c3_validation": "C3 validation side (dry run)",
    "3_week11_last_block": "Week 11 last-block fine-tuning, log loss",
    "3_week11_last_block_paired": "Week 11 last-block paired differences",
    "3_week11_fusion": "Week 11 fusion, log loss",
    "3_week11_fusion_paired": "Week 11 fusion paired differences",
    "3_week11_reference": "Week 11 references",
    "4_ablation_mean_class": "Mean-class ablation, ΔRMSE and verdict",
    "4_ablation_mean_class_rmse_levels": "Mean-class ablation, RMSE levels",
    "4_ablation_mean_class_gate": "Mean-class ablation, reproduction gate",
    ABL2_SEC_LOGO: "Presence/binary ablation, Δlog loss and verdict",
    ABL2_SEC_LEVELS: "Presence/binary ablation, full-model log loss and constant",
    ABL2_SEC_GATE: "Presence/binary ablation, reproduction gate",
    ABL2_SEC_ONLY: "Group-only sets and 70 µm controls, Δlog loss vs full",
}


def fmt_val(x, signed=False):
    if not isnum(x):
        return ""
    if x != 0 and abs(x) < 5e-5:
        return f"{x:+.1e}"
    return f"{x:+.4f}" if signed else f"{x:.4f}"


def build_table_lines(df, sections):
    """Lines of one table family: ('h', text) group header or ('r', cells...), for the given sections in order."""
    lines = []
    for sec in sections:
        sname = SECTION_NAMES[sec]
        d = df[df["section"] == sec]
        assert not d.empty, f"no rows for section {sec}"
        for keys, g in d.groupby(["evaluation_set", "task", "metric"], sort=False):
            ev, task, metric = keys
            lines.append(("h", f"{sname}  |  {ev}  |  {task}  |  {metric}"))
            for _, r in g.iterrows():
                paired = r["role"] == "paired_diff" or r["metric"].startswith("delta")
                ci = f"[{fmt_val(r['ci_lo'], paired)}, {fmt_val(r['ci_hi'], paired)}]" if isnum(r["ci_lo"]) else ""
                val = fmt_val(r["value"], paired)
                if sec.startswith("5_") and r["role"] == "gate":
                    val = f"{r['value']:+.1e}"  # gate differences are tiny: always scientific, as the mean-class gate rows are
                model = r["model"]
                if r["metric"] == "verdict":
                    val, model = "", f"{r['cohort'].split(':')[0]}: {r['note']}"
                coh = r["cohort"] if isinstance(r["cohort"], str) else ""
                shown = coh.split(" (")[0] if sec.startswith(("1_", "2_")) else ""
                if sec.startswith("4_"):
                    gk = [k for k in GROUP_LABEL if k in r["source_key"]]
                    shown = GROUP_LABEL[gk[0]] if gk else ("full 14-feature model" if "feature_set=full" in r["source_key"] else "")
                if sec.startswith(("5_", "6_")):
                    fsm = re.search(r"feature_set=([^,]+),", r["source_key"])
                    gk = [k for k in GROUP_LABEL if k in r["source_key"]]
                    shown = fset_label(fsm.group(1)) if fsm else (GROUP_LABEL[gk[0]] if gk else "")
                lines.append(("r", model, str(r["sample"]), shown[:42],
                              fmt_n(r["n_rows"]) if isnum(r["n_rows"]) else "", val, ci, r["role"]))
    return lines


def paginate(lines, per_page):
    pages, cur, count, last_h = [], [], 0, None
    for ln in lines:
        need = 3 if ln[0] == "h" else 1  # keep a header with at least two rows
        if count + need > per_page and cur:
            pages.append(cur)
            cur, count = [], 0
        if not cur and ln[0] == "r" and last_h is not None:
            cur.append(("h", last_h + " (continued)"))
            count += 1
        cur.append(ln)
        count += 1
        if ln[0] == "h":
            last_h = ln[1]
    if cur:
        pages.append(cur)
    return pages


def table_page(lines, spec, tpage, tpages):
    fig = plt.figure(figsize=(14, 9))
    title = spec["title"] + (f"  ({tpage} of {tpages})" if tpages > 1 else "")
    titles(fig, spec["split"], title, spec["sub"], badge_note=spec.get("badge_note"))
    ax = fig.add_axes([0.012, 0.045, 0.976, 0.855])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    cols = [0.005, 0.33, 0.43, 0.62, 0.68, 0.75]  # model | sample | cohort | n | value | ci
    heads = ["Model", "Sample", "Cohort", "n", "Value", "95% interval"]
    per = TABLE_ROWS_PER_PAGE
    rh = 1.0 / (per + 1.5)
    y = 1.0 - rh * 0.6
    for x, t in zip(cols, heads):
        ax.text(x, y, t, fontsize=8, fontweight="bold", color=INK, va="center", ha="left")
    ax.plot([0, 1], [y - rh * 0.55, y - rh * 0.55], color=SPINE, lw=0.8)
    y -= rh * 1.1
    shade = False
    for ln in lines:
        if ln[0] == "h":
            y -= rh * 0.15
            ax.text(0.005, y, ln[1], fontsize=7.8, fontweight="bold", color=INK, va="center", ha="left")
            y -= rh * 0.95
            shade = False
        else:
            _, model, sample, cohort, n, val, ci, role = ln
            if shade:
                ax.add_patch(plt.Rectangle((0, y - rh * 0.5), 1, rh, color="#f6f6f6", lw=0, zorder=0))
            ax.text(cols[0], y, model + ("  (constant baseline)" if role == "constant_baseline" and not model.startswith("Constant") else ""), fontsize=7.4, color=INK, va="center", ha="left")
            for x, t in zip(cols[1:], [sample, cohort, n, val, ci]):
                ax.text(x, y, t, fontsize=7.4, color=INK, va="center", ha="left")
            y -= rh
            shade = not shade
    return fig


def table_pages(df, split):
    """[(file name, split, figure without footer)] for all table families of one split, in TABLE_SPECS order."""
    out = []
    for spec in TABLE_SPECS:
        if spec["split"] != split:
            continue
        assert all(df[df["section"] == sec]["split"].eq(split).all() for sec in spec["sections"]), \
            f"table {spec['key']} mixes splits"
        pages = paginate(build_table_lines(df, spec["sections"]), TABLE_ROWS_PER_PAGE)
        for i, pg in enumerate(pages, start=1):
            name = spec["file"] + (f"_{i}" if len(pages) > 1 else "")
            out.append((name, split, table_page(pg, spec, i, len(pages))))
    return out


# --------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--date", default=_dt.date.today().isoformat(), help="date printed in the page footers (default: today)")
    args = ap.parse_args()

    for key in SRC:
        _path(key)  # every expected source file must exist (and not be on the deny list)

    rows = []
    collect_round1(rows)
    mbm, boot = collect_tests(rows)
    collect_paired(rows, mbm, boot)
    collect_week11(rows)
    collect_ablation(rows)
    collect_ablation2(rows)
    collect_test_ablation(rows)  # it cross-checks its validation companions against the rows above
    n_chk = len(CHECKS)
    collect_fusion_test(rows)  # last: it reads the cohort sizes and the 1 Dec constants from the rows above
    fusion_checks = CHECKS[n_chk:]  # its cross-checks are appended to the report after the review and RESULTS.md checks below, so the earlier checks keep their order
    del CHECKS[n_chk:]

    df0 = pd.DataFrame(rows, columns=COLUMNS)
    df0.to_csv(CSV_PATH, index=False, float_format="%.10g")
    df = pd.read_csv(CSV_PATH)  # the figures are drawn only from this read-back
    for c in ("ci_lo", "ci_hi", "value"):
        assert df[c].dtype.kind == "f"

    crosscheck_review(df)
    crosscheck_handwritten_results(df)
    CHECKS.extend(fusion_checks)

    # expected row counts (each expected row must have been found)
    n_r1 = len(df[(df["section"] == "1_headline_test") & (df["evaluation_set"] == EV_R1)])
    n_b = len(df[(df["section"] == "1_headline_test") & (df["evaluation_set"] == EV_B)])
    n_a = len(df[(df["section"] == "1_headline_test") & (df["evaluation_set"] == EV_A)])
    assert n_r1 == 6 + 5 + 6 + 3, f"round 1 rows: {n_r1}"  # 6 presence + 5 binary + 6 mean models, 3 constants
    assert n_b == 6 + 6 + 5 + 3 and n_a == n_b, f"rounds 2+3 rows: {n_b} / {n_a}"
    assert (df["section"] == "2_paired_test").sum() == 18 and (df["section"] == "2_paired_c3_validation").sum() == 8
    assert (df["section"] == "4_ablation_mean_class").sum() == 12  # 4 groups x (2 models + verdict)
    assert (df["section"] == ABL2_SEC_LOGO).sum() == 2 * 4 * 3 + 4  # 2 tasks x 4 groups x 3 models + 4 presence verdicts
    assert (df["section"] == ABL2_SEC_LEVELS).sum() == 2 * (3 + 1) and (df["section"] == ABL2_SEC_GATE).sum() == 2 * 3
    assert (df["section"] == ABL2_SEC_ONLY).sum() == 2 * (4 + 2) * 3  # 2 tasks x (4 group-only + 2 controls) x 3 models
    assert (df["section"] == ABT_SEC_GROUPS).sum() == 4 * (3 + 3 + 2) + 2 * 4  # test ablation: 4 groups x (3 + 3 + 2) models + 4 presence and 4 mean-class verdicts
    assert (df["section"] == ABT_SEC_LEVELS).sum() == 3 + 3 + 2 + 2 + 1 and (df["section"] == ABT_SEC_GATE).sum() == 2 * (3 + 3 + 2)  # levels (+ R-squared of mean class, + the derived mean-class constant); gate + reload per task and model
    assert (df[df["section"].str.startswith("7_")]["split"] == "test").all()
    assert (df["section"] == FUT_SEC_LEVELS).sum() == 3 * (len(FUT_SCORE_IDS) + len(FUT_SUMMARY_IDS)) + 1  # 9 models + 2 MLP means, 3 tasks, + the derived mean-class constant
    assert (df["role"] == "constant_derived").sum() == 2 and set(df[df["role"] == "constant_derived"]["section"]) == {ABT_SEC_LEVELS, FUT_SEC_LEVELS}
    assert (df["section"] == FUT_SEC_SECOND).sum() == len(FUT_SCORE_IDS) * sum(len(v) for v in FUT_SECONDARY.values())  # 9 models x (4 + 4 + 1) secondary metrics
    assert (df["section"] == FUT_SEC_PAIRED).sum() == 3 * len(FUT_PAIRS) and (df["section"] == FUT_SEC_GATE).sum() == 3
    assert (df[df["section"].str.startswith("8_")]["split"] == "test").all()

    # ---------------- figures ----------------
    style()
    # PDF order: Part 1 = test charts, then their tables; Part 2 = validation charts, then their tables.
    chart_fns = {"headline": fig_headline, "paired": fig_paired, "week11": fig_week11, "abl_mean": fig_ablation_mean_class,
                 "abl_pb": fig_ablation_presence_binary, "abl_grp": fig_ablation_groups_70um,
                 "abl_test": fig_ablation_test, "fus_test": fig_fusion_test}
    post_tables = {"abl_test": abt_table_pages, "fus_test": fut_table_pages}  # the table pages that follow each post-test chart
    assert set(chart_fns) == set(PAGES) == set(TEST_CHARTS + TEST_POST_CHARTS + VALIDATION_CHARTS)
    pages = []  # (file name without .png, split, figure)
    for k in TEST_CHARTS:
        assert PAGES[k]["split"] == "test"
        pages.append((PAGES[k]["file"], "test", chart_fns[k](df)))
    pages.extend(table_pages(df, "test"))
    assert set(post_tables) == set(TEST_POST_CHARTS)
    for k in TEST_POST_CHARTS:  # post-test analyses on the test partition: each chart, then its table pages, after the other test pages and before Part 2
        assert PAGES[k]["split"] == "test"
        pages.append((PAGES[k]["file"], "test", chart_fns[k](df)))
        pages.extend(post_tables[k](df))
    for k in VALIDATION_CHARTS:
        assert PAGES[k]["split"] == "validation"
        pages.append((PAGES[k]["file"], "validation", chart_fns[k](df)))
    pages.extend(table_pages(df, "validation"))
    names = [n for n, _, _ in pages]
    assert len(set(names)) == len(names), "duplicate page file names"
    total = len(pages)
    assert [sp for _, sp, _ in pages] == sorted((sp for _, sp, _ in pages), key=lambda x: x != "test"), "test pages must come first"
    for i, (name, split, fig) in enumerate(pages, start=1):
        footer(fig, args.date, i, total)
        assert_badge_clear(fig, name)
    keep = {f"{n}.png" for n in names} | {"results_overview.png"}
    with PdfPages(PDF_PATH, metadata={"Title": "Astro x AI: results overview of the trained models", "Subject": "built by build_overview.py"}) as pdf:
        for name, split, fig in pages:
            pdf.savefig(fig)
            fig.savefig(HERE / f"{name}.png", dpi=200)
            plt.close(fig)
    shutil.copyfile(HERE / f"{names[0]}.png", HERE / "results_overview.png")  # cover = copy of the first (test headline) page
    # delete stale page images this build no longer writes: page{N}.png and <split>_<content>.png only, nothing else
    stale = sorted(f for f in HERE.glob("*.png") if f.name not in keep and IMAGE_NAME.match(f.name))
    for f in stale:
        f.unlink()

    # ---------------- report ----------------
    bad = [c for c in CHECKS if not c[0]]
    lines = [f"Cross-check report, built {args.date} by build_overview.py", f"{len(CHECKS)} checks, {len(bad)} mismatches", ""]
    for ok, name, det in CHECKS:
        lines.append(f"{'ok      ' if ok else 'MISMATCH'}  {name}" + (f"  [{det}]" if det else ""))
    if INFO:
        lines += ["", f"{len(INFO)} informational notes (not checks, not mismatches)"]
        lines += [f"info      {name}" + (f"  [{det}]" if det else "") for name, det in INFO]
    CHECK_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {CSV_PATH.name} ({len(df)} rows), {PDF_PATH.name} ({total} pages), {len(names)} page PNGs + results_overview.png, {CHECK_PATH.name}")
    for i, (name, split, _) in enumerate(pages, start=1):
        print(f"  page {i:>2}  {split:<10} {name}.png")
    if stale:
        print("deleted stale images: " + ", ".join(f.name for f in stale))
    print(f"cross-checks: {len(CHECKS)} run, {len(bad)} mismatches, {len(INFO)} informational notes")
    for name, det in INFO:
        print(f"  info: {name}" + (f"  [{det}]" if det else ""))
    for ok, name, det in bad:
        print(f"  MISMATCH: {name}  [{det}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())

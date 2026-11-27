#!/usr/bin/env python3
"""Stage 7 (Mac, light): write README.md.  Every number in the tables is read from the outputs of stages 1 to 6; the
surrounding text is fixed.  Run after 06_checks.py; `08_provenance.py` runs afterwards and lists the README's hash."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import pandas as pd

import cr_common as C

OUT = C.RUN / "outputs"
TASKS, SAMPLES, PARTS = C.TASKS, C.SAMPLES, C.PARTITIONS
TASK_TITLE = {"presence": "presence", "binary_class": "binary class", "mean_class": "mean class"}
MAIN = {"presence": "log_loss", "binary_class": "log_loss", "mean_class": "rmse"}
MAIN_NAME = {"presence": "log loss", "binary_class": "log loss", "mean_class": "RMSE"}
EXTRA = {"presence": [("average_precision", "avg. precision"), ("accuracy", "accuracy at 0.5"), ("brier", "Brier")],
         "binary_class": [("average_precision", "avg. precision"), ("accuracy", "accuracy at 0.5"),
                          ("balanced_accuracy", "balanced accuracy")],
         "mean_class": [("mae", "MAE")]}
HEAD_KEYS = ["constant", "cat_lgbm", "cat_rf", "brightness", "resnet18", "convnext_tiny"]
EXPL_KEYS = ["combo_catalogue_only", "combo_catalogue+brightness", "combo_catalogue+resnet18", "combo_catalogue+convnext_tiny"]
SEC_KEYS = ["sec_const_cat", "sec_const_probe", "sec_cat_lgbm", "sec_cat_rf", "sec_brightness", "sec_resnet18", "sec_convnext_tiny"]
REFS = ["constant", "catalogue LightGBM (frozen)", "brightness-only"]

counts = pd.read_csv(OUT / "shared_counts.csv")
dcat = pd.read_csv(OUT / "drops_catalogue_eligible_not_image_eligible.csv")
dimg = pd.read_csv(OUT / "drops_image_eligible_not_catalogue_eligible.csv")
funnel = pd.read_csv(OUT / "image_dataset_funnel.csv")
metrics = pd.read_csv(OUT / "results_metrics.csv")
diffs = pd.read_csv(OUT / "results_paired_differences.csv")
combo = pd.read_csv(OUT / "combination_selected_penalties.csv")
rc = json.loads((OUT / "reproduction_check.json").read_text())
env_cat = json.loads((OUT / "env_catalogue.json").read_text())
env_probe = json.loads((OUT / "env_probe_refit.json").read_text())
refit = json.loads((OUT / "probe_refit_results.json").read_text())
summ = json.loads((OUT / "aggregate_summary.json").read_text())
members = pd.read_csv(OUT / "shared_sets" / "membership.csv", dtype={"clump_id": str})
LAB = None


def label_of(method):
    return metrics[metrics.method == method].label.iloc[0]


def mval(sample, task, method, metric):
    r = metrics[(metrics["sample"] == sample) & (metrics.task == task) & (metrics.method == method) & (metrics.metric == metric)].iloc[0]
    return r.value, r.ci95_lo, r.ci95_hi


def dval(sample, task, method, ref):
    r = diffs[(diffs["sample"] == sample) & (diffs.task == task) & (diffs.method == method) & (diffs.reference == ref)]
    if r.empty:
        return None
    r = r.iloc[0]
    return r.difference, r.ci95_lo, r.ci95_hi


def f4(t):
    return f"{t[0]:.4f} [{t[1]:.4f}, {t[2]:.4f}]"


def f3(t):
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def fd(t):
    return "-" if t is None else f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]"


def md_table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"] +
                     ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def task_table(sample, task, keys):
    header = ["Model", f"{MAIN_NAME[task]} [95% CI]", "diff vs constant [95% CI]", "diff vs catalogue LightGBM [95% CI]",
              "diff vs brightness-only [95% CI]"] + [n for _, n in EXTRA[task]]
    rows = []
    for k in keys:
        row = [label_of(k), f4(mval(sample, task, k, MAIN[task]))]
        for ref in REFS:
            row.append(fd(dval(sample, task, k, ref)))
        for m, _ in EXTRA[task]:
            row.append(f3(mval(sample, task, k, m)))
        rows.append(row)
    return md_table(header, rows)


def n_of(sample, task, part, col):
    r = counts[(counts["sample"] == sample) & (counts.task == task) & (counts.partition == part)].iloc[0]
    return r[col]


# ---- counts tables ---------------------------------------------------------------------------------------------------
def counts_table(sample):
    header = ["Task", "Partition", "v2 partition rows", "task label", "in sky region", "complete physical = **catalogue-eligible**",
              "image partition rows", "**image-eligible**", "**shared**", "catalogue-eligible, not shared", "image-eligible, not shared",
              "positives (cat / img / shared)"]
    rows = []
    for task in TASKS:
        for p in PARTS:
            r = counts[(counts["sample"] == sample) & (counts.task == task) & (counts.partition == p)].iloc[0]
            if task == "mean_class":
                pos = f"mean label {r.cat_mean_label:.4f} / {r.img_mean_label:.4f} / {r.shared_mean_label:.4f}"
            else:
                pos = f"{int(r.cat_positives)} / {int(r.img_positives)} / {int(r.shared_positives)}"
            rows.append([TASK_TITLE[task], p, int(r.cat_partition_rows_v2), int(r.cat_task_eligible), int(r.cat_task_eligible_in_sky),
                         int(r.cat_eligible_in_sky_complete_physical), int(r.img_partition_rows), int(r.img_label_eligible),
                         int(r.shared), int(r.cat_lost), int(r.img_lost), pos])
    return md_table(header, rows)


def pivot(df, sample):
    d = df[df["sample"] == sample].copy()
    d["col"] = d.task.map(TASK_TITLE) + " " + d.partition
    pv = d.pivot_table(index="reason", columns="col", values="n", aggfunc="sum", fill_value=0)
    cols = [f"{TASK_TITLE[t]} {p}" for t in TASKS for p in PARTS]
    for c in cols:
        if c not in pv:
            pv[c] = 0
    pv = pv[cols]
    return md_table(["Reason"] + cols, [[idx] + [int(v) for v in row] for idx, row in pv.iterrows()])


def funnel_table(sample):
    d = funnel[funnel["sample"] == sample]
    rows = []
    for _, r in d.iterrows():
        rows.append([r.partition, int(r.parents_in_partition), r.manifest_reason, int(r.n)])
    return md_table(["Partition", "parents (centre rule)", f"manifest reason_{sample}", "parents"], rows)


# missing band values among the shared rows
def missing_table():
    rows = []
    FEAT = [c for c in pd.read_csv(OUT / "pt10_inputs" / "catalogue_presence_train.csv", nrows=1).columns
            if c not in ("clump_id", "y", "component")]
    for s in SAMPLES:
        for task in TASKS:
            for p in PARTS:
                d = pd.read_csv(OUT / "pt10_inputs" / f"catalogue_{task}_{p}.csv", dtype={"clump_id": str}, float_precision="round_trip")
                ids = set(members[(members["sample"] == s) & (members.task == task) & (members.partition == p)].clump_id)
                d = d[d.clump_id.isin(ids)]
                miss = d[FEAT].replace([np.inf, -np.inf], np.nan).isna().any(axis=1)
                rows.append([s, TASK_TITLE[task], p, len(d), int(miss.sum()), int((~miss).sum())])
    return md_table(["Sample", "Task", "Partition", "shared rows", "with at least one missing band-derived feature (flux, colour)",
                     "with all 14 features"], rows)


# ---- reproduction table -----------------------------------------------------------------------------------------------
def repro_table():
    rows = []
    for d in rc["models"]:
        if d["task"] == "mean_class":
            rows.append([d["key"], d["n_rows"], f"{d['max_abs_diff_raw_prediction']:.1e}", "-",
                         f"RMSE {d['refit_rmse']:.6f} (recorded {d['recorded_rmse']:.6f}; difference {d['refit_rmse'] - d['recorded_rmse']:+.1e}); "
                         f"MAE {d['refit_mae']:.6f} (recorded {d['recorded_mae']:.6f}; difference {d['refit_mae'] - d['recorded_mae']:+.1e}); "
                         f"clipped {d['clipped_count_refit']} (recorded {d['recorded_clipped_count']})",
                         "-",
                         "yes (within 1e-8)" if d["max_abs_diff_raw_prediction"] < 1e-8 and abs(d["refit_rmse"] - d["recorded_rmse"]) < 1e-8
                         and abs(d["refit_mae"] - d["recorded_mae"]) < 1e-8 and d["clipped_count_refit"] == d["recorded_clipped_count"] else "no"])
        else:
            rows.append([d["key"], d["n_rows"], f"{d['max_abs_diff_probability']:.1e}", d["n_label_flips"],
                         f"accuracy {d['refit_accuracy']:.6f} (recorded {d['recorded_accuracy']:.6f}); macro F1 {d['refit_macro_f1']:.6f} "
                         f"(recorded {d['recorded_macro_f1']:.6f}); class-1 recall {d['refit_class1_recall']:.6f} (recorded {d['recorded_class1_recall']:.6f})",
                         f"log loss {d['refit_log_loss']:.6f} (frozen csv {d['frozen_csv_log_loss']:.6f})",
                         "yes (scores and confusion matrix equal)" if d["refit_matches_recorded"] and d["max_abs_diff_probability"] < 1e-8 else "no"])
    return md_table(["Frozen model (21 Nov key)", "validation rows", "max abs difference of probability / raw prediction, refit vs 21 Nov csv",
                     "label flips", "recorded scores (refit; 21 Nov value in brackets)", "not recorded on 21 Nov, for reference",
                     "reproduced to the recorded precision"], rows)


def repeats_table():
    rows = []
    for name, d in rc["presence_lightgbm_gpu_repeats"].items():
        extra = f"{d['frozen_21_nov_log_loss']:.5f}" if "frozen_21_nov_log_loss" in d else "-"
        rows.append([{"own": "original training set -> original validation set", "shared_B": "sample B shared-train -> shared-validation",
                      "shared_A": "sample A shared-train -> shared-validation"}[name], d["n_validation_rows"], d["n_repeats"],
                     f"{d['log_loss_min']:.5f} / {d['log_loss_median']:.5f} / {d['log_loss_max']:.5f}", f"{d['log_loss_sd']:.5f}",
                     f"{d['accuracy_min']:.5f} to {d['accuracy_max']:.5f}", f"{d['max_pairwise_abs_probability_difference']:.3f}", extra])
    return md_table(["Fit", "validation rows", "refits", "log loss min / median / max", "sd", "accuracy range",
                     "max pairwise abs. difference of probability", "21 Nov frozen csv log loss"], rows)


# ---- overview tables --------------------------------------------------------------------------------------------------
def overview(sample, keys):
    header = ["Model"] + [f"{TASK_TITLE[t]}: {MAIN_NAME[t]} [95% CI]" for t in TASKS]
    rows = [[label_of(k)] + [f4(mval(sample, t, k, MAIN[t])) for t in TASKS] for k in keys]
    return md_table(header, rows)


def sec_overview(sample):
    header = ["Model (secondary; NOT part of the comparison)"] + [f"{TASK_TITLE[t]}: {MAIN_NAME[t]} [95% CI]" for t in TASKS]
    rows = [[label_of(k)] + [f4(mval(sample, t, k, MAIN[t])) for t in TASKS] for k in SEC_KEYS]
    return md_table(header, rows)


def combo_table(sample):
    header = ["Model (EXPLORATORY)"] + [f"{TASK_TITLE[t]}: {MAIN_NAME[t]} [95% CI]; selected penalty" for t in TASKS]
    rows = []
    for k in EXPL_KEYS:
        row = [label_of(k)]
        for t in TASKS:
            c = combo[(combo["sample__task"] == f"{sample}__{t}") & (combo.combination == k)].iloc[0]
            edge = "*" if c.at_grid_edge else ""
            row.append(f"{f4(mval(sample, t, k, MAIN[t]))}; {c.selected_lambda:.3g}{edge}")
        rows.append(row)
    return md_table(header, rows)


def combo_diff_table(sample):
    header = ["Model (EXPLORATORY)"] + [f"{TASK_TITLE[t]}: diff vs catalogue LightGBM (shared-train) [95% CI]" for t in TASKS]
    rows = [[label_of(k)] + [fd(dval(sample, t, k, "catalogue LightGBM (frozen)")) for t in TASKS] for k in EXPL_KEYS]
    return md_table(header, rows)


import platform
import sklearn
import scipy
import joblib
vers = {"Mac": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                "scipy": scipy.__version__, "joblib": joblib.__version__}}
assert (counts.cat_task_eligible == counts.cat_task_eligible_in_sky).all()   # the sky region removes no task-eligible row
n_B = {t: (int(n_of("B", t, "train", "shared")), int(n_of("B", t, "validation", "shared"))) for t in TASKS}
n_A = {t: (int(n_of("A", t, "train", "shared")), int(n_of("A", t, "validation", "shared"))) for t in TASKS}
det = rc["determinism_two_fits"]

text = f"""# Frozen cell-D catalogue models re-run on the clumps shared with the image dataset, against the image probe and the brightness-only control (second catalogue result, validation only)

Authoring agent/tool: Claude Code, desktop app (Code tab), Claude Sonnet subagent spawned by the primary assistant.
Model / reasoning effort: claude-sonnet-5-5 (as stated in the subagent's environment) / requested xhigh by the supervisor; the effective setting was not verified.
Date: 2026-11-27 (computations 23:43 to 23:55 +0800); README finalised 2026-11-28.
Source chat/session: 06e09333-8e5a-477a-97e5-57579d667411 (parent session).
Contributors and roles: Claude Sonnet subagent wrote and ran every script, check and output in this directory (on the Mac and on pt10) and wrote this README. Supervisor: Claude Opus 5.5 (primary assistant; wrote the task brief and relayed the user's decision on the main comparison and the CPU limit). The user decided that the main comparison trains and scores every model only on clumps eligible for both the catalogue and the image models, authorised pt10 for the heavy work and set the Mac CPU limit. Code imported from earlier work, attribution unchanged: the frozen week-9 loader and model code (`Runs/2026-11-21_week9_maruccia/scripts/data.py`, `model.py`; see that run's README), the probe helpers (`Runs/2026-11-27_image_probe_v1/scripts/probe_lib.py`, an earlier Claude Sonnet subagent).
Independence: implementation, checks and analysis by the same agent. NOT an independent check. The independent recomputations in `scripts/06_checks.py` (scikit-learn metrics, shared sets from the frozen loader's rows) are by the same author.
Attribution evidence: current session and spawn brief; write records of this session. `Reviews/AUTHORSHIP.md` was NOT updated (this run may write only inside this directory); the supervisor should add the index entry if this README is to be indexed.
Revision history: 2026-11-27, Claude Sonnet subagent: initial version.

> **Second catalogue result, post hoc: run after the image dataset changed the scored clumps; does not replace the 21 November frozen result; validation only.**
> The original 21 November results (`Runs/2026-11-21_week9_maruccia/cell_D_frozen_test_v1/` and the model backups) are untouched. Nothing here was scored on the test partition; no test file was opened (details under "Test-data discipline").

## What this is

The six frozen cell-D catalogue models of 21 November (presence, binary class and mean-class regression; LightGBM and random forest; buffer 0; the 14 base features; `complete_physical`; sky region), with their frozen hyper-parameters and seed (42), were refit **without any new tuning** on the clumps that are eligible for both the catalogue models and the image dataset (`Runs/2026-11-27_image_cutouts_v2`, sample B as main, sample A alongside), and compared with the image probe (`Runs/2026-11-27_image_probe_v1`: ResNet-18 and ConvNeXt-Tiny, field + target features), the brightness-only control and a constant, on **identical validation clumps**.

**Main comparison (the user's decision).** Every model is trained on the shared-train clumps and scored on the shared-validation clumps, for all three tasks: catalogue frozen configurations refit on shared-train (fit 1), image-probe configurations refit with the probe's selected penalty on shared-train (fit 3b), brightness-only control and constant refit on shared-train. Sample B is the main one, sample A is reported alongside. Models fitted on their own full training sets (fit 2, and the probe's existing predictions, fit 3a) appear **only** as a reproduction check and as secondary notes, labelled as not part of the comparison. The combinations (fit 5) are exploratory.

Shared clumps: B presence {n_B['presence'][0]} train / {n_B['presence'][1]} validation; B binary class and mean class {n_B['binary_class'][0]} / {n_B['binary_class'][1]}; A presence {n_A['presence'][0]} / {n_A['presence'][1]}; A binary class and mean class {n_A['binary_class'][0]} / {n_A['binary_class'][1]}.

Reading of "missing catalogue values": the catalogue-eligible rows are exactly the frozen loader's (task label, sky region, all seven physical features present). Clumps with a missing physical feature are excluded and enter no analysis. As in the frozen loader, clumps with missing band-derived features (Herschel fluxes, colours) stay in the sample (LightGBM treats them natively, the forest and the linear models use training medians); their numbers are in the table "Shared rows with missing band-derived features" below, in case the user wants a stricter set.

## Headline (validation; every model fitted on the shared-train clumps, scored on the shared-validation clumps)

Interval = percentile 95% bootstrap over the shared-validation clumps (1,000 resamples, one draw per sample and task shared by every model, so differences are paired). `diff` = model minus reference, so negative is better for log loss and RMSE. The intervals do not include the variability of the training set or of the fit, and the hyper-parameters of both sides were chosen on validation clumps that include these shared-validation clumps (catalogue: macro F1 or MSE of the three-seed mean on the 21 November validation set; probe: penalty on log loss or RMSE on the probe's validation set), so the scores are optimistic.

### Sample B (main)

{overview('B', HEAD_KEYS)}

### Sample A (alongside)

{overview('A', HEAD_KEYS)}

Full tables with the paired differences against the constant, the catalogue LightGBM and the brightness-only control and the other metrics follow (also in `outputs/results_metrics.csv`, `outputs/results_paired_differences.csv`, `outputs/results_tables.md`).

""" + "\n\n".join(
    f"#### Sample {s}, {TASK_TITLE[t]} (shared-validation clumps {int(n_of(s, t, 'validation', 'shared'))}; shared-train clumps {int(n_of(s, t, 'train', 'shared'))})\n\n{task_table(s, t, HEAD_KEYS)}"
    for s in SAMPLES for t in TASKS) + f"""

Notes on the numbers: the catalogue regression models are scored with their predictions bounded to [1, 2], as in the frozen scoring (none of the shared-validation predictions of either catalogue regression model was clipped, samples B and A: {sum(summ['clipped_catalogue_regression'].values())} clipped, `outputs/aggregate_summary.json`); the probe's ridge predictions are not bounded. The log loss clips probabilities at 1e-15 (the probe's definition). The frozen presence LightGBM (800 rounds, learning rate 0.2) and presence random forest (fully grown trees) are scored here with the log loss as defined above. The frozen settings were selected on macro F1 (classification and presence) and MSE (regression), not on log loss. The presence LightGBM was trained on the CUDA build, which is not bit-reproducible; the spread over {rc['presence_lightgbm_gpu_repeats']['shared_B']['n_repeats']} refits is in the section on reproduction (log loss sd {rc['presence_lightgbm_gpu_repeats']['shared_B']['log_loss_sd']:.4f} on B, {rc['presence_lightgbm_gpu_repeats']['shared_A']['log_loss_sd']:.4f} on A); the headline value is the first fit.

## Exploratory combinations (EXPLORATORY; not part of the comparison)

Linear models (the probe's classifier types: L2 logistic regression for presence and binary class, ridge for mean class) on the 14 catalogue features (the 12 positive-scale columns sign-preserving log1p transformed as in the probe's brightness features, the two colours untouched, shared-train medians for missing values, then standardised together with the other block) joined with the brightness-only features or the image-probe features (field + target). **The penalty is chosen on the shared-validation clumps themselves over the same 13-value grid (1e-4 to 1e2), so these scores are optimistic**; a star marks a selection at the first or last grid value. "Catalogue only, linear" is the same model on the catalogue block alone (a reference for the linear preprocessing). The preprocessing is a choice made here, not part of any frozen specification. Differences are against the headline catalogue LightGBM (shared-train).

### Sample B

{combo_table('B')}

{combo_diff_table('B')}

### Sample A

{combo_table('A')}

{combo_diff_table('A')}

The full per-task tables (all metrics, differences against the constant, the catalogue LightGBM and the brightness-only control) for these rows are in `outputs/results_tables.md`.

## Counts and reasons rows drop

Definitions. **Catalogue-eligible** = the rows of the frozen loader (`data.py`, unchanged, hash-checked against the snapshot) applied to the assembly v2 inputs: cell D, buffer 0, base features, `complete_physical`, paper sky region (10 <= l <= 60 deg, |b| <= 1 deg) and the task's label (presence: `eligible_presence`; binary class: `eligible_binary_class`; mean class: `eligible_mean_class_regression`). **Image-eligible** = clumps of the image dataset's sample B (or A), zero buffer, with the task's label (eligibility flag true and label not null). **Shared** = intersection, separately for train and validation (the shared-train and shared-validation sets are disjoint). The per-clump status of every clump is in `outputs/shared_sets/clump_status.csv`, the shared clump IDs in `outputs/shared_sets/membership.csv`. The sky region removes no task-eligible row in either partition (the "task label" and "in sky region" columns are equal).

### Counts, sample B

{counts_table('B')}

### Counts, sample A

{counts_table('A')}

### Why catalogue-eligible clumps are not image-eligible (reasons from `reason_B` / `reason_A` of `cutout_manifest.csv`, read with `float_precision='round_trip'`), sample B

{pivot(dcat, 'B')}

### The same, sample A

{pivot(dcat, 'A')}

### Why image-eligible clumps are not catalogue-eligible (sequential in the loader's order: label, sky, physical), sample B

{pivot(dimg, 'B')}

### The same, sample A

{pivot(dimg, 'A')}

"Not a row of assembly v2" are the two training clumps (18975, 20682) that return under sample B's footprint and are not in assembly v2 (see the dataset README); they have no catalogue-eligible partner. All other image-eligible clumps that are not shared lack at least one of the seven physical features.

### Image dataset funnel (parents of each partition by centre rule -> sample, manifest reasons; all labels and tasks together)

Sample B:

{funnel_table('B')}

Sample A:

{funnel_table('A')}

### Shared rows with missing band-derived features

{missing_table()}

## Identity of the inputs

The feature values of the shared rows are assembly v2's (the frozen loader's). They equal the image dataset's catalogue inputs: for every row present in both (train and validation, samples B and A) all 27 columns of `X_*` and all columns of `y_*` are identical as text (`outputs/verification/v2_vs_image_catalogue_inputs_identity.json`, 0 mismatching cells), and on the shared rows the seven physical and five Herschel flux columns are equal as numbers (`shared_rows_feature_identity.json`, 0 unequal cells). The labels of the shared rows equal between the loader and the image dataset's `y_*` files (asserted for every sample, task and partition). The Elia distance used to scale the fluxes to 1 kpc comes from the frozen spatial partition file read by the loader; the image dataset's catalogue inputs do not carry it.

## Reproduction check of the 21 November validation scores (fit 2 setup; NOT part of the comparison)

The six frozen configurations were refit on the full original catalogue training set (as on 21 November: the loader's training rows, seed 42, jobs 4, LightGBM on CUDA, in the original runtime, see below) and scored on the full original catalogue validation set, then compared with `cell_D_frozen_test_v1/{{key}}_validation.csv` and with the validation entries of that run's `metrics.json` (only the `validation` and `validation_rows` entries are read; no test entry is used).

{repro_table()}

Five of the six reproduce the 21 November validation predictions to within floating-point noise (largest difference of a probability or prediction 2.5e-9 for the LightGBM models; the random forests agree to 6.7e-16 or exactly) and every recorded validation score is reproduced (accuracy, macro F1, class-1 recall and the confusion matrix equal for the five classification models other than the presence LightGBM; RMSE and MAE within 1e-8 and the clipped count equal for the two regressions). **The presence LightGBM does not reproduce bit for bit**: two refits of the identical configuration on identical data differ on the CUDA build (largest difference of a probability {det['own__presence__lightgbm']['max_abs_diff_between_two_fits']:.3f} between two fits on the original training set, {det['shared_B__presence__lightgbm']['max_abs_diff_between_two_fits']:.3f} on B shared-train, {det['shared_A__presence__lightgbm']['max_abs_diff_between_two_fits']:.3f} on A shared-train), whereas the 100-round classification and regression LightGBM models agree between two fits to about 5e-9. The first presence refit differs from the 21 November csv by at most {next(d for d in rc['models'] if d['key']=='presence_lightgbm')['max_abs_diff_probability']:.3f} in a probability, flips one of {next(d for d in rc['models'] if d['key']=='presence_lightgbm')['n_rows']} predicted labels and has validation accuracy {next(d for d in rc['models'] if d['key']=='presence_lightgbm')['refit_accuracy']:.6f} against the recorded {next(d for d in rc['models'] if d['key']=='presence_lightgbm')['recorded_accuracy']:.6f}. The 21 November csv itself equals the recorded scores. The spread of {rc['presence_lightgbm_gpu_repeats']['own']['n_repeats']} refits (`scripts/02b_presence_gpu_repeats.py`, same code path):

{repeats_table()}

The 21 November csv's log loss ({rc['presence_lightgbm_gpu_repeats']['own']['frozen_21_nov_log_loss']:.5f}) lies inside the range of the refits ({rc['presence_lightgbm_gpu_repeats']['own']['log_loss_min']:.5f} to {rc['presence_lightgbm_gpu_repeats']['own']['log_loss_max']:.5f}); its accuracy ({rc['presence_lightgbm_gpu_repeats']['own']['frozen_21_nov_accuracy']:.6f}) lies inside the range of the refits' ({rc['presence_lightgbm_gpu_repeats']['own']['accuracy_min']:.6f} to {rc['presence_lightgbm_gpu_repeats']['own']['accuracy_max']:.6f}). The comparison uses the same code path, so the presence LightGBM numbers in it carry this GPU run-to-run noise.

## Secondary notes (NOT part of the comparison)

These rows are scored on the same shared-validation clumps but come from models fitted on their own full training sets: the catalogue models on the full original catalogue training set (fit 2; its predictions on the shared-validation clumps are the refit of the reproduction check) and the image probe, brightness-only control and constant on the probe's own training set (fit 3a: the probe's existing validation predictions restricted by clump ID; the probe's csv is rounded to ten decimals). Those probe-side training sets contain the clumps that lack catalogue values; the scored clumps are shared ones only. The rows are labelled in the full tables (`outputs/results_tables.md`) with paired differences within this group.

### Sample B

{sec_overview('B')}

### Sample A

{sec_overview('A')}

## Environment and versions

| Step | Where | Interpreter and packages |
|---|---|---|
| Catalogue refits (stage 2, 2b) | pt10, `~/astro-week9-pilot-20261121/runtime` used read-only as interpreter (`python -I -B`) | Python {env_cat['python'].split()[0]}, numpy {env_cat['numpy']}, pandas {env_cat['pandas']}, scipy {env_cat['scipy']}, scikit-learn {env_cat['scikit-learn']}, LightGBM {env_cat['lightgbm']} (CUDA build, `lib_lightgbm.so` SHA-256 `{env_cat['lib_lightgbm_so_sha256']}`), joblib {env_cat['joblib']}; GPU {env_cat['nvidia_smi']} |
| Probe-type refits and combinations (stage 3) | pt10, `~/astro-tabpfn-20261126/venv` used read-only as interpreter (`python -I -B`) | Python {env_probe['python'].split()[0]}, numpy {env_probe['numpy']}, pandas {env_probe['pandas']}, scikit-learn {env_probe['scikit-learn']}, scipy {env_probe['scipy']}, joblib {env_probe['joblib']}; OMP_NUM_THREADS {env_probe['OMP_NUM_THREADS']}, 8 worker processes |
| Shared sets, checks, aggregation, bootstrap, tables (stages 1, 4 to 8) | Mac | Python {vers['Mac']['python']}, numpy {vers['Mac']['numpy']}, pandas {vers['Mac']['pandas']}, scikit-learn {vers['Mac']['scikit-learn']}, scipy {vers['Mac']['scipy']}, joblib {vers['Mac']['joblib']} |

Against `Runs/2026-11-21_week9_maruccia/requirements.txt` (numpy 1.26.3, pandas 2.1.4, scipy 1.11.4, scikit-learn 1.3.0, lightgbm 4.6.0, Boruta 0.4.3, joblib 1.2.0): the catalogue refits ran in the same environment that produced the frozen results (the week-9 runtime on pt10: every pinned package equal, Python 3.11.18 as in `training_environment.txt`, and the LightGBM library hash equal to the one recorded there); Boruta is not used. The Mac steps use numpy {vers['Mac']['numpy']}, pandas {vers['Mac']['pandas']}, scikit-learn {vers['Mac']['scikit-learn']}, scipy {vers['Mac']['scipy']}, joblib {vers['Mac']['joblib']}; they fit no model and only compute metrics, bootstraps and tables. The probe-type refits use the environment the probe itself used on pt10 (Python 3.10.15, numpy 1.26.4, scikit-learn 1.5.2, scipy 1.14.1, pandas 2.2.3, joblib 1.4.2: the probe's `environment.json`); these differ from the week-9 pins (Python 3.10.15 against 3.11.18, numpy 1.26.4 against 1.26.3, pandas 2.2.3 against 2.1.4, scipy 1.14.1 against 1.11.4, scikit-learn 1.5.2 against 1.3.0, joblib 1.4.2 against 1.2.0); no LightGBM and no random forest runs there. The refits on the probe's own training clumps with the same settings reproduce the probe's saved validation predictions exactly (maximum absolute difference 0.0 for all 18 refits: 3 configurations x 3 tasks x 2 samples, `outputs/probe_refit_results.json`), which is the check that this environment and my code path equal the probe's. The existing venv `~/astro-tabpfn-20261126/venv` has LightGBM 4.7.0 without CUDA; it was **not** used for LightGBM, because the frozen LightGBM models were trained on the CUDA build (see deviation 1).

## Deviations from the brief, literal readings and things not done

1. **Interpreter for the catalogue refits.** The brief allowed the existing tabpfn venv (LightGBM 4.7.0) or a new venv. That venv's LightGBM has no CUDA support (`CUDA Tree Learner was not enabled in this build`), while the frozen models were fitted with `device_type='cuda'` on LightGBM 4.6.0. I therefore used the week-9 runtime (`~/astro-week9-pilot-20261121/runtime`, the environment that produced the frozen models) read-only as interpreter, with `python -I -B`, no installation and no download. Nothing in that directory was changed (a `find` for files newer than the start of the run in `~/astro-week9-pilot-20261121`, `~/astro-tabpfn-20261126` and `~/astro-probe-20261127`, repeated after the last run, found none).
2. **The frozen presence LightGBM is not bit-reproducible** (CUDA build); see the reproduction section. Run-to-run spread is reported; the headline uses the first fit. Stage 2b (20 refits of the presence LightGBM on the three training sets) is an addition to the brief, made to quantify this.
3. **Seeds.** Only the frozen model's seed (42) is used. The other two seeds of the frozen sweep (17, 103) were used there for selection only and are not refit here.
4. **Penalty of the probe refits.** The probe's selected penalty strength lambda (not the scikit-learn parameter) is kept; the scikit-learn parameter is recomputed with the probe's rule for the number of training clumps of the refit (`C = 1 / (n_train * lambda)`, `alpha = n_train * lambda`; `probe_lib.sk_param`).
5. **Brightness-only and image configurations.** Sample B: the "(no validity)" configurations (ResNet-18 and ConvNeXt-Tiny field + target, the plan's main) and the primary brightness-only control; sample A: field + target and brightness-only. The probe's field-only, validity and variant configurations are not refit. The brightness and image features are the probe's saved ones (their SHA-256 equal the probe's provenance).
6. **Combination preprocessing** (log1p of the 12 positive-scale catalogue columns, training-median imputation, joint standardisation) and the reference "catalogue only, linear" were chosen here; they are exploratory and optimistic (penalty on shared-validation). Several selections sit at the first grid value (marked with a star); no selected fit failed to converge.
7. **Catalogue regression** is scored with predictions bounded to [1, 2] (frozen convention); the raw values are in the per-clump files.
8. **Bootstrap seeds** follow the probe's scheme (20261127 + 1000 * sample index + 10 * task index); the clump counts differ, so the draws differ from the probe's. The paired-difference references are the constant, the catalogue LightGBM (frozen) and the brightness-only control of the same group.
9. **Manifest and `metrics.json` reads.** The cutout manifest (17,596 parents, columns `clump_id, section, incl_A, incl_B, status, reason_A, reason_B`) was read in full; rows of test-section parents were not used, counted in any output or joined to anything (the funnel table filters on the train and validation sections). During exploration I printed totals of the manifest status and reason columns over all parents, which include test-section parents; they are the counts already published in the dataset README. The 21 November `metrics.json` was parsed whole, but only its `validation` entries and `validation_rows` were used; no test value was printed or used.
10. **pt10 side effects.** All files written on pt10 are under `~/astro-catrerun-20261127/`. A search of the home directory (excluding that directory) for files modified since the start of the run found only desktop-session background files: the GNOME file indexer's cache (`~/.cache/tracker3`) and a remote-access application's logs (`~/.local/share/todesk/Logs`); I did not touch them, and nothing under the three existing run directories or the CUDA compute cache (`~/.nv`) changed. `pip` was never run. No package was downloaded or installed on either machine.
11. **Not done:** test scoring; any new tuning; re-extraction of image features; the 21 November neural-network run (`Runs/2026-11-21_cell_D_neural`, not re-run); field recognition; `Reviews/AUTHORSHIP.md` (outside the write scope); git (read-only queries only).
12. **Provenance.** `outputs/provenance.json` is written after this README and lists the README's SHA-256 (it does not list itself).

## Test-data discipline

Only the train and validation partitions are named in the code (`cr_common.PARTITIONS`); `scripts/06_checks.py` scans the code lines of every script for any test file name, test partition literal or `allow_test` unlock (none). The frozen loader was called for `train` and `validation` only. Image-side files read: `ids_*`, `y_*`, `X_*` of the image dataset's catalogue inputs for train and validation, `cutout_manifest.csv` (see deviation 9), the probe's train/validation exports, features and fits. Nothing was copied to pt10 that holds a test clump: the probe's features, brightness arrays and labels contain train and validation clumps only (14,035 / 13,954 clumps with longitude below 47 deg, per the probe's export manifest); the catalogue bundle holds the loader's train and validation rows. No test `y_` or `diagnostics_` file, no test image and no test score was opened or computed.

## Files

| Path | Content |
|---|---|
| `scripts/cr_common.py` | paths, constants, hashing |
| `scripts/01_define_shared.py` | Mac: frozen-loader rows and flags, image-side labels, shared sets, counts and reasons, identity checks, the pt10 input bundle |
| `scripts/02_catalogue_fit.py`, `02b_presence_gpu_repeats.py` | pt10 (week-9 runtime): frozen configurations refit on shared-train (comparison) and on the original training set (reproduction), determinism, repeats |
| `scripts/03_probe_refit.py` | pt10 (probe-type environment): probe, brightness and constant refits on shared-train, pipeline check, exploratory combinations |
| `scripts/04_reproduction_check.py` | Mac: comparison with the 21 November validation csv and recorded scores |
| `scripts/05_aggregate.py` | Mac: per-clump predictions, metrics, bootstrap, tables |
| `scripts/06_checks.py`, `07_make_readme.py`, `08_provenance.py` | checks, this README, provenance |
| `outputs/shared_counts.csv`, `drops_*.csv`, `image_dataset_funnel.csv`, `shared_sets/` | counts, reasons, membership, per-clump status |
| `outputs/results_metrics.csv`, `results_paired_differences.csv`, `results_tables.md`, `combination_selected_penalties.csv`, `aggregate_summary.json` | scores with intervals, differences, all tables |
| `outputs/predictions/{{sample}}__{{task}}_shared_validation_predictions.csv` | per-clump shared-validation predictions of every model (columns `group__model`) |
| `outputs/cat_preds/`, `cat_preds_repeats/`, `probe_preds/` | raw predictions from pt10 (catalogue refits with their metadata, repeats, probe-type refits and combination grids) |
| `outputs/reproduction_check.json`, `cat_determinism.json`, `probe_refit_results.json`, `env_*.json`, `pt10_logs/`, `checks.log`, `verification/` | checks, environments, logs |
| `outputs/pt10_inputs/` | the bundle copied to pt10 (loader rows of train and validation, membership, frozen configurations) |
| `outputs/provenance.json` | input, code and output hashes, environments |

## How to rerun

```bash
export PYTHONDONTWRITEBYTECODE=1
# Mac (project root is the Astro x AI directory)
python -B Runs/2026-11-27_catalogue_rerun_shared_v1/scripts/01_define_shared.py
# copy outputs/pt10_inputs to ~/astro-catrerun-20261127/inputs, the probe's export_meta, brightness arrays, selected_configs.csv, the
# fits of the configurations used and the 8 feature files to inputs/probe, the frozen model.py to frozen/, and scripts/ to scripts/
# pt10
~/astro-week9-pilot-20261121/runtime/bin/python -I -B scripts/02_catalogue_fit.py ; ... scripts/02b_presence_gpu_repeats.py
OMP_NUM_THREADS=2 CR_JOBS=8 ~/astro-tabpfn-20261126/venv/bin/python -I -B scripts/03_probe_refit.py
# Mac, after copying outputs/{{cat_preds,cat_preds_repeats,probe_preds,*.json}} back
python -B scripts/04_reproduction_check.py ; python -B scripts/05_aggregate.py ; python -B scripts/06_checks.py
python -B scripts/07_make_readme.py ; python -B scripts/08_provenance.py
```
"""
(C.RUN / "README.md").write_text(text)
print("README written", len(text), "characters")

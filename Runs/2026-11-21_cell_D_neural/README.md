# Cell D tabular neural network run (README added 2026-11-28)

```text
Authoring agent/tool: Claude Code, desktop app (Code tab), Claude Sonnet subagent spawned by the primary assistant (this README, FROZEN.json, the evaluate.py guard, extended_validation_metrics.py and metrics_extended_validation.csv only).
Model / reasoning effort: claude-sonnet-5-5 (stated by the subagent environment); reasoning effort requested as xhigh by the supervising assistant, effective setting not verified.
Date: 2026-11-28
Source chat/session: 370456ee-1698-4ac0-bca7-58d32681e106 (parent session, taken from the scratchpad path; the subagent's own session ID is unknown).
Contributors and roles: Claude Sonnet subagent wrote the additions listed above at the request of the supervising Claude Code primary assistant, which relayed remediation item S3 of Reviews/2026-11-28_antigravity_ml_and_pipeline_code_audit.md (audit by Antigravity). The ORIGINAL run (train.py, evaluate.py as first written, the saved winner/trials/prediction/metrics files) was not written by this agent; its author and model are unknown (not recorded in this directory; not inferred from file timestamps or style).
Independence: implementation and its tests by the same agent; not an independent check.
Attribution evidence: current subagent task message and tool/write records of this session; none for the original run.
Revision history: 2026-11-28, Claude Sonnet subagent: README, FROZEN.json, evaluate.py non-overwrite guard, validation-only extended metrics (initial).
```

## What this directory is

A small tabular neural-network baseline on the Cell D, buffer 0, `base` feature set of the Week 9 loader
(`Runs/2026-11-21_week9_maruccia/scripts/data.py`), with three tasks: `regression` (mean_class; loss
`(1 + sigmoid(logit) - y)^2`), `presence` (`has_detected_yso`; binary cross-entropy) and `classification`
(`binary_class`; binary cross-entropy).

* `train.py`: one-hidden-layer ReLU networks (widths 4, 8, 16; learning rate 3e-4/1e-3/3e-3; weight decay 0/0.01; seeds 42, 17,
  103), trained on GPU (`cuda`, CUDA-graph batched), median imputation and standardisation fitted on the training rows,
  early stopping with patience 25 on the validation loss (log loss, or RMSE for regression), winner = lowest 3-seed mean
  validation score. Saves `{task}_trials.csv` and `{task}_winner.npz` (weights of the three seeds).
* `evaluate.py`: re-computes a `linear` comparator on the training rows (logistic regression `C=1e6`; sigmoid-link
  least squares for regression), scores the three saved networks, and attaches the frozen Week 9 random forest and LightGBM
  predictions (`Runs/2026-11-21_week9_maruccia/cell_D_frozen_test_v1/`). Writes `{task}_{validation,test}.csv` and `metrics.csv`.
* Saved results (frozen, never modified): `metrics.csv`, `{task}_{validation,test}.csv`, `{task}_trials.csv`, `{task}_winner.npz`.

`metrics.csv` reports accuracy, log loss and AP for the classification tasks and RMSE, MAE and mixed_MAE for regression.
It does not report `macro_f1` or `class1_recall`, the metrics the Week 9 tree baselines were tuned on (audit item S3).

## Governance added on 2026-11-28

1. `FROZEN.json` records the SHA-256 of all 15 files that existed before this remediation (taken before any change, including the
   ORIGINAL `evaluate.py`, `bbdddf27...cae3`, which also equals `git show HEAD:Runs/2026-11-21_cell_D_neural/evaluate.py`),
   the SHA-256 of the edited `evaluate.py` separately, and the SHA-256 of the files added today. All 15 original files share one modification time
   (2026-11-26 22:33 local); that is not evidence of when each was created.
2. `evaluate.py` has a non-overwriting guard (the scoring code and metrics are unchanged):
   * The default invocation refuses to start (before any data is loaded) when `metrics.csv` or any `{task}_{part}.csv` exists in this
     directory. Dangling symlinks count as existing.
   * `--force-new-output-dir DIR` writes all outputs to `DIR`, which must NOT exist yet and must differ from this directory.
   * Every output is created with exclusive mode (`open(path, "x")`), so an existing file is never overwritten even on a race.
   * Note that scoring itself still loads and scores the test partition (it always did). Running it, even into a new directory, therefore
     needs the user's authorisation of test evaluation under the project's test-set discipline.
   * Regression tests: `Runs/2026-11-28_security_fixes_v1/tests/test_cell_d_guard.py`.
   * The top-level `backup/manifest.json` (from commit `bc5128d4`) records the original `evaluate.py` hash, so `backup/verify_snapshot.py`
     will now report this one path as changed (expected; the backup manifest was not edited).
3. No model was refit and no network weight was reloaded for the new numbers below.

## Extended VALIDATION metrics (new file `metrics_extended_validation.csv`)

Produced by `extended_validation_metrics.py` from the saved `{task}_validation.csv` files only. Hard labels for the classification tasks
use the scikit-learn convention (positive if `p > 0.5`). Parity checks against the existing files (all within 1.2e-16):
accuracy, log loss and AP of the 12 classification rows of `metrics.csv` (validation), and RMSE, MAE and mixed_MAE of the 6 regression rows.
For the frozen random forest and LightGBM rows, the macro F1, class-1 recall and accuracy computed here from the saved
probabilities equal, to 12 digits, the validation entries recorded in `Runs/2026-11-21_week9_maruccia/cell_D_frozen_test_v1/metrics.json`
(only the `validation` entries of that file were read; the test entries were not used). Tree `metrics.csv` accuracy used the saved
`predicted` column; its agreement with `p > 0.5` accuracy confirms the same label rule.

Validation, macro F1 / class-1 recall at `p > 0.5`:

| task | rows | linear | neural 42 | neural 17 | neural 103 | random forest | LightGBM |
|---|---|---|---|---|---|---|---|
| presence | 1815 | 0.5805 / 0.1899 | 0.6386 / 0.3204 | 0.6216 / 0.2723 | 0.6333 / 0.3112 | 0.5945 / 0.2426 | 0.6103 / 0.3066 |
| classification (binary_class) | 437 | 0.6615 / 0.4714 | 0.6595 / 0.4214 | 0.6653 / 0.4286 | 0.6458 / 0.4143 | 0.6498 / 0.3786 | 0.6849 / 0.4500 |

Caveats for reading these numbers:
* The neural networks' validation scores are not held out: early-stopping epoch and the winning configuration were chosen on the validation
  log loss/RMSE, and the tree models were selected on validation as well (according to the 2026-11-28 audit, on macro F1 at 0.5 for the
  Week 9 `original` configurations; not re-checked here). The two selection criteria differ, so a validation difference is not a clean
  model comparison.
* The `presence` classification threshold of 0.5 gives low class-1 recall for every model (0.19 to 0.32); a macro F1 comparison at 0.5 is
  threshold-sensitive.
* Regression has no macro F1 or class-1 recall; its metrics are the three that `evaluate.py` reports (see the CSV).

**Test-partition extended metrics are deliberately NOT computed.** `extended_validation_metrics.py` never opens `{task}_test.csv`. Computing
macro F1 and class-1 recall on the test partition is pending explicit user authorisation. (The audit's quoted test macro F1 values were not
reproduced or checked here.)

## Files

| file | status |
|---|---|
| `train.py`, `{task}_trials.csv`, `{task}_winner.npz`, `{task}_validation.csv`, `{task}_test.csv`, `metrics.csv` | original, unchanged (hashes in `FROZEN.json`) |
| `evaluate.py` | edited 2026-11-28 (guard only); original and edited hashes both in `FROZEN.json` |
| `README.md`, `FROZEN.json`, `extended_validation_metrics.py`, `metrics_extended_validation.csv` | added 2026-11-28 |

# Hand-written tiny network (Cell D, buffer 0) - evaluation harness

A human-reasoned, NOT trained, 14 -> 4 (ReLU) -> 1 network is scored on two Cell D
tasks (buffer 0, base feature set, 14 features): `presence` (binary, sigmoid output)
and `regression` (mean class in [1, 2], output = 1 + sigmoid). No model is fitted
anywhere in this directory: no optimizer, no regression, no gradient step.

Harness code written 2026-11-21 by a Claude Code subagent (model per its system
prompt: claude-sonnet-5-5; launched with effort=xhigh; session ID unknown). This is
tooling, not a review.

## Interpreter

```
/Users/vold/opt/anaconda3/bin/python3     # Python 3.9.18
```

numpy 1.26.3, pandas 2.1.4, scipy 1.11.4, scikit-learn 1.3.0 - identical to the pins in
`Runs/2026-11-21_week9_maruccia/requirements.txt`. System `/usr/bin/python3` has no numpy.
Run everything from the project root; paths resolve from the script location, so the
working directory does not matter for correctness.

## Layout

| path | purpose |
|---|---|
| `scripts/common.py` | `load_train(task)`, `preprocess`, `load_weights` (validating), `forward`, metrics, `save_preprocessing`. `python scripts/common.py` writes both stats files. Train-only: it contains no validation/test loading. |
| `scripts/describe_inputs.py` | TRAIN inputs only (no targets): per-feature distribution tables, z-scale reference, log10 summaries, z correlation matrix. Writes `outputs/input_distributions_{task}.md/.json`, prints the markdown. |
| `scripts/eval_train.py` | TRAIN rows only: metrics vs constant baselines, calibration deciles, per-feature quintile tables, per-hidden-unit diagnostics. |
| `scripts/evaluate_heldout.py` | One-shot validation + test scoring of first and final weights. Refuses to run without a matching `FROZEN.json`. **Do not run until the final weights are frozen.** |
| `weights/` | One JSON per network version, e.g. `presence_v0.json`, `regression_v0.json`. |
| `preprocessing/{task}_train_stats.json` | TRAIN-only median / center / scale / n_rows / missing counts. |
| `outputs/` | Input description, held-out scores and per-row predictions. |

## Commands

```
PY=/Users/vold/opt/anaconda3/bin/python3
R=Runs/2026-11-21_handwritten_nn
$PY $R/scripts/common.py                       # save preprocessing stats (both tasks)
$PY $R/scripts/describe_inputs.py              # input distributions (no targets)
$PY $R/scripts/eval_train.py --task presence   --weights $R/weights/presence_v0.json   [--out PATH]
$PY $R/scripts/eval_train.py --task regression --weights $R/weights/regression_v0.json [--out PATH]
```

`--weights` also accepts a bare file name (looked up under `weights/`).

## Preprocessing (matches the existing neural benchmark; per task, TRAIN X only)

```
median = x.median(); filled = x.fillna(median)
center = filled.mean(); scale = filled.std(ddof=0).replace(0, 1)
z = (x.fillna(median) - center) / scale
```

The presence and regression tasks have different row sets, hence different stats.
Colour features are signed; `color_70_250` and `color_250_350` are never log-transformed here.

## Weights JSON

```
{"task": "presence", "version": "v0", "feature_order": [14 names in X column order],
 "W1": [[14 floats] x 4], "b1": [4], "w2": [4], "b2": float,
 "unit_names": [4 strings], "output": "sigmoid" | "one_plus_sigmoid"}
```

`h = relu(z @ W1.T + b1)`, `s = h @ w2 + b2`; presence `p = sigmoid(s)`, regression
`pred = 1 + sigmoid(s)`; float64. `load_weights` rejects wrong shapes (must be 4x14 / 4 / 4 /
scalar, 65 parameters), non-finite values, a `feature_order` that differs from the loader's
column order, and an `output` that does not match the task.

## Blinding protocol

- Development uses the `train` partition only (`load_train`). Nothing under `validation` or
  `test` is loaded, scored or inspected until the final weights are frozen.
- `describe_inputs.py` never touches targets. `eval_train.py` is the only script that reports
  training-target diagnostics, and only against training rows.
- The validation/test loaders exist only in `evaluate_heldout.py` (`allow_test=True` for test).
  It checks `FROZEN.json` before loading anything held out.
- `FROZEN.json` (create it by hand when the final weights are frozen):

  ```
  {"frozen_at": "<date/free text>",
   "final_weights": {
     "presence":   {"file": "weights/presence_vN.json",   "sha256": "<hex>"},
     "regression": {"file": "weights/regression_vN.json", "sha256": "<hex>"}}}
  ```

  Hashes: `shasum -a 256 $R/weights/presence_vN.json`. The script requires `--final` to name
  exactly these files and their current SHA-256 to equal the listed hashes.
- Held-out run (once, after freezing):

  ```
  $PY $R/scripts/evaluate_heldout.py --first presence_v0.json regression_v0.json \
                                     --final presence_vN.json regression_vN.json
  ```

  It refits the TRAIN stats in-script and asserts equality with the saved JSON, scores
  `first` and `final` (plus a constant train-mean/base-rate baseline row) on train,
  validation and test, records weights SHA-256s, and writes `outputs/heldout_scores.csv/.json`
  and `outputs/predictions_{task}_{split}.csv` (clump_id, y, first_pred, final_pred).

## Experiment record (added by the parent Claude session)

- `REVISION_LOG.md`: feature semantics, v0 design rationale, the disclosed protocol deviation, every revision (error pattern, numerical changes, reasoning), and the SHA-256 freeze table.
- `FROZEN.json`: final versions (`presence_v2`, `regression_v3`) frozen before held-out scoring.
- `RESULTS.md`: held-out scores, benchmark comparison, and which ideas held up.
- `outputs/train_eval/`: training diagnostics per version. `outputs/heldout_scores.*`, `outputs/comparison_with_benchmarks.csv`, `outputs/heldout_idea_checks.txt` and `outputs/predictions_*.csv` hold the held-out results.

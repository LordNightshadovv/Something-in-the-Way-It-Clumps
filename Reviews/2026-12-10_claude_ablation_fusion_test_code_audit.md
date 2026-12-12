# Independent code audit: catalogue ablation test and fusion test packages

```text
Authoring agent/tool: Claude Code, desktop app (Code tab), primary assistant
Model / reasoning effort: claude-opus-5-5 / reasoning effort not verified
Date: 2026-12-10
Source chat/session: c9070164-0389-4fd7-9537-340fddad8a3b (from this session's saved tool-result path)
Contributors and roles: Claude Code primary assistant audited the fusion test package (Runs/2026-12-10_fusion_test_colab) itself, spot-checked the ablation findings in run.py, and wrote this review. A read-only general-purpose subagent spawned by the primary (model not verified; by default it inherits the parent model) audited the catalogue ablation test package (Runs/2026-12-10_catalogue_ablation_test_colab): it diffed ported modules against Dec 9, rebuilt the zip and notebook in the scratchpad and ran synthetic_check.py with a LightGBM stand-in. The user requested the audit.
Independence: Independent of the implementation. Both packages were written by Codex (and its delegated agents), not by Claude. Neither the primary nor the subagent read the Codex reviews of these packages before forming findings. The subagent was given the code and the audit brief, not the primary's conclusions. The fusion test package uses outputs of the Claude-authored class-fusion run (Runs/2026-12-10_fusion_class_colab) as inputs; that run itself was not audited here.
Attribution evidence: current chat, spawn record, tool and write records of this session.
Revision history: 2026-12-10, Claude Code primary assistant (claude-opus-5-5), initial version. 2026-12-10 (later), same author, appended "Fixes applied" section; findings above unchanged.
```

**Verdict.** No bug that changes results and no way for a gate to pass silently was found in either package. Both can be run on Colab as they are. The minor items below are robustness, documentation or test-coverage points.

Nothing was run on real test data. The work consisted of reading code, diffing against the Dec 9 originals, rebuilding the input zip and notebook in a scratchpad, and running synthetic checks. The fusion package's input zip was opened only to read column headers, value ranges of already-scored Dec 1 reference predictions, and catalogue feature medians; no new test prediction or metric was computed.

## 1. Catalogue ablation test (`Runs/2026-12-10_catalogue_ablation_test_colab/`)

Audited by the subagent; items 1.4 and 1.5 and the gate logic were re-read by the primary in `code/run.py`.

### Checked and correct

- **Package integrity.**
  - The zip rebuilt from `build.py` (paths redirected to the scratchpad) is byte-identical (sha256 `302ea4d0…89ac`).
  - The regenerated notebook is byte-identical, and its pinned hash matches the zip.
  - The zip's code matches `code/`.
- **Ported code.** All 9 presence/binary and 6 mean-class modules are byte-identical to the Dec 9 `code/` copies, so only `run.py` and `build.py` are new code.
- **No test leakage.**
  - Preprocessing, fitting and linear C selection (pinned per-clump folds, joined by `clump_id`) use training rows only.
  - Train, validation and test are disjoint by clump, and test components are disjoint from train and validation components (`run.py:154-164`).
- **Same models.** The models that pass the validation gate are the ones scored on test; nothing is refitted.
- **Gate is strict.**
  - Each task, model, feature set and seed must match exactly one archived Dec 9 row.
  - A non-finite observed value fails.
  - The linear selected C must match `linear_selected_C.csv` (rtol 1e-8).
  - The reference columns are correct: log loss for classification, clipped RMSE for mean class.
  - The pinned package versions equal the Dec 9 Colab environment.
- **Labels.**
  - Presence and binary class use v3.2 (`r3_*`); mean class uses v3.1 (`r2_*`).
  - `build.py` checks test `y` against the export labels (to 1e-12).
- **Features, bootstrap and verdict.**
  - The feature-set definitions are identical to Dec 9.
  - The sky blocks use the same `sky_blocks` function.
  - One bootstrap weight matrix per task and scheme is shared by all feature sets, models and seeds, so the draws are paired.
  - The sign is set minus full, and "mean3" averages per-seed metrics, not predictions.
  - The four-group verdict rule equals Dec 9's `decide()`, plus a stricter all-draws-finite requirement.
- **Synthetic run.** `synthetic_check.py` passes end to end. A HistGradientBoosting stand-in replaced LightGBM, which is not installed locally, so this run checks the plumbing only, not LightGBM's numbers.

### Minor issues

1. **Cohort differs from Dec 1 (note, not a bug).**
   - Relative to the Dec 1 scorer inputs, the package drops 4 presence clumps (24476, 24477, 24478, 29138) and 1 binary/mean-class clump.
   - These clumps are absent from the B image export, so dropping them is correct under the Dec 9 "shared cohort" definition.
   - As a result, full-set test metrics will not equal Dec 1's headline catalogue numbers. The README should say so.
2. **Bootstrap seed not recorded (documentation).**
   - `run.py:252` uses `20261210 + 10·task_index + (scheme == "component")`, which differs from Dec 9's `base + 1000·task_index + 100·scheme_index`.
   - The seed is not recorded in `paired_differences.csv` or `analysis.json`.
   - Pairing is unaffected.
3. **Re-running the run cell fails (usability).**
   - `run.py:10` creates the output directory with `exist_ok=False`, so re-running the cell after any failure raises `FileExistsError`; the upload cell has to be repeated.
   - `run.py` does not re-verify hashes, cohort sizes or library versions. Only the notebook's upload cell checks hashes, which is sufficient on the Colab path.
4. **Gate checks in-memory models, test scoring uses reloaded copies (plausible, not demonstrated).**
   - The gate scores the in-memory fits. Test scoring reloads them from `joblib` files (`run.py:132`, `run.py:189-197`).
   - The reload is exact for sklearn and the linear model. For LightGBM it is expected to be exact (pickled through its model string), but this was not confirmed locally.
   - Suggested fix: recompute the validation metric after `joblib.load` and assert that it equals the gated value.
5. **LightGBM seeds give identical results (note).** Seeds 42 and 17 give identical LightGBM metrics in the Dec 9 references, because no subsampling is configured. LightGBM's "mean3" therefore equals "seed42"; only the forest varies by seed. Dec 9's PLAN already states this.

## 2. Fusion test (`Runs/2026-12-10_fusion_test_colab/`)

Audited by the primary assistant.

### Checked and correct

- **Extraction matches the original.**
  - The test path calls `PT.extract_v2(..., "gray", ("none",))` on `B_X_allsub.npy` with `PL.ellipse_cell_weights(B_ellipse)`.
  - This is the same path as the original extractor (`Runs/2026-11-28_image_probe_v2/scripts/extract_features_v2.py:117-118`).
- **Parity gate covers the embedding layout.** It compares all 7,680 coordinates for 12 validation clumps against `frozen_fusion.npz`, so the field-then-target concatenation order is checked.
- **Validation replay.**
  - All 24 trained heads must reproduce their saved validation predictions (atol and rtol 2e-5). Mean class is compared on the unclipped `_raw` columns.
  - The catalogue reference column is checked against the validation rows (1e-10).
  - Test inference requires `validation_gate_passed`, which is reset at the start of the gate cell.
- **Joins.**
  - All joins are one-to-one on `clump_id`.
  - Cohort sizes are enforced (2,473 presence; 648 for each class task).
  - Test labels are cross-checked between the Dec 1 test features, the archived reference and `B_labels`.
  - Images are indexed by their position in `B_index.csv`.
- **Catalogue references.**
  - For presence and binary class, `pred` equals `probability_class_1`.
  - For mean class, `pred` equals `raw_prediction`, which equals its clipped value.
- **Catalogue preprocessing.**
  - Signed log1p is applied to the first 12 of the 14 inputs, then training-median imputation and standardisation, as in training.
  - Test feature units agree with training: temperature, colours and `t_bol` have similar medians. Masses and luminosities are lower in the test region, a regional covariate shift rather than a units error.
  - Missing-value fractions are similar.
- **Sky blocks and bootstrap.**
  - The block definition is identical to the project's `sky_blocks`. Test longitudes run from 47° to 60°, so there is no wrap at 0°/360°.
  - The 2,000-draw block bootstrap is paired across all comparisons.
  - "mean of 3 seeds" averages metrics, not predictions.
  - The sign is first minus second.
  - Binary accuracy uses the project's strict `p > 0.5` rule.
- **Notebook and tests.** The notebook embeds `scripts/inference.py` verbatim and pins the input zip's SHA-256. `tests/test_losses.py` passes (4 tests).

### Minor issues

1. **Pooling not gated on test.** The parity gate uses the pre-computed validation pooling weights (`parity_pool.npy`), while the test path computes them with `ellipse_cell_weights`. That is the same function the original pipeline used, so the risk is low, but the test-path pooling itself is not gated.
2. **Output-folder fragility.**
   - `report()` writes to the module-global `O`, which the notebook reassigns.
   - If the validation cell fails partway and is re-run, `root` becomes `…/validation` and the output folders end up nested.
   - Only file locations are affected, not numbers.
3. **Dead code.** `indices` at `scripts/inference.py:272` is unused.
4. **Thin test coverage.** The tests cover only the loss function. There is no synthetic end-to-end test of `heldout()` or `report()`. Codex's separate validation dry run (`outputs/validation_dry_run.zip`) exercises the validation path, but not the test loading.

## Not covered

- Real Colab execution of either notebook: the upload widget, the GPU path and LightGBM on Colab.
- LightGBM's numbers and its pickle round-trip, since LightGBM is not installed locally.
- The Claude-authored class-fusion training notebook (`Runs/2026-12-10_fusion_class_colab`), whose outputs the fusion test consumes.

## Fixes applied (2026-12-10, at the user's request)

The fixes were implemented by two Claude Sonnet subagents of this session (claude-sonnet-5-5 as stated in their environments; effort requested xhigh, not verified), one per package. The primary assistant reviewed the changed gate code, re-ran the tests and checked each hash pin. No test-partition prediction or metric was computed locally.

**Catalogue ablation test**
- **Rerun failure (minor issue 3).** The run cell now writes to a new `results_<UTC timestamp>` directory on each execution, so a re-run after a failure needs no re-upload.
- **Reload check (minor issue 4).**
  - After each `joblib.load`, `run.py` recomputes the gate's validation metric on the reloaded model. It stops (`RuntimeError`) if that differs from the gated value by more than 1e-12, before the model predicts any test row.
  - The results go to `reload_check.csv` and to `COMPLETE.json`.
  - The test loop now reads validation rows with round-trip precision, as the gate does.
- **Bootstrap seed (minor issue 2).** `bootstrap_seed` is now recorded in `paired_differences.csv` and `group_verdicts.csv`, and the formula is in `analysis.json`.
- **README (minor issues 1 and 5).** It now has the cohort note (dropped clumps verified: presence 24476, 24477, 24478, 29138; class tasks 24477), the LightGBM-seed note, the seed formula, the reload check and the timestamped directory.
- **Rebuild.**
  - New input zip SHA-256 `767b0015208bb594f1bc2864b46efc9058ccf5c9dbdbb68224498e83ea4a894e`, pinned in the notebook.
  - `synthetic_check.py` passes, including the reload check with a negative case. A LightGBM stand-in was used.
- **Note.** The Dec 9 `abl_models.py` later gained a docstring-only revision. The ported copy is code-identical (AST) but no longer byte-identical.

**Fusion test**
- **Pooling gate (minor issue 1).** The package's image heads are not the Dec 1 heads: they were trained on different training rows. The new gate therefore uses the Dec 1 heads directly:
  - `image_replay_gate` applies the Dec 1 round-3 frozen image heads (ConvNeXt-Tiny field + target, allsub, gray) to the freshly extracted test embeddings.
  - It requires them to reproduce Dec 1's stored predictions by `clump_id` on every clump Dec 1 scored (3,299 presence; 833 for each class task), with atol 1e-4.
  - The gate runs before any fusion or catalogue scoring of test rows. Its reference predictions were revealed on 1 December, so it reveals nothing new.
  - The same check on validation embeddings agreed to 3.3e-7 or better.
- **Output folder (minor issue 2).** `report()` now takes an explicit output directory, and the notebook never reassigns the output root.
- **Dead code (minor issue 3).** The unused variable is removed.
- **Tests (minor issue 4).** New synthetic tests cover:
  - the cohort joins and label checks;
  - `export_position` indexing;
  - paired sky-block draws;
  - `report()` writing only into its output directory;
  - the replay gate refusing noise, swapped or reversed rows, and wrong labels.
- **Builder.** `build_inputs.py` now reads the class-run zip from its new location under `Runs/2026-12-10_fusion_class_colab/outputs/colab_run_2026-12-10/`.
- **Rebuild.**
  - New input zip SHA-256 `9facbaa6b3161017c94c4c1575ca959c1685eb20002bbb4fd5de9444b6c0469d`, pinned in the notebook.
  - 34 tests pass.
  - `outputs/validation_dry_run.zip` predates these changes.

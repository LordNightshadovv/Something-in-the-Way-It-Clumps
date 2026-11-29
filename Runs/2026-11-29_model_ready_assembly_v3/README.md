# Model-ready assembly v3 with v3.2 presence labels

Authoring agent/tool: Claude Code, desktop app (Code tab), Claude Sonnet subagent spawned by the primary assistant.
Model / reasoning effort: claude-sonnet-5-5 (as stated in the subagent's environment; not independently verified) / requested xhigh by the supervisor; the effective setting was not verified.
Date: 2026-11-29.
Source chat/session: 0e292da3-fc25-47b4-8541-9c6bec4d61b9 (parent session).
Contributors and roles: Claude Sonnet subagent wrote the builder, the tests and this README and ran everything in this directory. Supervisor: Claude Code primary assistant (claude-opus-5-5; wrote the task brief and the hard rules). Decision: the user signed off [presence policy v3.2](../../Policies/yso_classification_policy_v3_2.md) on 2026-11-29 in this session ("sign off version 3.2") and asked for the training pipelines to move to it. Code this run imports without change was written by earlier agents and keeps its attribution: the [assembly v2 builder](../2026-11-21_model_ready_assembly_v2/README.md) (Codex subagent `/root/downstream_revision`, gpt-6.2-sol, high, chat `01a1dee8-befe-7b92-b92e-fa9887ad9cc9`), which in turn runs the [assembly v1 builder](../2026-11-15_model_ready_assembly_v1/README.md); the v3.2 labels are the [frozen v3.2 run](../2026-11-28_presence_label_v3_2/README.md) (Claude Sonnet subagent, parent session `370456ee-1698-4ac0-bca7-58d32681e106`).
Independence: implementation, checks and report by the same agent. Not an independent review and not a scientific validation.
Attribution evidence: spawn brief and write records of the current session; model identifier from the subagent's own environment statement. `Reviews/AUTHORSHIP.md` was not edited (outside this task's write scope); the supervisor should add the index entry.
Revision history: 2026-11-29, Claude Sonnet subagent: initial version.

> **Status: built and tested; not yet consumed by any pipeline.** Nothing was trained or scored. The frozen v1 and v2 assemblies, the v3.1 run and the models are untouched. Round 2 stays on assembly v2 (v3.1 labels); round 3 is meant to read this run.

## What this is

[Assembly v2](../2026-11-21_model_ready_assembly_v2/README.md) laid the v3.1 presence labels over the frozen model-ready partitions. This run lays the **v3.2** presence labels over the same partitions: the same 54 CSV names, the same rows, the same features. The only label change is that a clump whose sole evidence of a YSO is a count-eligible `classification_conflict_class` entity moves from presence null to presence 1 (and, in the S3 sensitivity column, from 0 or null to 1). Those clumps keep `mean_class` and `binary_class` null, so they enter the presence task only.

## What changed (train and validation; the test partition is not counted or listed here)

Per cell, the clumps that gain presence eligibility (null -> 1). The change is the same at the 0, 1 and 5 arcmin training buffers (every changed training clump survives the buffers) and the same in the validation partition at every buffer.

| Cell | Partition | Rows (buffer 0) | Presence 1 (v3.1 -> v3.2) | Presence 0 | Presence null (v3.1 -> v3.2) | Presence-eligible (v3.1 -> v3.2) | S3 0 -> 1 / null -> 1 |
|---|---|---:|---:|---:|---:|---:|---:|
| A | train | 11,217 | 1,959 -> 1,963 | 8,589 | 669 -> 665 | 10,548 -> 10,552 (+4) | 4 / 0 |
| A | validation | 2,855 | 515 -> 515 | 2,211 | 129 -> 129 | 2,726 -> 2,726 (+0) | 0 / 0 |
| B | train | 11,217 | 2,252 -> 2,279 | 8,556 | 409 -> 382 | 10,808 -> 10,835 (+27) | 24 / 3 |
| B | validation | 2,855 | 563 -> 568 | 2,203 | 89 -> 84 | 2,766 -> 2,771 (+5) | 5 / 0 |
| C | train | 11,217 | 2,310 -> 2,337 | 8,564 | 343 -> 316 | 10,874 -> 10,901 (+27) | 26 / 1 |
| C | validation | 2,855 | 574 -> 577 | 2,206 | 75 -> 72 | 2,780 -> 2,783 (+3) | 3 / 0 |
| **D** | **train** | 11,217 | 2,299 -> 2,327 | 8,552 | 366 -> 338 | 10,851 -> 10,879 (**+28**) | 26 / 2 |
| **D** | **validation** | 2,855 | 571 -> 576 | 2,203 | 81 -> 76 | 2,774 -> 2,779 (**+5**) | 5 / 0 |

- The zero class does not change. The count of presence ones rises by exactly the number of changed clumps, the null count falls by the same number, and the eligible count rises by it (`presence_eligibility_train_validation.csv`; asserted for every cell, partition and buffer).
- Cell D, presence base rate among eligible rows: train 21.19% -> 21.39% (buffer 0), validation 20.58% -> 20.73%. The values at buffers 1 and 5 are in the CSV.
- `mean_class`, `binary_class`, their eligibility flags and the historical S0 / S1 labels are identical to v2 for every row of every partition, cell and buffer. Binary-class and mean-class eligible counts are unchanged (Cell D: train 2,299, validation 571 at buffer 0).
- **Comparison with the v3.2 run's totals.** The v3.2 run lists 5 / 48 / 47 / 50 null -> 1 clumps for cells A / B / C / D over all 17,596 parents. Here train + validation hold 4 / 32 / 30 / 33, which is within each total. The rest lie in the test partition or in no partition and are not itemised; the builder asserts, per cell, that the changes in all three partitions plus the clumps in no partition equal the v3.2 total, without printing the test share. The clump lists for train and validation are in `presence_changes_train_validation.csv`.

## Checks (all fail-closed: nothing is published unless every one passes)

1. **Base.** The published assembly v2 matches the hashes in its summary (54 CSVs, summary hash `93ab5cc9...` also pinned by the frozen week-9 loader), and a fresh rebuild of v2 from the frozen v1 assembly by v2's own `assemble` reproduces it byte for byte (55 files).
2. **v3.2 receipt.** `FROZEN.json` of the v3.2 run: every file of its `outputs/`, `scripts/`, `tests/`, `config.json` and the signed-off policy hashes as recorded, with no file added or removed; `provenance.json` hashes (the draft-time hash of the policy and of its README are superseded by `FROZEN.json`); `verification.json` status `all_match`. The v3.1 receipts are verified by v2's own `read_label_revision`.
3. **Label tables.** v3.1 -> v3.2: every column other than presence, its null reason and S3 is identical as text; the clumps that change are exactly those of `v3_1_to_v3_2_transitions_by_clump.csv` (5 / 48 / 47 / 50), all null -> 1 (S3: 0 -> 1 or null -> 1), with the reason cleared, `N_YSO = 0` before and a count-eligible class-conflict entity; the 13 UKIDSS-only clumps stay null in every cell; has_1 / has_0 / null counts equal the v3.2 config.
4. **Overlay.** For every partition, cell and buffer the staged v2 files equal the v3.1 label tables before the overlay and the v3.2 tables after it; a diff against the v2 files touches only `has_detected_yso`, the S3 column, `eligible_presence` and the presence null reason, only on transition clumps.
5. **Unchanged files.** The 36 `X`, `X_core`, `ids` and `cutouts` files are byte-identical to v2 (hash equality). Reading and rewriting every v2 `y` and `diagnostics` file with the builder's writer reproduces its bytes, so unchanged rows cannot change through the writer.
6. **Consistency.** Validation and test partitions change identically at every buffer, training changes are nested (5' within 1' within 0'), and the per-cell totals above hold.

Test partition: `y_test_*` and `diagnostics_test_*` were written by the same code path. They were not printed, listed or summarised: the summary keeps row counts and file hashes only, and a failed test-partition check re-raises with its message withheld. `assembly_summary.json` lists no test clump. Hash of `y_test_buffer_0arcmin.csv`: `39227ff8cdfc7876124ea1dadcd07e4b3c96b6b7f28bd8797c4da452b258ce2f` (the three buffers share one test file).

## Files

| Path | Content |
|---|---|
| `scripts/build_assembly_v3.py` | the builder (imports the pinned v2 builder by path); `--finalize LOG` attaches the test log and writes `provenance.json` |
| `tests/test_build_assembly_v3.py` | 43 tests: synthetic fail-closed cases for the label gate, the overlay and the receipt; real-output checks (train / validation content, test hashes only); a fresh rebuild; the frozen week-9 loader reading this assembly |
| `outputs/{X,X_core,ids,cutouts,y,diagnostics}_{train,validation,test}_buffer_{0,1,5}arcmin.csv` | the 54 CSVs, v2 layout |
| `outputs/assembly_summary.json` | v2's keys plus lineage, checks, train / validation counts, all 54 hashes (sha256 `b6cb1d743e80301b766770a11f5e2558fe463103ef9a6b492710748bae4099df`) |
| `outputs/presence_changes_train_validation.csv` | the changed clumps (train / validation only): cell, partition, clump, transitions, buffers |
| `outputs/presence_eligibility_train_validation.csv` | per cell, partition and buffer: eligible, one, zero, null before and after, S3 transitions |
| `outputs/tests.log`, `outputs/provenance.json` | the verbatim pytest log (43 passed) and the hashes of inputs, code and outputs |

`y` files: the v2 columns in the v2 order and tokens (`0`, `1`, empty; `True` / `False` flags). `diagnostics` files: all v2 columns in the v2 order, then four per-cell columns appended in cell order (`N_conflict_class_entities`, `N_conflict_class_eligible_entities`, `N_conflict_other_entities`, `N_YSO_presence`, as in the v3.2 label tables); `presence_null_reason` is empty for the changed clumps. Keep the diagnostics out of predictor matrices, as for v2.

## Using it

Same file layout and loading code as [assembly v2](../2026-11-21_model_ready_assembly_v2/README.md), with the folder changed:

```python
outputs = Path("Runs/2026-11-29_model_ready_assembly_v3/outputs")
```

The frozen week-9 loader (`Runs/2026-11-21_week9_maruccia/scripts/data.py`, sha256 `0d509529...`) hard-codes assembly v2. Without editing it, set two module attributes after importing it:

```python
data.ASSEMBLY = Path("Runs/2026-11-29_model_ready_assembly_v3/outputs")
data.MANIFEST_SHA256 = "b6cb1d743e80301b766770a11f5e2558fe463103ef9a6b492710748bae4099df"   # sha256 of outputs/assembly_summary.json
```

`tests/test_build_assembly_v3.py::test_frozen_week9_loader_reads_assembly_v3_after_repointing_two_constants` does this for train and validation, cell D, buffer 0: classification and regression rows are identical to those from v2; presence rows are the v2 rows plus only the changed clumps that lie in the sky region with complete physical features (every added label is 1). Changing a path constant elsewhere (for example `ASSEMBLY_V2` in the tabular fair-comparison code) does **not** change what that loader reads.

## Rebuild and verify

```bash
export PYTHONDONTWRITEBYTECODE=1
/Users/vold/opt/anaconda3/bin/python3 Runs/2026-11-29_model_ready_assembly_v3/scripts/build_assembly_v3.py            # about 15 s, publishes outputs/
/Users/vold/opt/anaconda3/bin/python3 -m pytest -p no:cacheprovider -v -rA --no-header Runs/2026-11-29_model_ready_assembly_v3/tests > /tmp/tests.log
/Users/vold/opt/anaconda3/bin/python3 Runs/2026-11-29_model_ready_assembly_v3/scripts/build_assembly_v3.py --finalize /tmp/tests.log
```

The builder refuses an output directory inside `Runs/` other than this run's own, and never overwrites a complete output directory with different bytes. The v2 rebuild is staged outside the repository (v2's `assemble` refuses `Runs/`).

## Limits

- No scientific validation, completeness or membership claim. The class-conflict positives are two selections that share 2MASS-linked inputs agreeing, not independent confirmation ([policy v3.2](../../Policies/yso_classification_policy_v3_2.md), Limits).
- The S3 column follows the v3.2 reading (class-conflict clumps are 1, not 0); the other three conflict labels still flip to 0 in S3.
- Presence-positive rows from a class-conflict entity have null `mean_class` and `binary_class`; they enter the presence task only.
- The test partition's label changes are not described anywhere in this run; they follow from the same transition list.

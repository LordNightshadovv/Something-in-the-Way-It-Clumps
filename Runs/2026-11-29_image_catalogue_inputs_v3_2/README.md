# Image-sample catalogue inputs (A, B, C) with v3.2 presence labels

Authoring agent/tool: Claude Code, desktop app (Code tab), Claude Sonnet subagent spawned by the primary assistant.
Model / reasoning effort: claude-sonnet-5-5 (as stated in the subagent's environment; not independently verified) / requested xhigh by the supervisor; the effective setting was not verified.
Date: 2026-11-29.
Source chat/session: 0e292da3-fc25-47b4-8541-9c6bec4d61b9 (parent session).
Contributors and roles: Claude Sonnet subagent wrote the builder, the cohort report script, the tests and this README and ran everything in this directory. Supervisor: Claude Code primary assistant (claude-opus-5-5; wrote the task brief and the hard rules). Decision: the user signed off [presence policy v3.2](../../Policies/yso_classification_policy_v3_2.md) on 2026-11-29 in this session ("sign off version 3.2") and asked for the training pipelines to move to it. Code and data this run reuses without change keep their attribution: the base files are the catalogue inputs of [image cutouts v2](../2026-11-27_image_cutouts_v2/README.md) (Claude Sonnet subagent, parent session `06e09333-8e5a-477a-97e5-57579d667411`, which built them with the assembly v1 and v2 functions of the Codex subagents named in that README); the overlay functions are those of [assembly v3](../2026-11-29_model_ready_assembly_v3/README.md) (this session's Claude Sonnet subagent), which imports the [assembly v2 builder](../2026-11-21_model_ready_assembly_v2/README.md); the labels are the [frozen v3.2 run](../2026-11-28_presence_label_v3_2/README.md).
Independence: implementation, checks and report by the same agent. Not an independent review and not a scientific validation.
Attribution evidence: spawn brief and write records of the current session; model identifier from the subagent's own environment statement. `Reviews/AUTHORSHIP.md` was not edited (outside this task's write scope); the supervisor should add the index entry.
Revision history: 2026-11-29, Claude Sonnet subagent: initial version.

> **Status: built and tested; not yet consumed by any pipeline.** Nothing was trained or scored. `Runs/2026-11-27_image_cutouts_v2/` (frozen record, including its v3.1 `catalogue_inputs`) is untouched, as are the image-probe and tabular pipelines.

## What this is

The image pipeline and the tabular fair comparison read labels from `Runs/2026-11-27_image_cutouts_v2/outputs/catalogue_inputs/{A,B,C}/`: per sample, 54 CSVs (`X`, `X_core`, `ids`, `cutouts`, `y`, `diagnostics`; train / validation / test; training buffers 0, 1, 5 arcmin) with the v3.1 presence labels. This run publishes the same 54 files per sample (`outputs/catalogue_inputs/{A,B,C}/`) with the v3.2 presence labels overlaid. Only `y_*` and `diagnostics_*` differ from the originals; `X`, `X_core`, `ids` and `cutouts` are byte-identical (so the rows, features and cutout pointers are the same). The overlay is the one written for [assembly v3](../2026-11-29_model_ready_assembly_v3/README.md) and imported here, not a copy. The base files are the published ones (checked against their `assembly_summary.json`), not a rebuild, so no ID list was recomputed.

**Which files carry presence labels (traced from the consumers).**
- `catalogue_inputs/<S>/y_{part}_buffer_{b}arcmin.csv`, columns `cell_<C>__has_detected_yso` (primary), `cell_<C>__has_detected_yso_s3_no_conflict_exclusion` (S3) and `cell_<C>__eligible_presence`. Read by `model_input_v2.load_inputs(..., task="presence")` (`TASKS["presence"]`), by `Runs/2026-11-28_image_probe_v2/scripts/v2_data.py` (`DataSource.y_path` -> `load_labels` -> `load_sample_table(with_labels=True)` -> `build_export_v2.build_pair` -> the export's `{S}_labels.csv`) and, for the catalogue side of the shared cohorts, by `01_define_shared.py` of the catalogue re-run.
- `catalogue_inputs/<S>/diagnostics_{part}_buffer_{b}arcmin.csv`, columns `cell_<C>__presence_null_reason` (now empty for the changed clumps) plus four appended count columns per cell. Not read by the image or tabular pipelines; keep it out of predictor matrices.
- Not presence-bearing and unchanged: `ids_*` (read by `load_ids_rows`, `load_inputs`), `X_*`, `X_core_*`, `cutouts_*`, `splits/`, `arrays/`, `cutout_manifest.csv`, `normalization_constants.json` (the constants use the training rows of each sample, not labels, so nothing needs refitting).

## What changed (train and validation; the test partition is not counted or listed)

The transition clumps are the v3.2 null -> 1 clumps (Cell D: 50 over all parents; 28 with a training centre and 5 with a validation centre in the train / validation sections). **Every one of them is in every image sample at every buffer, and every one gains presence eligibility**: no transition clump of a train or validation section was dropped for an image hole, a map edge, section support or a training buffer (`transition_clumps_not_in_image_samples_train_validation.csv` is empty). A clump counts as "in the sample" when it is in that sample's `ids_{partition}_buffer_{b}arcmin.csv`.

Cell D (the cell the image and tabular pipelines use), presence-eligible rows before -> after:

| Sample | Buffer | Train: transition clumps / in sample / gain | Train eligible | Validation: transition clumps / in sample / gain | Validation eligible |
|---|---|---|---:|---|---:|
| A | 0' | 28 / 28 / +28 | 10,787 -> 10,815 | 5 / 5 / +5 | 2,723 -> 2,728 |
| A | 1' | 28 / 28 / +28 | 10,771 -> 10,799 | 5 / 5 / +5 | 2,723 -> 2,728 |
| A | 5' | 28 / 28 / +28 | 10,718 -> 10,746 | 5 / 5 / +5 | 2,723 -> 2,728 |
| **B** | 0' | 28 / 28 / +28 | 10,835 -> 10,863 | 5 / 5 / +5 | 2,754 -> 2,759 |
| B | 1' | 28 / 28 / +28 | 10,819 -> 10,847 | 5 / 5 / +5 | 2,754 -> 2,759 |
| B | 5' | 28 / 28 / +28 | 10,766 -> 10,794 | 5 / 5 / +5 | 2,754 -> 2,759 |
| C | 0' | 28 / 28 / +28 | 10,861 -> 10,889 | 5 / 5 / +5 | 2,776 -> 2,781 |
| C | 1' | 28 / 28 / +28 | 10,845 -> 10,873 | 5 / 5 / +5 | 2,776 -> 2,781 |
| C | 5' | 28 / 28 / +28 | 10,792 -> 10,820 | 5 / 5 / +5 | 2,776 -> 2,781 |

The "before" numbers equal those in the image run's README (Cell D, zero buffer, v3.1: A 10,787 / 2,723, B 10,835 / 2,754, C 10,861 / 2,776). Cells A, B and C follow the same pattern in every sample and at every buffer (train / validation gains: A 4 / 0, B 27 / 5, C 27 / 3); all cells and buffers are in `transition_clumps_in_image_samples_train_validation.csv`, with the S3 transitions and the null, one and zero counts. Binary-class and mean-class eligibility, `mean_class`, `binary_class` and the S0 / S1 labels are identical to the base for every row.

## Effect on the shared clump cohorts (report only; nothing downstream was edited)

The shared cohorts of `Runs/2026-11-27_catalogue_rerun_shared_v1` (read by `Runs/2026-11-28_tabular_fair_comparison_v1/scripts/tfc_cohort.py` from `outputs/shared_sets/membership.csv`) are, per sample (B, A), task and partition, the intersection of the frozen week-9 loader's rows (cell D, buffer 0, task label not null, sky region, complete physical features) and the sample's rows with a non-null task label. `scripts/shared_cohort_impact.py` applies that rule to assembly v2 plus the v3.1 image inputs and requires it to reproduce the published `membership.csv` row for row (34,596 rows, exact order); it then applies the same rule, with the frozen loader unchanged, to assembly v3 plus these v3.2 inputs.

**The rule is unchanged, but the presence membership is not: the presence cohorts grow.** Binary-class and mean-class cohorts are identical to the published ones.

| Sample | Partition | Presence cohort v3.1 -> v3.2 | Added | Positive rate v3.1 -> v3.2 |
|---|---|---:|---:|---:|
| B | train | 10,274 -> 10,302 | +28 | 21.40% -> 21.62% |
| B | validation | 1,806 -> 1,809 | +3 | 24.14% -> 24.27% |
| A | train | 10,229 -> 10,257 | +28 | 21.38% -> 21.60% |
| A | validation | 1,787 -> 1,790 | +3 | 23.95% -> 24.08% |

Every added clump is a presence positive (label 1); nobody leaves a cohort and the order of the old members is preserved. All 28 + 5 transition clumps are in the image sample and the assembly partition; 2 of the 5 validation clumps lack a complete physical feature, so 3 enter the validation cohort (`shared_cohort_transition_funnel_train_validation.csv`). The class-task cohorts (binary: B 2,199 / 436, A 2,187 / 428) do not move because the added clumps have null class labels.

`outputs/shared_membership_v3_2.csv` is the membership file the same rule gives under v3.2 (same columns and row order as the published file, 34,596 + 62 rows). It is a derived proposal; no pipeline reads it yet.

## Downstream: exactly what must change (not done here)

**Image probe v2 (`Runs/2026-11-28_image_probe_v2`).**
1. `scripts/v2_data.py`, `DataSource.y_path`: return `ROOT / "Runs/2026-11-29_image_catalogue_inputs_v3_2/outputs/catalogue_inputs" / sample / f"y_{guard_part(part)}_buffer_{int(buffer)}arcmin.csv"` instead of `self.out / "catalogue_inputs" / ...`. `DataSource.run` / `UP.DATA_RUN` must keep pointing to `Runs/2026-11-27_image_cutouts_v2`: `arrays/`, `cutout_manifest.csv`, `normalization_constants.json`, `splits/` and `ids_path` (byte-identical) stay there, and the pins in `v2_upstream.PINS` stay valid. Do not point `DataSource.run` at this run: it has no arrays, splits or manifest.
2. Re-run `build_export_v2.py` (its `{S}_labels.csv` carry the labels) and everything after it; `make_provenance_probe_v2.py` records the new hashes through `src.y_path`. `build_pair`'s parity check calls `load_inputs(..., task=None, out_dir=src.out)`, which reads only `ids_*` (unchanged).
3. Never call `model_input_v2.load_inputs(..., task="presence", out_dir=<image_cutouts_v2 outputs>)` for training labels: it reads `<out_dir>/catalogue_inputs/<S>/y_*` and would silently return the v3.1 labels (its `out_dir` must also hold the arrays, so it cannot be pointed at this run).

**Tabular fair comparison (`Runs/2026-11-28_tabular_fair_comparison_v1`).**
1. **Loader (the silent one).** `tfc_common.load_frozen("data")` returns the frozen week-9 `data.py` (sha256 pinned in `FROZEN_SHA256`, must stay unmodified), which reads assembly v2 through two module constants. After loading it set `data.ASSEMBLY = Path("Runs/2026-11-29_model_ready_assembly_v3/outputs")` and `data.MANIFEST_SHA256 = "b6cb1d743e80301b766770a11f5e2558fe463103ef9a6b492710748bae4099df"`. Changing only `tfc_common.ASSEMBLY_V2` does **not** change what the loader reads. `tfc_cohort.load_catalogue_rows` and `01_build_bundle.py` then see v3.2 presence rows.
2. `tfc_common.ASSEMBLY_V2` -> `Runs/2026-11-29_model_ready_assembly_v3/outputs` (used by `00_audit_inputs.py` for the feature column list and by `05_provenance.py` for hash records; the `05_provenance.py` input list names the assembly v2 summary).
3. Membership: `tfc_cohort.read_membership` default and `01_build_bundle.py` (`src = C.CATRERUN / "outputs/shared_sets/membership.csv"`) -> `Runs/2026-11-29_image_catalogue_inputs_v3_2/outputs/shared_membership_v3_2.csv` (sha256 `bd635f81203e5a465dbd6db8da6a4b1422085af2c96f08605997b99da51937bf`), or regenerate it with the same rule. Bundle and membership must change together (`shared_frame` requires every member to be in the bundle).
4. `01_build_bundle.py` cross-check: it asserts the new bundle equals `catalogue_rerun_shared_v1/outputs/pt10_inputs/catalogue_{task}_{part}.csv` exactly. That still holds for `binary_class` but fails for presence (the loader gains 28 train and 3 validation rows: 10,284 -> 10,312 and 1,815 -> 1,818). Relax it for presence to "old rows are an ordered subset, added rows have y = 1".
5. Hard-coded v3.1 presence sizes: `00_audit_inputs.py` `EXPECTED_ROWS` (B 10274 / 1806, A 10229 / 1787), `tests/test_pipeline_end_to_end.py` lines 90-92 (10229 / 1787, and the P1 exclusion counts, which only remove y = 0 rows and so stay 558 / 126 / 618 / 137), `tests/test_metrics_and_hooks.py` lines 44, 109, 112 and `tests/test_log_loss_definitions.py` line 106 (1806; probe own rows 2754 / 10835 for sample B).
6. Anything that pairs the new presence predictions with round-2 outputs (`C.CATRERUN/outputs/cat_preds`, `.../predictions`, the audit's tie-flip report `REPORTED_FLIPS`) compares different presence cohorts: intersect on clump id, or report both. Round 2 stays on v3.1 by decision.

## Checks (all fail-closed)

1. The base files of each sample match their recorded hashes (54 CSVs and the split exports); assembly v3 matches its summary; the v3.2 receipts and label tables pass the assembly v3 gates.
2. Per sample, partition and buffer the files equal the v3.1 labels before the overlay and the v3.2 labels after it; the diff against the base touches only presence, S3, presence eligibility and the null reason, only on transition clumps, only null -> 1.
3. `X`, `X_core`, `ids` and `cutouts` are byte-identical to the base (hashes). Reading and rewriting every base `y` / `diagnostics` with the writer reproduces its bytes.
4. TRAIN and VALIDATION rows shared with assembly v3 are identical in every `y`, `diagnostics`, `X` and `X_core` value (per sample, every buffer); for test the overlay itself verifies every row against the v3.2 label tables, and no test row was compared with another file.
5. Reports: for each sample, buffer and partition, transition clumps in the partition = in the sample + not in it, the gain equals the in-sample count, and the counts agree with the files.

Test partition: `y_test_*` and `diagnostics_test_*` are written by the same code path and never printed, read for analysis or summarised (rows and file hashes only); the reports read `master_split_v2.csv` with test-section rows dropped at read time (it holds geometry and inclusion flags, no labels). Hashes of `y_test_buffer_0arcmin.csv`: A `9cba874f397f7925e7d46cbfb2bac97c9dc43d37fba95706813a10e68b06091a`, B `8e379f365152946b289d2cc12aba38b1475efbc26498d255199e8c47037f36fc`, C `ce8e8ac39e72415d1d7bc5b8acaf542a015cfb9f69e2a31071a4001a7f9aff3d`.

## Files

| Path | Content |
|---|---|
| `scripts/build_catalogue_inputs_v3_2.py` | builder (imports the pinned assembly v3 builder by path); `--finalize LOG` attaches the test log and writes `provenance.json` |
| `scripts/shared_cohort_impact.py` | shared-cohort report and the proposed membership file (train / validation only) |
| `tests/test_catalogue_inputs_v3_2.py` | 54 tests: base gate, byte identity, changes only on transition clumps, agreement with assembly v3, summaries, reports, cohort files, test-partition discipline, fresh rebuild |
| `outputs/catalogue_inputs/{A,B,C}/` | 54 CSVs + `assembly_summary.json` each (v2 keys `output_sha256`, `split_exports_sha256`, `rows_by_partition` plus lineage, checks and counts); `assembly_summary.json` sha256: A `f64d745e...`, B `3f4352f9...`, C `ae386807...` |
| `outputs/build_summary.json` | sha256 `1a1fd599c1988064dfbc81fa82edb0020cf68be9726d2faa41e4004332ad4d32` |
| `outputs/transition_clumps_in_image_samples_train_validation.csv`, `outputs/transition_clumps_not_in_image_samples_train_validation.csv` | cell x sample x buffer x partition: transition clumps in the partition, in the sample, gain, S3, eligible / one / zero / null counts; reasons for any absence (none) |
| `outputs/shared_cohort_impact_train_validation.csv`, `outputs/shared_cohort_transition_funnel_train_validation.csv`, `outputs/shared_membership_v3_2.csv` | the cohort report |
| `outputs/tests.log`, `outputs/provenance.json` | verbatim pytest log (54 passed) and the hashes of every output and code file |

## Rebuild and verify

```bash
export PYTHONDONTWRITEBYTECODE=1
P=/Users/vold/opt/anaconda3/bin/python3; R=Runs/2026-11-29_image_catalogue_inputs_v3_2
$P $R/scripts/build_catalogue_inputs_v3_2.py            # about 12 s
$P $R/scripts/shared_cohort_impact.py                   # about 12 s; writes three new files, never overwrites
$P -m pytest -p no:cacheprovider -v -rA --no-header $R/tests > /tmp/tests.log
$P $R/scripts/build_catalogue_inputs_v3_2.py --finalize /tmp/tests.log
```

## Limits

- No scientific validation, completeness or membership claim; the class-conflict positives are two selections that share 2MASS-linked inputs agreeing ([policy v3.2](../../Policies/yso_classification_policy_v3_2.md), Limits).
- The image footprint's ID lists were not rebuilt; they are the published ones. The v3.1 image catalogue inputs remain in `image_cutouts_v2` as the frozen record.
- `shared_membership_v3_2.csv` and the cohort numbers describe cell D, buffer 0, samples B and A, as the existing shared cohorts do. Sample C has no shared cohort in the existing pipelines.
- The rate and count tables above cover train and validation only.
